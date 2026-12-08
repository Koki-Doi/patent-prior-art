import re
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol, TypedDict, TypeVar

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import BaseModel

from .budget import BudgetExpired, TimeBudget
from .models import (
    DocumentAssessment, DocumentSummary, FollowupQueries, ModelComparison, ModelResponseError, Passage,
    Patent, ResearchError, ResearchPlan, SearchQuery, VerifiedFinding, VerifiedPoint, publication_timing,
)
from .sources import OPS_FULLTEXT_OFFICES, RESULTS_PER_QUERY, EuropeanPublicationServer, OpsClient, SourceError, cql_query

Response = TypeVar("Response", bound=BaseModel)


class ResearchModel(Protocol):
    def ask(self, schema: type[Response], instruction: str, payload: dict) -> Response: ...


PLAN_PROMPT = """対象の請求項を、条件・要素間の関係・数値限定を含む構成要件に日本語で分解します。
発明の概要だけの場合は、比較に必要な記載済みの条件を整理します。書かれていない条件は補いません。
検索観点を3〜5個提案し、主要な組み合わせと代替用語・隣接分野を含めてください。
各 terms は AND で結ばれる1〜4個の一般的な英語のキーワードまたは短いフレーズです。
terms に固有の開発名、発明者、未公開の具体的数値や長い文を入れないでください。
japanese は J-PlatPat 検索用の短い日本語のキーワードです。確度の高い CPC の候補だけを提案できます。
分類コードを付けない検索観点も必ず含めてください。"""

FOLLOWUP_PROMPT = """初回の検索式と実際に取得した公報の表題および分類を読み、取りこぼしを減らす検索観点を0〜3個提案します。
同じ組み合わせを繰り返さず、件数が少ないときは一般的な同義語や短い検索式を試します。
terms は AND で結ばれる1〜4個の一般的な短い英語句、japanese は日本語検索語です。
未公開の固有名詞や具体的数値を検索語に含めないでください。"""

COMPARE_PROMPT = """一件の文献の提示箇所だけを用いて、すべての構成要件を個別に照合します。
要件番号を element に入れます。要件全体が明示されれば match、一部が明示されれば partial、確認できなければ unconfirmed です。
match と partial は、根拠箇所の passage 番号と、その箇所に含まれる原文の短い連続抜粋 quote が必須です。
quote に翻訳、省略記号、改変を加えないでください。根拠の意味や不足する条件は日本語の短い note に書きます。
unconfirmed は passage を null、quote を空にします。他の公報を組み合わせず、法的な見解は書きません。"""

ASSESSMENT_PROMPT = COMPARE_PROMPT + """
points に、解決課題、技術機構（構成・制御順序・データの流れ）、文献が述べる効果、適用条件や制約を日本語でまとめます。
各点に根拠となる passage 番号と、同じ箇所の短い原文 quote（最大200文字）を付けます。本文に示されない比較、効果、測定は推測しません。
distinction には、要件番号を挙げて一致点と具体的な差分・未確認点を書きます。検索漏れや特許性について断定しません。
要約のみを提示された場合は本文や請求項を読んだように扱いません。"""


@dataclass
class Candidate:
    patent: Patent
    origins: list[str] = field(default_factory=list)
    query_hits: int = 0
    compared: bool = False
    findings: list[VerifiedFinding] = field(default_factory=list)
    review_attempted: bool = False
    source_checks: set[str] = field(default_factory=set)
    summary: DocumentSummary | None = None
    reviewed_locations: set[tuple[str, str]] = field(default_factory=set)

    @property
    def manual(self) -> bool:
        return any(origin in {"取込資料", "欧州公報サーバー（番号指定）"} for origin in self.origins)

    @property
    def matches(self) -> int:
        return sum(item.status == "match" for item in self.findings)

    @property
    def partials(self) -> int:
        return sum(item.status == "partial" for item in self.findings)


@dataclass
class QueryLog:
    query: SearchQuery
    round: int
    cql: str
    status: str = "手動確認用"
    total: int | None = None
    returned: int | None = None
    limit: int = RESULTS_PER_QUERY
    ranges: list[tuple[int, int, int]] = field(default_factory=list)
    unique_added: int = 0


class ResearchState(TypedDict):
    description: str
    reference_date: date
    offices: tuple[str, ...]
    plan: ResearchPlan | None
    candidates: dict[str, Candidate]
    queries: list[QueryLog]
    notices: list[str]
    ops_stopped: bool
    model_stopped: bool


def checked_quote(passages: list[Passage], index: int | None, quote: str) -> tuple[Passage, str] | None:
    text = " ".join(quote.split())
    if index is not None and 1 <= index <= len(passages) and len(text) >= 4:
        passage = passages[index - 1]
        if text in " ".join(passage.text.split()):
            return passage, text
    return None


def verify_findings(raw: ModelComparison, passages: list[Passage], count: int) -> list[VerifiedFinding]:
    frequencies = Counter(item.element for item in raw.findings)
    valid = {item.element: item for item in raw.findings if frequencies[item.element] == 1}
    verified = []
    for element in range(1, count + 1):
        finding = valid.get(element)
        if finding is None or finding.status == "unconfirmed":
            verified.append(VerifiedFinding(element=element, status="unconfirmed", note="提示箇所からは確認できませんでした。"))
            continue
        if citation := checked_quote(passages, finding.passage, finding.quote):
            passage, quote = citation
            verified.append(VerifiedFinding(
                element=element, status=finding.status, location=passage.location,
                source=passage.source, quote=quote, note=finding.note,
            ))
            continue
        verified.append(VerifiedFinding(element=element, status="unconfirmed", note="モデルの引用を提示した原文と照合できませんでした。"))
    return verified


def add_candidate(candidates: dict[str, Candidate], patent: Patent, origin: str) -> None:
    candidate = candidates.get(patent.publication_number)
    if candidate is None:
        candidate = Candidate(patent.model_copy(update={"passages": []}))
        candidates[patent.publication_number] = candidate
    if origin not in candidate.origins:
        candidate.origins.append(origin)
        candidate.query_hits += int(origin.startswith("EPO OPS 検索"))
    current = candidate.patent
    official = origin != "取込資料"
    passages = {
        (passage.location, passage.text): passage for passage in current.passages
    }
    for passage in patent.passages:
        key = (passage.location, passage.text)
        existing = passages.get(key)
        if existing is None or (official and existing.source == "取込資料"):
            passages[key] = passage.model_copy(update={"source": origin})
    candidate.patent = current.model_copy(update={
        "title": patent.title if current.title == "名称未収録" else current.title,
        "publication_date": (patent.publication_date if official else None) or current.publication_date or patent.publication_date,
        "priority_date": (patent.priority_date if official else None) or current.priority_date or patent.priority_date,
        "applicant": current.applicant or patent.applicant,
        "family_id": current.family_id or patent.family_id,
        "classifications": list(dict.fromkeys(current.classifications + patent.classifications))[:60],
        "passages": list(passages.values()),
        "url": (patent.url if official else None) or current.url or patent.url,
        "cited_publications": list(dict.fromkeys(current.cited_publications + patent.cited_publications))[:100],
    })


def search_terms(queries: list[QueryLog]) -> tuple[set[str], set[str]]:
    english = {
        token.casefold() for query in queries for phrase in query.query.terms
        for token in re.findall(r"[A-Za-z0-9]{3,}", phrase)
    }
    japanese = {term for query in queries for term in query.query.japanese if re.search(r"[ぁ-ヿ一-龯]", term)}
    return english, japanese


def term_matches(value: str, terms: tuple[set[str], set[str]]) -> int:
    english, japanese = terms
    words = {word.casefold() for word in re.findall(r"[A-Za-z0-9]{3,}", value)}
    return len(english & words) + sum(term in value for term in japanese)


def select_passages(passages: list[Passage], terms: tuple[set[str], set[str]], *, detailed: bool = False) -> list[Passage]:
    def score(passage: Passage) -> int:
        is_claim_or_abstract = passage.location.startswith(("請求項", "要約", "Claim", "Abstract"))
        return int(is_claim_or_abstract) * 3 + term_matches(passage.text, terms)

    remaining = 34_000 if detailed else 18_000
    limit = 42 if detailed else 24
    selected = []
    excerpts = [
        passage.model_copy(update={"text": passage.text[start:start + 3500].strip()})
        for passage in passages for start in range(0, max(1, len(passage.text) - 500), 3000)
    ]
    ranked = sorted(excerpts, key=score, reverse=True)
    if detailed:
        anchor_prefixes = (("請求項", "Claim"), ("要約", "Abstract"), ("段落", "Description", "本文", "Results", "Methods"))
        anchors = [next((passage for passage in ranked if passage.location.startswith(prefixes)), None) for prefixes in anchor_prefixes]
        ranked = [passage for passage in anchors if passage is not None] + [passage for passage in ranked if passage not in anchors]
    for passage in ranked:
        if len(selected) >= limit or not remaining:
            break
        if passage.text and len(passage.text) <= remaining:
            selected.append(passage)
            remaining -= len(passage.text)
    return selected


class PatentResearch:
    def __init__(
        self, model: ResearchModel, *, ops: OpsClient | None, eps: EuropeanPublicationServer | None,
        imported: list[Patent], ep_numbers: list[str], plan_only: bool, review_limit: int,
        progress: Callable[[str], None], budget: TimeBudget | None = None, patent_pages: int = 1,
    ):
        self.model = model
        self.ops = ops
        self.eps = eps
        self.imported = imported
        self.ep_numbers = ep_numbers
        self.plan_only = plan_only
        self.review_limit = review_limit
        self.progress = progress
        self.budget = budget
        self.patent_pages = patent_pages

    def run(self, description: str, reference_date: date, offices: tuple[str, ...]) -> ResearchState:
        graph = StateGraph(ResearchState)
        graph.add_node("plan_research", self.plan_research)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("expand", self.expand)
        graph.add_node("compare", self.compare)
        graph.add_edge(START, "plan_research")
        graph.add_edge("plan_research", "retrieve")
        graph.add_edge("retrieve", "expand")
        graph.add_edge("expand", "compare")
        graph.add_edge("compare", END)
        with tracing_context(enabled=False):
            return graph.compile().invoke(self.initial_state(description, reference_date, offices))

    @staticmethod
    def initial_state(description: str, reference_date: date, offices: tuple[str, ...]) -> ResearchState:
        return {
            "description": description, "reference_date": reference_date, "offices": offices,
            "plan": None, "candidates": {}, "queries": [], "notices": [], "ops_stopped": False,
            "model_stopped": False,
        }

    def plan_research(self, state: ResearchState) -> dict:
        self.progress("発明を構成要件に分解し、検索式を作成中")
        plan = self.model.ask(ResearchPlan, PLAN_PROMPT, {"対象発明": state["description"]})
        return {"plan": plan}

    def search(self, state: ResearchState, queries: list[SearchQuery], round_no: int) -> dict:
        candidates = dict(state["candidates"])
        logs = list(state["queries"])
        existing = {entry.query.key() for entry in logs}
        stopped = state["ops_stopped"]
        for query in queries:
            if query.key() in existing:
                continue
            existing.add(query.key())
            log = QueryLog(query, round_no, cql_query(query, state["reference_date"], state["offices"]))
            logs.append(log)
            if self.ops is None or self.plan_only:
                continue
            if stopped:
                log.status = "接続エラーのため未実行"
                continue
            log.limit = getattr(self.ops, "result_limit", RESULTS_PER_QUERY)
            self.progress(f"EPO OPS 検索 {len(logs)} を実行中")
            seen_numbers: set[str] = set()
            for page in range(self.patent_pages):
                first = 1 + page * log.limit
                try:
                    result = self.ops.search(log.cql, first=first) if page else self.ops.search(log.cql)
                except BudgetExpired:
                    log.status = "時間上限（途中まで取得）" if log.ranges else "時間上限のため未実行"
                    break
                except SourceError as exc:
                    log.status = str(exc)
                    stopped = exc.stop
                    break
                log.status, log.total = "実行済み", result.total if result.total is not None else log.total
                log.returned = (log.returned or 0) + len(result.patents)
                log.ranges.append((first, first + log.limit - 1, len(result.patents)))
                fresh = {patent.publication_number for patent in result.patents} - seen_numbers
                seen_numbers.update(fresh)
                for patent in result.patents:
                    if not state["offices"] or patent.publication_number[:2] in state["offices"]:
                        log.unique_added += int(patent.publication_number not in candidates)
                        add_candidate(candidates, patent, f"EPO OPS 検索 {len(logs)}")
                if not fresh or len(result.patents) < log.limit or (log.total is not None and first + log.limit - 1 >= log.total):
                    break
        return {"queries": logs, "candidates": candidates, "ops_stopped": stopped}

    def retrieve(self, state: ResearchState) -> dict:
        updates = self.load_seeds(state)
        plan = state["plan"]
        assert plan is not None
        return {**updates, **self.search({**state, **updates}, plan.queries, 1)}

    def load_seeds(self, state: ResearchState) -> dict:
        candidates: dict[str, Candidate] = {}
        notices = list(state["notices"])
        if not self.plan_only:
            for patent in self.imported:
                add_candidate(candidates, patent, "取込資料")
            for number in self.ep_numbers:
                self.progress(f"欧州公報 {number} を取得中")
                try:
                    assert self.eps is not None
                    add_candidate(candidates, self.eps.fetch(number), "欧州公報サーバー（番号指定）")
                except BudgetExpired:
                    notices.append("時間上限のため、一部の番号指定公報を取得できませんでした。")
                    break
                except SourceError as exc:
                    notices.append(f"{number} の取得に失敗しました。{exc}")
        return {"candidates": candidates, "notices": notices}

    def expand(self, state: ResearchState) -> dict:
        if self.plan_only or not any(log.status == "実行済み" for log in state["queries"]) or state["ops_stopped"]:
            return {}
        self.progress("初回検索の公報と分類から検索式を見直し中")
        plan = state["plan"]
        assert plan is not None
        ranked = sorted(state["candidates"].values(), key=lambda candidate: -candidate.query_hits)
        try:
            followup = self.model.ask(FollowupQueries, FOLLOWUP_PROMPT, {
                "構成要件": plan.elements,
                "検索式": [{"検索語": log.query.terms, "分類": log.query.cpc, "件数": log.total} for log in state["queries"]],
                "取得した公報": [
                    {"名称": item.patent.title, "分類": item.patent.classifications[:5]}
                    for item in ranked[:12]
                ],
            })
        except ResearchError as exc:
            return {"notices": [*state["notices"], f"追加の検索式を作成できませんでした。{exc}"]}
        return self.search(state, followup.queries, 2)

    def compare(self, state: ResearchState) -> dict:
        return self.review_patents(state, self.review_limit)

    def review_patents(self, state: ResearchState, limit: int, *, ops_fulltext: bool = False, detailed: bool = False) -> dict:
        if state["model_stopped"] or limit <= 0:
            return {}
        candidates = dict(state["candidates"])
        notices = list(state["notices"])
        plan = state["plan"]
        assert plan is not None
        terms = search_terms(state["queries"])

        def rank(item: Candidate) -> tuple:
            patent = item.patent
            return (
                not item.manual, publication_timing(patent, state["reference_date"]) != "基準日前",
                -item.query_hits, -term_matches(patent.title, terms), patent.publication_number,
            )

        families = {item.patent.family_id for item in candidates.values() if item.compared and item.patent.family_id}
        attempts = 0
        full_text_attempts = 0
        ops_fulltext_attempts = 0
        abstract_attempts = 0
        ops_stopped = state["ops_stopped"]
        pending = deque(sorted((item for item in candidates.values() if not item.review_attempted), key=rank))
        deferred = deque()
        model_stopped = False
        while attempts < limit and (pending or deferred):
            if self.budget and self.budget.remaining() < 0.2:
                break
            first_pass = bool(pending)
            candidate = (pending if first_pass else deferred).popleft()
            patent = candidate.patent
            family = patent.family_id
            if first_pass and family and family in families and not candidate.manual:
                deferred.append(candidate)
                continue
            if (
                self.eps is not None and not candidate.manual and full_text_attempts < limit
                and "EPS 本文" not in candidate.source_checks
                and re.fullmatch(r"EP\d{1,7}[AB]\d", patent.publication_number)
            ):
                full_text_attempts += 1
                candidate.source_checks.add("EPS 本文")
                self.progress(f"欧州公報 {patent.publication_number} の本文を取得中")
                try:
                    full = self.eps.fetch(patent.publication_number)
                    add_candidate(candidates, full, "欧州公報サーバー（本文）")
                    patent = candidate.patent
                except BudgetExpired:
                    break
                except SourceError as exc:
                    notices.append(f"{patent.publication_number} の本文を取得できませんでした。{exc}")
            if (
                ops_fulltext and self.ops is not None and not ops_stopped and ops_fulltext_attempts < limit
                and patent.publication_number[:2] in OPS_FULLTEXT_OFFICES and "OPS 本文" not in candidate.source_checks
                and not any(passage.location.startswith(("請求項", "段落", "Claim", "Description")) for passage in patent.passages)
            ):
                ops_fulltext_attempts += 1
                candidate.source_checks.add("OPS 本文")
                for section, label in (("claims", "請求項"), ("description", "明細書")):
                    try:
                        passages = self.ops.fetch_section(patent.publication_number, section)
                        if passages:
                            add_candidate(candidates, patent.model_copy(update={"passages": passages}), f"EPO OPS（{label}）")
                            patent = candidate.patent
                    except BudgetExpired:
                        break
                    except SourceError as exc:
                        notices.append(f"{patent.publication_number} の{label}を取得できませんでした。{exc}")
                        if exc.stop:
                            ops_stopped = True
                            break
            if (
                self.ops is not None and not ops_stopped and (candidate.query_hits or not candidate.manual)
                and not patent.passages and abstract_attempts < limit
                and "OPS 要約" not in candidate.source_checks
            ):
                abstract_attempts += 1
                candidate.source_checks.add("OPS 要約")
                self.progress(f"公報 {patent.publication_number} の要約を取得中")
                try:
                    passages = self.ops.fetch_abstract(patent.publication_number)
                    if passages:
                        add_candidate(candidates, patent.model_copy(update={"passages": passages}), "EPO OPS（要約）")
                        patent = candidate.patent
                except BudgetExpired:
                    break
                except SourceError as exc:
                    notices.append(f"{patent.publication_number} の要約を取得できませんでした。{exc}")
                    ops_stopped = exc.stop
            if not patent.passages:
                continue
            attempts += 1
            candidate.review_attempted = True
            self.progress(f"公報 {patent.publication_number} の構成要件を照合中")
            passages = select_passages(patent.passages, terms, detailed=detailed)
            try:
                if detailed:
                    candidate.findings, candidate.summary = self.assess(patent.publication_number, plan.elements, passages)
                    candidate.reviewed_locations.update((p.source, p.location) for p in passages)
                else:
                    candidate.findings = self.analyze(patent.publication_number, plan.elements, passages)
            except BudgetExpired:
                candidate.review_attempted = False
                break
            except ResearchError as exc:
                notices.append(f"{patent.publication_number} の照合を完了できませんでした。{exc}")
                if isinstance(exc, ModelResponseError):
                    continue
                model_stopped = True
                break
            if family:
                families.add(family)
            candidate.compared = True
        return {"candidates": candidates, "notices": notices, "model_stopped": model_stopped, "ops_stopped": ops_stopped}

    def analyze(self, reference: str, elements: list[str], passages: list[Passage], *, id_label: str = "公報番号") -> list[VerifiedFinding]:
        raw = self.model.ask(ModelComparison, COMPARE_PROMPT, self.comparison_input(reference, elements, passages, id_label))
        return verify_findings(raw, passages, len(elements))

    @staticmethod
    def comparison_input(reference: str, elements: list[str], passages: list[Passage], label: str) -> dict:
        return {
            "構成要件": [{"element": index, "内容": value} for index, value in enumerate(elements, 1)],
            label: reference,
            "箇所": [{"passage": index, **passage.model_dump()} for index, passage in enumerate(passages, 1)],
        }

    def assess(self, reference: str, elements: list[str], passages: list[Passage], *, id_label: str = "公報番号") -> tuple[list[VerifiedFinding], DocumentSummary]:
        raw = self.model.ask(DocumentAssessment, ASSESSMENT_PROMPT, self.comparison_input(reference, elements, passages, id_label))
        points = []
        for point in raw.points:
            if citation := checked_quote(passages, point.passage, point.quote):
                passage, quote = citation
                points.append(VerifiedPoint(kind=point.kind, statement=point.statement, location=passage.location, source=passage.source, quote=quote))
        sections = list(dict.fromkeys(passage.location.split(" ", 1)[0] for passage in passages))
        findings = verify_findings(raw, passages, len(elements))
        distinction = raw.distinction if points or any(finding.quote for finding in findings) else ""
        summary = DocumentSummary(points=points, distinction=distinction, sections=sections, excerpts=len(passages),
                                  characters=sum(len(passage.text) for passage in passages))
        return findings, summary
