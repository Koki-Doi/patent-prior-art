import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from math import ceil
from typing import TypedDict, TypeVar

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import BaseModel, Field

from .budget import BudgetExpired, TimeBudget
from .literature import CrossrefClient, Literature
from .models import DocumentSummary, ModelResponseError, ResearchError, ResearchPlan, SearchQuery, Text, VerifiedFinding, publication_timing
from .sources import SourceError
from .workflow import PLAN_PROMPT, Candidate, PatentResearch, ResearchState, add_candidate, search_terms, select_passages, term_matches

DEEP_PLAN_PROMPT = PLAN_PROMPT + """
最初の観点は、特徴的な要件の組合せ、同義語、隣接用途、機能を実現する別方式を広くカバーします。
mode は all（語の AND）、any（語の OR）、classification（CPC のみ）です。分類のみの場合も論文検索用の英語語句を入れます。
同じ観点に偏らないように幅の異なる検索式を作り、targets には対象となる構成要件の1始まりの番号を入れます。"""

SUPERVISOR_PROMPT = """先行技術調査の監督者として次の1ラウンドを立案します。
基準日前の確認結果、未確認要件、実施した検索式、分類、引用探索の結果を比較してください。
未確認の構成または要素間の関係に対し、違う言い方・代替機構・隣接分野・分類から有用な新しい検索式を最大5個提案します。
検索式 mode は all（AND）、any（OR）、classification（CPC のみ）。各 terms は一般的な短い英語検索語です。
targets にこの検索で検証する要件番号を入れます。既知の技術を使い切った観点からは、別の機構や適用先へ調査を進めます。
未公開の具体的な数値や固有名、元の請求項の文章を検索語に含めません。公報番号や DOI を作り出しません。
追加検索が有用でなければ queries は空にし、reason に現在の調査範囲に即した理由を書いてください。法的評価はしません。"""

SYNTHESIS_PROMPT = """先行技術調査の所見を整理してください。入力された基準日前の文献別・要件別の根拠だけを使います。
各 observation には技術的な所見 statement と、その内容を直接支える references を1件以上付けます。
文献の組み合わせを一つの文献の開示として扱わず、引用されていない詳細や法的結論を述べません。
残る検討事項は、調査範囲と確認不足の箇所に基づいて next_checks に記載します。回答は日本語です。"""

DETAILED_SYNTHESIS_PROMPT = SYNTHESIS_PROMPT + """
文献ごとに、最も近い実装と相違点、および複数文献を組み合わせたときに問題となる点を観察事項として区別して記述します。
技術的な検討候補がある場合は leads へ、具体的な構成・先行文献との差分・近接技術を組み合わせるリスク・試作で測る値を記載します。
比較根拠の id を references に使い、記載の有無や法的な評価を断定しません。"""


class NextRound(BaseModel):
    reason: Text
    queries: list[SearchQuery] = Field(max_length=5)


class Observation(BaseModel):
    statement: Text
    references: list[str] = Field(min_length=1, max_length=5)


class ResearchLead(BaseModel):
    mechanism: Text
    difference: Text
    uncertainty: Text
    validation: Text
    references: list[str] = Field(min_length=1, max_length=5)


class Synthesis(BaseModel):
    observations: list[Observation] = Field(max_length=8)
    next_checks: list[Text] = Field(max_length=6)
    leads: list[ResearchLead] = Field(default_factory=list, max_length=5)


@dataclass
class Discovery:
    round: int
    method: str
    query: str
    detail: str
    failed: bool = False


@dataclass
class RoundReview:
    round: int
    patent_count: int
    literature_count: int
    gaps: list[int]
    decision: str
    reviewed_patents: int = 0
    reviewed_literature: int = 0


@dataclass(frozen=True)
class DeepProfile:
    budget: TimeBudget
    literature_rows: int = 20
    literature_pages: int = 2
    citation_seeds: int = 3
    citations_per_seed: int = 6


class DeepState(ResearchState):
    round_number: int
    next_queries: list[SearchQuery]
    literature: dict[str, Literature]
    literature_queries: set[tuple[str, bool]]
    literature_stopped: bool
    literature_log: list[Discovery]
    patent_trail: list[Discovery]
    followed_seeds: set[str]
    looked_up_citations: set[str]
    looked_up_dois: set[str]
    literature_seeds: set[str]
    round_reviews: list[RoundReview]
    continue_research: bool
    stop_reason: str
    synthesis: Synthesis | None
    detailed: bool
    elapsed_seconds: float
    budget_seconds: float
    interrupted: bool


@dataclass(frozen=True)
class EvidenceDocument:
    reference: str
    title: str
    url: str
    timing: str
    findings: list[VerifiedFinding]
    summary: DocumentSummary | None = None

    def strength(self) -> tuple[int, int]:
        return (
            sum(finding.status == "match" for finding in self.findings),
            sum(finding.status == "partial" for finding in self.findings),
        )

    def briefing(self) -> dict:
        return {
            "id": self.reference, "名称": self.title, "公開時期": self.timing,
            "根拠": [
                {"要件": finding.element, "照合": finding.status, "箇所": finding.location, "抜粋": finding.quote[:240]}
                for finding in self.findings if finding.quote
            ],
            "技術上の要点": [
                {"種類": point.kind, "内容": point.statement, "箇所": point.location}
                for point in self.summary.points[:6]
            ] if self.summary else [],
        }


def evidence_documents(state: DeepState) -> list[EvidenceDocument]:
    date_limit = state["reference_date"]
    documents = [
        EvidenceDocument(item.patent.publication_number, item.patent.title, item.patent.source_url,
                         publication_timing(item.patent, date_limit), item.findings, item.summary)
        for item in state["candidates"].values() if item.compared
    ]
    documents.extend(
        EvidenceDocument(work.doi, work.title, work.url, work.timing(date_limit), work.findings, work.summary)
        for work in state["literature"].values() if work.findings
    )
    return sorted(documents, key=lambda doc: (doc.timing != "基準日前", -doc.strength()[0], -doc.strength()[1], doc.reference))


def missing_elements(state: DeepState, documents: list[EvidenceDocument]) -> list[int]:
    plan = state["plan"]
    assert plan is not None
    confirmed = {item.element for doc in documents if doc.timing == "基準日前" for item in doc.findings if item.status == "match"}
    return [index for index in range(1, len(plan.elements) + 1) if index not in confirmed]


T = TypeVar("T")


class DeepResearch:
    def __init__(self, research: PatentResearch, crossref: CrossrefClient | None, *, rounds: int, literature_limit: int,
                 profile: DeepProfile | None = None, imported_literature: list[Literature] | None = None):
        self.research = research
        self.crossref = crossref
        self.rounds = rounds
        self.literature_limit = literature_limit
        self.profile = profile
        self.budget = profile.budget if profile else None
        self.imported_literature = imported_literature or []

    def run(self, description: str, reference_date: date, offices: tuple[str, ...], *, checkpoint: Callable[[DeepState], None] | None = None) -> DeepState:
        graph = StateGraph(DeepState)
        graph.add_node("plan", self.plan)
        graph.add_node("seeds", self.research.load_seeds)
        graph.add_node("patent_search", self.patent_search)
        graph.add_node("literature_search", self.literature_search)
        graph.add_node("evidence_review", self.review)
        graph.add_node("supervisor", self.supervise)
        graph.add_node("patent_links", self.follow_links)
        graph.add_node("finish_review", self.finish_review)
        graph.add_node("revisit", self.revisit)
        graph.add_node("synthesis", self.synthesize)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "seeds")
        for origin in ("seeds", "patent_links"):
            graph.add_edge(origin, "patent_search")
            graph.add_edge(origin, "literature_search")
        graph.add_edge(["patent_search", "literature_search"], "evidence_review")
        graph.add_edge("evidence_review", "supervisor")
        graph.add_conditional_edges(
            "supervisor", lambda state: state["continue_research"], {True: "patent_links", False: "finish_review"},
        )
        graph.add_edge("finish_review", "revisit")
        graph.add_edge("revisit", "synthesis")
        graph.add_edge("synthesis", END)
        initial: DeepState = {
            **self.research.initial_state(description, reference_date, offices),
            "round_number": 1, "next_queries": [], "literature": {work.doi: work for work in self.imported_literature},
            "literature_queries": set(), "literature_stopped": False, "literature_log": [],
            "patent_trail": [], "followed_seeds": set(), "looked_up_citations": set(),
            "looked_up_dois": set(), "literature_seeds": set(), "round_reviews": [], "continue_research": False,
            "stop_reason": "", "synthesis": None, "detailed": self.profile is not None, "elapsed_seconds": 0.0,
            "budget_seconds": self.budget.seconds if self.budget else 0.0, "interrupted": False,
        }
        compiled = graph.compile()
        config = {"recursion_limit": 8 * self.rounds + 14}
        with tracing_context(enabled=False):
            if not self.profile and checkpoint is None:
                return compiled.invoke(initial, config)
            last = initial
            saved_round = -1
            try:
                for snapshot in compiled.stream(initial, config, stream_mode="values"):
                    last = snapshot
                    last["elapsed_seconds"] = self.budget.elapsed if self.budget else 0.0
                    checked = len(last["round_reviews"])
                    if checkpoint and last["plan"] and checked > saved_round:
                        checkpoint({**last, "stop_reason": "調査途中の保存結果です。"})
                        saved_round = checked
            except (KeyboardInterrupt, BudgetExpired) as exc:
                if not last["plan"]:
                    raise
                interrupted = isinstance(exc, KeyboardInterrupt)
                last = {**last, "interrupted": interrupted, "stop_reason": (
                    "利用者の中断操作により、取得済みの範囲を保存しました。" if interrupted else "調査時間の上限に達しました。"
                )}
            last["elapsed_seconds"] = self.budget.elapsed if self.budget else 0.0
            return last

    def plan(self, state: DeepState) -> dict:
        self.research.progress("請求項を分解し、異なる観点からの調査計画を作成中")
        plan = self.research.model.ask(ResearchPlan, DEEP_PLAN_PROMPT, {"対象発明": state["description"]})
        for query in plan.queries:
            query.targets = list(dict.fromkeys(target for target in query.targets if target <= len(plan.elements)))
        return {"plan": plan, "next_queries": plan.queries}

    def patent_search(self, state: DeepState) -> dict:
        return self.research.search(state, state["next_queries"], state["round_number"])

    def literature_search(self, state: DeepState) -> dict:
        if self.crossref is None or state["literature_stopped"]:
            return {}
        works = dict(state["literature"])
        queried = set(state["literature_queries"])
        logs = list(state["literature_log"])
        stopped = False
        calls = 0
        rows = self.profile.literature_rows if self.profile else 8
        pages = self.profile.literature_pages if self.profile else 1
        for index, query in enumerate(state["next_queries"]):
            terms = " ".join(query.terms)
            require_abstract = index % 2 == 1
            key = (" ".join(sorted(term.casefold() for term in query.terms)), require_abstract)
            if key in queried:
                continue
            queried.add(key)
            calls += 1
            label = f"{terms}（要約あり）" if require_abstract else terms
            self.research.progress(f"第{state['round_number']}回の Crossref 検索を実行中")
            for page in range(pages):
                offset = page * rows
                options = {"rows": rows, "offset": offset} if self.profile else {}
                try:
                    results, total = self.crossref.search(terms, state["reference_date"], require_abstract=require_abstract, **options)
                except BudgetExpired:
                    return {"literature": works, "literature_queries": queried, "literature_log": logs, "literature_stopped": stopped}
                except SourceError as exc:
                    logs.append(Discovery(state["round_number"], "非特許文献", label, str(exc), failed=True))
                    stopped = exc.stop
                    break
                new = 0
                for work in results:
                    new += int(work.doi not in works)
                    stored = works.setdefault(work.doi, work)
                    stored.abstract = stored.abstract or work.abstract
                    stored.published = stored.published or work.published
                    if label not in stored.queries:
                        stored.queries.append(label)
                window = f"{offset + 1}–{offset + rows}件目、" if self.profile else ""
                logs.append(Discovery(state["round_number"], "非特許文献", label,
                                      f"{total} 件ヒット、{window}{len(results)} 件取得（新規 {new} 件）"))
                if len(results) < rows or offset + rows >= total:
                    break
            if stopped or calls >= (5 if self.profile else 3):
                break
        return {"literature": works, "literature_queries": queried, "literature_log": logs, "literature_stopped": stopped}

    def review(self, state: DeepState, *, final: bool = False) -> dict:
        if state["model_stopped"]:
            return {}
        rounds_left = 1 if final else self.rounds - state["round_number"] + 1
        if self.profile:
            rounds_left = min(rounds_left, 5)
        patents_left = self.research.review_limit - sum(item.review_attempted for item in state["candidates"].values())
        patent_budget = ceil(patents_left / rounds_left)
        if self.budget:
            patent_budget = min(patent_budget, int(self.budget.remaining() / (4 if final else 6)))
        updates = self.research.review_patents(state, patent_budget, ops_fulltext=True, detailed=bool(self.profile))
        current = {**state, **updates}
        if current["model_stopped"]:
            return updates

        plan = state["plan"]
        assert plan is not None
        works = dict(state["literature"])
        remaining = self.literature_limit - sum(work.review_attempted for work in works.values())
        budget = ceil(remaining / rounds_left)
        notices = list(current["notices"])
        terms = search_terms(state["queries"])
        ordered = sorted(works.values(), key=lambda work: (
            work.timing(state["reference_date"]) != "基準日前", -len(work.queries), -term_matches(work.title, terms), work.doi,
        ))
        for work in [item for item in ordered if item.passages and not item.review_attempted][:budget]:
            if self.budget and self.budget.remaining() < 2:
                break
            self.research.progress(f"論文・技術文献 {work.doi} を照合中")
            work.review_attempted = True
            try:
                excerpts = select_passages(work.passages, terms, detailed=bool(self.profile))
                if self.profile:
                    work.findings, work.summary = self.research.assess(work.doi, plan.elements, excerpts, id_label="DOI")
                else:
                    work.findings = self.research.analyze(work.doi, plan.elements, excerpts, id_label="DOI")
            except BudgetExpired:
                work.review_attempted = False
                break
            except ResearchError as exc:
                notices.append(f"DOI {work.doi} の照合を完了できませんでした。{exc}")
                if not isinstance(exc, ModelResponseError):
                    return {**updates, "literature": works, "notices": notices, "model_stopped": True}
        return {**updates, "literature": works, "notices": notices}

    def finish_review(self, state: DeepState) -> dict:
        return self.review(state, final=True)

    def revisit(self, state: DeepState) -> dict:
        if not self.profile or state["model_stopped"]:
            return {}
        plan = state["plan"]
        assert plan is not None
        candidates = dict(state["candidates"])
        notices = list(state["notices"])
        strength = {"unconfirmed": 0, "partial": 1, "match": 2}
        terms = search_terms(state["queries"])
        ranked = sorted((item for item in candidates.values() if item.summary and (item.matches or item.partials)), key=lambda item: (
            publication_timing(item.patent, state["reference_date"]) != "基準日前", -item.matches, -item.partials,
        ))
        for item in ranked[:8]:
            if self.budget.remaining() < 12:
                break
            unread = [p for p in item.patent.passages if (p.source, p.location) not in item.reviewed_locations]
            if not unread:
                continue
            number = item.patent.publication_number
            self.research.progress(f"主要公報 {number} の別の本文箇所を再照合中")
            excerpts = select_passages(unread, terms)
            try:
                findings, summary = self.research.assess(number, plan.elements, excerpts)
            except BudgetExpired:
                break
            except ResearchError as exc:
                notices.append(f"{number} の追加照合を完了できませんでした。{exc}")
                if not isinstance(exc, ModelResponseError):
                    break
                continue
            previous = item.summary
            item.summary = previous.model_copy(update={
                "points": list({(point.kind, point.quote): point for point in [*previous.points, *summary.points]}.values()),
                "sections": list(dict.fromkeys(previous.sections + summary.sections)),
                "excerpts": previous.excerpts + summary.excerpts, "characters": previous.characters + summary.characters,
                "distinction": "\n".join(dict.fromkeys(filter(None, [previous.distinction, summary.distinction]))),
            })
            item.findings = [new if strength[new.status] > strength[old.status] else old for old, new in zip(item.findings, findings)]
        return {"candidates": candidates, "notices": notices}

    def seed_candidates(self, state: DeepState) -> list[Candidate]:
        ops_available = self.research.ops is not None and not state["ops_stopped"]
        candidates = (
            item for item in state["candidates"].values()
            if item.patent.publication_number not in state["followed_seeds"] and (
                ops_available or self.research.eps is not None and any(
                    re.fullmatch(r"EP\d{7}[AB]\d", cited) and cited not in state["looked_up_citations"]
                    and (not state["offices"] or "EP" in state["offices"])
                    and cited not in state["candidates"] for cited in item.patent.cited_publications
                )
            )
        )
        return sorted(candidates, key=lambda item: (
            publication_timing(item.patent, state["reference_date"]) != "基準日前",
            -item.matches, -item.partials, not item.manual, -item.query_hits, item.patent.publication_number,
        ))

    def follow_links(self, state: DeepState) -> dict:
        candidates = dict(state["candidates"])
        trails = list(state["patent_trail"])
        followed = set(state["followed_seeds"])
        looked_up = set(state["looked_up_citations"])
        round_number = state["round_number"]
        ops = self.research.ops
        ops_stopped = state["ops_stopped"]
        offices = state["offices"]

        def call(method: str, number: str, fetch: Callable[[], tuple[T, str]], *, from_ops: bool) -> T | None:
            nonlocal ops_stopped
            self.research.progress(f"{number} の{method}を調査中")
            try:
                result, detail = fetch()
            except BudgetExpired:
                return None
            except SourceError as exc:
                trails.append(Discovery(round_number, method, number, str(exc), failed=True))
                ops_stopped = ops_stopped or (from_ops and exc.stop)
                return None
            trails.append(Discovery(round_number, method, number, detail))
            return result

        def eligible(number: str) -> bool:
            return not offices or number[:2] in offices

        for candidate in self.seed_candidates(state)[:self.profile.citation_seeds if self.profile else 2]:
            if self.budget and not self.budget.remaining():
                break
            patent = candidate.patent
            seed = patent.publication_number
            followed.add(seed)
            if ops is not None and not ops_stopped and not patent.cited_publications:
                def bibliography():
                    record = ops.fetch_biblio(seed)
                    return record, f"引用先 {len(record.cited_publications)} 件確認" if record else "書誌未取得"

                if record := call("引用情報", seed, bibliography, from_ops=True):
                    add_candidate(candidates, record, "EPO OPS（引用情報）")
                    patent = candidate.patent

            refs = [number for number in patent.cited_publications if number not in looked_up and number not in candidates and eligible(number)]
            attempted = 0
            for number in refs:
                use_ops = ops is not None and not ops_stopped
                use_eps = not use_ops and self.research.eps is not None and re.fullmatch(r"EP\d{7}[AB]\d", number)
                if not use_ops and not use_eps:
                    continue
                if attempted >= (self.profile.citations_per_seed if self.profile else 3):
                    break
                attempted += 1
                looked_up.add(number)

                def cited_record():
                    if use_ops:
                        return (record := ops.fetch_biblio(number)), "書誌取得" if record else "書誌未取得"
                    return self.research.eps.fetch(number), "欧州公報 XML 取得"

                if record := call("引用先", f"{seed} → {number}", cited_record, from_ops=use_ops):
                    add_candidate(candidates, record, f"{seed} の引用先")

            if ops is None or ops_stopped:
                continue

            def family():
                members = ops.fetch_family(seed)
                relevant = sorted((item for item in members if item.publication_number != seed and eligible(item.publication_number)),
                                  key=lambda item: (item.publication_date or date.max, item.publication_number))
                size = 24 if self.profile else 12
                return relevant[:size], f"対象 {len(relevant)} 件、最大{size}件を追加候補に使用"

            for member in call("特許ファミリー", seed, family, from_ops=True) or []:
                add_candidate(candidates, member, f"{seed} の特許ファミリー")
            if ops_stopped:
                continue

            def citing():
                result = ops.search_citing(seed, offices)
                return result.patents, f"{result.total if result.total is not None else '不明'} 件ヒット、{len(result.patents)} 件取得"

            for publication in call("引用元", seed, citing, from_ops=True) or []:
                if publication.publication_number != seed and eligible(publication.publication_number):
                    add_candidate(candidates, publication, f"{seed} を引用")
        return {
            "candidates": candidates, "patent_trail": trails, "looked_up_citations": looked_up,
            "followed_seeds": followed, "ops_stopped": ops_stopped,
            **self.follow_literature(state),
        }

    def follow_literature(self, state: DeepState) -> dict:
        if not self.profile or self.crossref is None or state["literature_stopped"]:
            return {}
        works = dict(state["literature"])
        followed = set(state["literature_seeds"])
        looked_up = set(state["looked_up_dois"])
        logs = list(state["literature_log"])
        stopped = False
        candidates = sorted((work for work in works.values() if work.doi not in followed and work.findings), key=lambda work: (
            work.timing(state["reference_date"]) != "基準日前", -sum(item.status == "match" for item in work.findings), -len(work.queries),
        ))
        for seed in candidates[:2]:
            if stopped or not self.budget.remaining():
                break
            followed.add(seed.doi)
            try:
                _, cited = self.crossref.lookup(seed.doi)
            except BudgetExpired:
                break
            except SourceError as exc:
                logs.append(Discovery(state["round_number"], "参考文献の取得", seed.doi, str(exc), failed=True))
                stopped = exc.stop
                continue
            new = [doi for doi in cited if doi not in looked_up and doi not in works]
            logs.append(Discovery(state["round_number"], "参考文献の探索", seed.doi, f"DOI 付き {len(cited)} 件、未取得 {len(new)} 件"))
            for doi in new[:4]:
                looked_up.add(doi)
                edge = f"{seed.doi} → {doi}"
                try:
                    work, _ = self.crossref.lookup(doi)
                except BudgetExpired:
                    break
                except SourceError as exc:
                    logs.append(Discovery(state["round_number"], "引用文献", edge, str(exc), failed=True))
                    stopped = exc.stop
                    if stopped:
                        break
                else:
                    if work:
                        work.queries.append(f"{seed.doi} の参考文献")
                        works[doi] = work
                    logs.append(Discovery(state["round_number"], "引用文献", edge, "書誌取得" if work else "書誌未取得"))
        return {"literature": works, "literature_log": logs, "literature_seeds": followed,
                "looked_up_dois": looked_up, "literature_stopped": stopped}

    def supervise(self, state: DeepState) -> dict:
        documents = evidence_documents(state)
        gaps = missing_elements(state, documents)
        round_number = state["round_number"]
        plan = state["plan"]
        assert plan is not None
        notes = list(state["notices"])
        next_queries: list[SearchQuery] = []
        can_follow = bool(self.seed_candidates(state)) or bool(
            self.profile and self.crossref and not state["literature_stopped"] and any(
                work.findings and work.doi not in state["literature_seeds"] for work in state["literature"].values()
            )
        )
        can_search = self.research.ops is not None and not state["ops_stopped"] or self.crossref is not None and not state["literature_stopped"]
        if self.budget and self.budget.remaining() < 2:
            reason = "検索・照合に使える時間を使い切り、最終集計に移りました。"
        elif round_number >= self.rounds:
            reason = "設定した調査ラウンド数に到達しました。"
        elif state["model_stopped"]:
            reason = "Azure OpenAI の接続または設定に関するエラーで調査を終了しました。"
        elif not (can_search or can_follow):
            reason = "利用可能な検索先と未追跡の特許公報がありません。"
        else:
            reason = "確認できた引用関係を調査します。"
            if can_search:
                self.research.progress(f"第{round_number}回の根拠と未確認の構成要件を見直し中")
                candidates = sorted(state["candidates"].values(), key=lambda item: (-item.matches, -item.query_hits))
                try:
                    directive = self.research.model.ask(NextRound, SUPERVISOR_PROMPT, {
                        "構成要件": plan.elements,
                        "完全一致の根拠が未確認の要件": gaps,
                        "検索履歴": [{"検索式": log.cql, "総ヒット": log.total, "取得": log.returned, "新規候補": log.unique_added,
                                   "対象要件": log.query.targets, "実行状況": log.status} for log in state["queries"]],
                        "引用・ファミリー探索": [asdict(entry) for entry in state["patent_trail"][-10:]],
                        "Crossref": [asdict(entry) for entry in state["literature_log"][-8:]],
                        "文献": [doc.briefing() for doc in documents[:12]],
                        "分類候補": [
                            {"文献": item.patent.publication_number, "名称": item.patent.title, "CPC": item.patent.classifications[:5]}
                            for item in candidates[:8]
                        ],
                    })
                except BudgetExpired:
                    return {"continue_research": False, "stop_reason": "検索の時間上限に達しました。",
                            "round_reviews": self.round_entry(state, gaps, "検索の時間上限に達しました。")}
                except ResearchError as exc:
                    notes.append(f"次の調査計画を作成できませんでした。{exc}")
                    reason = "監督モデルによる追加検索の立案を完了できませんでした。"
                else:
                    seen = {entry.query.key() for entry in state["queries"]}
                    for query in directive.queries:
                        if query.key() not in seen:
                            query.targets = list(dict.fromkeys(target for target in query.targets if target <= len(plan.elements)))
                            next_queries.append(query)
                            seen.add(query.key())
                    reason = directive.reason
                    if self.profile and gaps and len(next_queries) < 3 and self.research.ops is not None and not state["ops_stopped"]:
                        lexicon = state["queries"][0].query if state["queries"] else plan.queries[0]
                        for symbol in dict.fromkeys(code for item in candidates[:15] for code in item.patent.classifications):
                            if not re.fullmatch(r"[A-HY]\d{2}[A-Z](?:\d{1,4}/\d{2,6})?", symbol):
                                continue
                            query = SearchQuery(terms=lexicon.terms, japanese=lexicon.japanese, mode="classification",
                                                cpc=symbol, purpose=f"取得公報に実際に付与された CPC {symbol} を探索", targets=gaps)
                            if query.key() not in seen:
                                next_queries.append(query)
                                seen.add(query.key())
                            if len(next_queries) >= 3:
                                break
                    if self.profile and gaps and len(next_queries) < 2:
                        for original in plan.queries:
                            if len(original.terms) < 2:
                                continue
                            term = max(original.terms, key=lambda value: (" " in value, len(value)))
                            variant = SearchQuery(terms=[term], japanese=original.japanese, purpose="未確認要件に関する主要語の単独検索",
                                                  targets=[target for target in original.targets if target in gaps])
                            if variant.key() not in seen:
                                next_queries.append(variant)
                                seen.add(variant.key())
                            if len(next_queries) >= 2:
                                break
                    if not next_queries and can_follow:
                        reason += " 確認できた引用関係を調査します。"
            if next_queries or can_follow:
                return {
                    "next_queries": next_queries, "round_number": round_number + 1, "continue_research": True,
                    "notices": notes, "round_reviews": self.round_entry(state, gaps, reason),
                }
        return {"continue_research": False, "stop_reason": reason, "round_reviews": self.round_entry(state, gaps, reason), "notices": notes}

    @staticmethod
    def round_entry(state: DeepState, gaps: list[int], reason: str) -> list[RoundReview]:
        return [*state["round_reviews"], RoundReview(
            state["round_number"], len(state["candidates"]), len(state["literature"]), gaps, reason,
            sum(item.compared for item in state["candidates"].values()), sum(bool(work.findings) for work in state["literature"].values()),
        )]

    def synthesize(self, state: DeepState) -> dict:
        evidence = [doc for doc in evidence_documents(state) if doc.timing == "基準日前" and any(doc.strength())]
        if state["model_stopped"] or not evidence:
            return {}
        plan = state["plan"]
        assert plan is not None
        if self.budget:
            self.budget.finalizing = True
        self.research.progress("基準日前の引用根拠をまとめ、確認事項を整理中")
        selected = evidence[:16]
        if self.profile:
            focused = [
                doc for index in range(1, len(plan.elements) + 1)
                for doc in [candidate for candidate in evidence if any(f.element == index and f.quote for f in candidate.findings)][:2]
            ]
            selected = list({doc.reference: doc for doc in [*focused, *evidence[:24]]}.values())[:24]
        available = {doc.reference: doc for doc in selected}
        try:
            output = self.research.model.ask(Synthesis, DETAILED_SYNTHESIS_PROMPT if self.profile else SYNTHESIS_PROMPT, {
                "構成要件": plan.elements, "比較根拠": [doc.briefing() for doc in available.values()],
                "完全一致の根拠が未確認の要件": missing_elements(state, evidence),
            })
        except BudgetExpired:
            return {"notices": [*state["notices"], "時間上限により、文献別の照合結果を保存しました。"]}
        except ResearchError as exc:
            return {"notices": [*state["notices"], f"横断的な要約を作成できませんでした。{exc}"]}
        supported = [item for item in output.observations if all(ref in available for ref in item.references)]
        leads = [item for item in output.leads if all(ref in available for ref in item.references)]
        return {"synthesis": output.model_copy(update={"observations": supported, "leads": leads})}
