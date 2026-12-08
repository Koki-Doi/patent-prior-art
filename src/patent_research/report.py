import csv
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .deep import DeepState, evidence_documents, missing_elements
from .literature import Literature
from .models import DocumentSummary, publication_timing
from .sources import J_PLATPAT, google_query
from .workflow import Candidate, ResearchState

STATUSES = {"match": "一致", "partial": "部分一致", "unconfirmed": "確認できず"}
TIMING_ORDER = {"基準日前": 0, "基準日当日": 1, "基準日後": 2, "公開日不明": 3}
POINT_LABELS = {"problem": "課題", "mechanism": "技術構成", "effect": "記載された効果", "limitation": "条件・制約"}


def markdown(value: str) -> str:
    one_line = " ".join(value.split())
    return re.sub(r"([\\`*_{}\[\]<>|#!&])", r"\\\1", one_line)


def candidate_status(candidate: Candidate) -> str:
    if candidate.compared:
        return "照合済み"
    if candidate.patent.passages:
        return "未照合"
    return "書誌のみ"


def literature_status(work: Literature) -> str:
    if work.findings:
        return "本文・抜粋を照合済み" if work.fulltext else "要約を照合済み"
    return "未照合" if work.passages else "書誌のみ"


def render_document_summary(summary: DocumentSummary) -> list[str]:
    scope = " / ".join(markdown(section) for section in summary.sections)
    lines = [f"- 照合に使った範囲 **{scope}**。{summary.excerpts} 抜粋、計 {summary.characters:,} 文字。"]
    if not summary.points:
        lines.append("- 原文で裏付けを確認できた技術要約はありません。")
    for point in summary.points:
        source = f"（{markdown(point.source)}）" if point.source else ""
        lines.append(f"- **{POINT_LABELS[point.kind]}**　{markdown(point.statement)}　根拠 {markdown(point.location)}{source}「{markdown(point.quote)}」")
    for difference in summary.distinction.splitlines():
        lines.append(f"- **対象発明との対比**　{markdown(difference)}")
    return lines


def ordered_candidates(state: ResearchState) -> list[Candidate]:
    return sorted(state["candidates"].values(), key=lambda item: (
        TIMING_ORDER[publication_timing(item.patent, state["reference_date"])], not item.compared,
        -item.matches, -item.partials, -item.query_hits, item.patent.publication_number,
    ))


def render_report(state: ResearchState | DeepState, *, demo: bool = False) -> str:
    plan = state["plan"]
    assert plan is not None
    reference_date = state["reference_date"]
    candidates = ordered_candidates(state)
    compared = [candidate for candidate in candidates if candidate.compared]
    before = [candidate for candidate in candidates if publication_timing(candidate.patent, reference_date) == "基準日前"]
    lines = ["# 特許出願の先行技術調査", ""]
    if demo:
        lines += ["> オフラインデモ。公報番号、日付、原文、照合結果はすべて動作例のための架空データです。", ""]
    lines += [
        f"- 基準日 **{reference_date.isoformat()}**。基準日より前の公開を集計します。",
        f"- 自動検索の発行機関 **{', '.join(state['offices']) or '指定なし'}**",
        f"- 公報 **{len(candidates)} 件**、うち基準日前 **{len(before)} 件**、構成要件を照合済み **{len(compared)} 件**",
        "", "## 構成要件", "",
        *(f"{index}. {markdown(value)}" for index, value in enumerate(plan.elements, 1)),
    ]
    if "round_reviews" in state:
        lines += render_deep_summary(state, demo=demo)
    lines += ["", "## 検索履歴", ""]
    for index, log in enumerate(state["queries"], 1):
        lines += [f"### 検索 {index}（第{log.round}回）", "", markdown(log.query.purpose), ""]
        lines.append(f"- OPS 検索式 `{log.cql}`")
        if log.query.targets:
            lines.append(f"- 対象とした構成要件 **{', '.join(map(str, log.query.targets))}**")
        if log.returned is None:
            lines.append(f"- 実行状況 **{markdown(log.status)}**")
        else:
            total = str(log.total) if log.total is not None else "不明"
            lines.append(f"- OPS ヒット **{total} 件**。書誌取得 **{log.returned} 件**、重複を除く新規候補 **{log.unique_added} 件**。")
            if log.ranges:
                ranges = " / ".join(f"{first}–{last}件目で{count}件" for first, last, count in log.ranges)
                lines.append(f"- 取得範囲 {ranges}")
            if log.status != "実行済み":
                lines.append(f"- 実行状況 **{markdown(log.status)}**")
        terms = " / ".join(markdown(value) for value in log.query.japanese)
        lines.append(f"- J-PlatPat 用検索語 **{terms}**。検索画面で公開日の上限も指定します。 [J-PlatPat]({J_PLATPAT})")
        if not demo:
            link = google_query(log.query, reference_date, state["offices"])
            lines.append(f"- 英語の検索語と公開日の条件で検索します。 [Google Patents]({link})")
        lines.append("")

    lines += ["## 公報候補", ""]
    if candidates:
        lines += [
            "| 公報番号 | 名称 | 公開日 | 最先優先日 | 公開時期 | 照合 | 一致 / 部分一致 |",
            "|---|---|---|---|---|---|---|",
        ]
        for item in candidates:
            patent = item.patent
            number = patent.publication_number
            if not demo:
                number = f"[{number}](<{patent.source_url}>)"
            counts = f"{item.matches} / {item.partials}" if item.compared else "—"
            lines.append(
                f"| {number} | {markdown(patent.title)} | {patent.publication_date or '不明'} | "
                f"{patent.priority_date or '不明'} | {publication_timing(patent, reference_date)} | {candidate_status(item)} | {counts} |"
            )
    else:
        lines.append("この実行で取得・取込された公報はありません。上の検索履歴から検索の実行状況を確認できます。")

    if compared:
        lines += ["", "## 構成要件対照表", ""]
        for item in compared:
            patent = item.patent
            lines += [f"### {patent.publication_number}　{markdown(patent.title)}", ""]
            lines.append(f"- 文献の取得元 **{markdown(' / '.join(item.origins))}**")
            if patent.applicant:
                lines.append(f"- 出願人 **{markdown(patent.applicant)}**")
            if item.summary:
                lines.append(f"- 公開日 **{patent.publication_date or '不明'}**。最先優先日 **{patent.priority_date or '不明'}**。{publication_timing(patent, reference_date)}。")
                if patent.classifications:
                    lines.append(f"- 分類 **{markdown(' / '.join(patent.classifications))}**")
                if patent.family_id:
                    lines.append(f"- DOCDB ファミリー **{markdown(patent.family_id)}**")
                lines += render_document_summary(item.summary)
            if not demo:
                lines.append(f"- [公報原文・書誌](<{patent.source_url}>)")
            lines += [
                "", "| 要件 | 照合 | 原文の箇所と抜粋 | 照合メモ |", "|---|---|---|---|",
            ]
            for finding in item.findings:
                excerpt = f"{markdown(finding.location)}　『{markdown(finding.quote)}』" if finding.quote else "—"
                if finding.source:
                    excerpt += f"（{markdown(finding.source)}）"
                lines.append(f"| {finding.element} | {STATUSES[finding.status]} | {excerpt} | {markdown(finding.note)} |")
            lines.append("")

    if state["notices"]:
        lines += ["", "## 取得・分析の状況", "", *(f"- {markdown(value)}" for value in state["notices"])]
    if "round_reviews" in state:
        lines += render_deep_details(state, demo=demo)
    lines += [
        "", "## 確認事項", "",
        "- 公報の公開日で基準日前を集計しています。優先日だけが早い公報や基準日当日の公報は、適用される制度と原資料を確認してください。",
        "- 照合対象は取得・取込できた本文の一部です。引用は入力した箇所との文字列照合を経ています。要件の解釈と開示の評価は原公報全体で確認してください。",
        "- 複数の公報に分散する記載は各公報の表に記録しています。新規性・進歩性の判断には、追加調査と個別の評価が必要です。",
    ]
    return "\n".join(lines) + "\n"


def render_deep_summary(state: DeepState, *, demo: bool) -> list[str]:
    documents = evidence_documents(state)
    prior = [doc for doc in documents if doc.timing == "基準日前"]
    plan = state["plan"]
    assert plan is not None
    refs = {doc.reference: doc.url for doc in documents}

    def link(reference: str) -> str:
        return markdown(reference) if demo else f"[{markdown(reference)}](<{refs[reference]}>)"

    def list_refs(references: list[str]) -> str:
        limit = 18 if state["detailed"] else 8
        rendered = ", ".join(map(link, references[:limit]))
        return f"{rendered} ほか{len(references) - limit}件" if len(references) > limit else rendered or "—"

    all_elements = [doc.reference for doc in prior if doc.strength()[0] == len(plan.elements)]
    gaps = missing_elements(state, documents)
    lines = [
        "", "## 基準日前の根拠", "",
        f"- 実行した調査 **{state['round_number']} ラウンド**。{markdown(state['stop_reason'])}",
        f"- 全要件に一致の根拠が見つかった単独文献 **{len(all_elements)} 件**。{list_refs(all_elements)}",
        f"- 一致の根拠が未確認の要件 **{', '.join(map(str, gaps)) if gaps else 'なし'}**",
        "", "| 要件 | 一致の根拠 | 部分一致の根拠 | 主に対象とした検索 |", "|---|---|---|---|",
    ]
    if state["detailed"]:
        lines = [*render_scope(state), *lines]
    for index in range(1, len(plan.elements) + 1):
        match = [doc.reference for doc in prior if any(finding.element == index and finding.status == "match" for finding in doc.findings)]
        partial = [doc.reference for doc in prior if any(finding.element == index and finding.status == "partial" for finding in doc.findings)]
        searches = ", ".join(str(slot) for slot, log in enumerate(state["queries"], 1) if index in log.query.targets)
        lines.append(f"| {index} | {list_refs(match)} | {list_refs(partial)} | {searches or '—'} |")
    if state["synthesis"]:
        synthesis = state["synthesis"]
        if synthesis.observations:
            lines += ["", "### 文献を横断した所見", ""]
            lines += [f"- {markdown(item.statement)} {list_refs(item.references)}" for item in synthesis.observations]
        if synthesis.leads:
            lines += ["", "### 出願に向けた技術候補", ""]
            for lead in synthesis.leads:
                lines += [
                    f"- **構成案**　{markdown(lead.mechanism)}",
                    f"  - 差分　{markdown(lead.difference)} {list_refs(lead.references)}",
                    f"  - 検討が必要な点　{markdown(lead.uncertainty)}",
                    f"  - 試作で確かめる項目　{markdown(lead.validation)}",
                ]
        if synthesis.next_checks:
            lines += ["", "### 残る確認事項", "", *(f"- {markdown(item)}" for item in synthesis.next_checks)]
    return lines


def render_scope(state: DeepState) -> list[str]:
    elapsed = round(state["elapsed_seconds"])
    duration = round(state["budget_seconds"] / 60, 1)
    published = list(state["candidates"].values())
    literature = list(state["literature"].values())
    checked = [item for item in published if item.compared]
    papers = [work for work in literature if work.findings]
    body = sum(item.summary is not None and any(part.casefold() not in ("要約", "abstract") for part in item.summary.sections) for item in checked)
    paper_body = sum(work.fulltext != [] for work in papers)
    jurisdictions = Counter(item.patent.publication_number[:2] for item in published)
    families = {item.patent.family_id for item in published if item.patent.family_id}
    return [
        "", "## 調査範囲と本文確認の内訳", "",
        f"- 実行時間 **{elapsed // 60} 分 {elapsed % 60} 秒**。設定した目安 **{duration:g} 分**。",
        f"- 特許公報 **{len(published)} 件**を取得・取込、**{len(checked)} 件**を照合（請求項・明細書などの抜粋 **{body} 件**、要約のみ **{len(checked) - body} 件**）。根拠付き技術要約 **{sum(bool(item.summary and item.summary.points) for item in checked)} 件**。",
        f"- 非特許文献 **{len(literature)} 件**を取得・取込、**{len(papers)} 件**を照合（取込本文・抜粋 **{paper_body} 件**、要約のみ **{len(papers) - paper_body} 件**）。根拠付き技術要約 **{sum(bool(work.summary and work.summary.points) for work in papers)} 件**。",
        f"- 公報の発行機関別件数 **{', '.join(f'{office} {count}' for office, count in jurisdictions.most_common()) or '該当なし'}**。DOCDB ファミリー ID が確認できた範囲で **{len(families)} ファミリー**。",
        f"- キーワード検索の OPS 取得ページ **{sum(len(query.ranges) for query in state['queries'])}**。引用・ファミリー探索の記録 **{len(state['patent_trail'])}**。Crossref 検索・参考文献探索の記録 **{len(state['literature_log'])}**。",
        "- 公報・文献の取得数には、書誌情報までの候補も含まれます。数値と除外理由は取得履歴を参照してください。",
    ]


def render_deep_details(state: DeepState, *, demo: bool) -> list[str]:
    lines = ["", "## ラウンドごとの調査判断", ""]
    for review in state["round_reviews"]:
        gaps = ", ".join(map(str, review.gaps)) if review.gaps else "なし"
        lines.append(f"- 第{review.round}回。累計で公報 {review.patent_count} 件（照合 {review.reviewed_patents} 件）、非特許文献 {review.literature_count} 件（照合 {review.reviewed_literature} 件）。未確認要件 {gaps}。{markdown(review.decision)}")
    for title, records in (("引用・ファミリーの探索", state["patent_trail"]), ("非特許文献の検索履歴", state["literature_log"])):
        if records:
            lines += ["", f"## {title}", "", "| 回 | 方法 | 対象・検索語 | 結果 |", "|---|---|---|---|"]
            for record in records:
                lines.append(f"| {record.round} | {markdown(record.method)} | {markdown(record.query)} | {markdown(record.detail)} |")
    if not state["literature"]:
        return lines
    lines += [
        "", "## 非特許文献", "",
        "| DOI | 名称 | 公開日 | 公開時期 | 照合 |", "|---|---|---|---|---|",
    ]
    works = sorted(state["literature"].values(), key=lambda item: (
        item.timing(state["reference_date"]) != "基準日前", not item.findings, item.doi,
    ))
    for work in works:
        doi = markdown(work.doi) if demo else f"[{markdown(work.doi)}](<{work.url}>)"
        status = literature_status(work)
        lines.append(f"| {doi} | {markdown(work.title)} | {work.published.display if work.published else '不明'} | {work.timing(state['reference_date'])} | {status} |")
    reviewed = [work for work in works if work.summary]
    if reviewed:
        lines += ["", "### 非特許文献ごとの技術要約", ""]
        for work in reviewed:
            lines += [f"#### {markdown(work.doi)}　{markdown(work.title)}", ""]
            if work.venue or work.authors:
                lines.append(f"- 掲載先・著者　{markdown(' / '.join(filter(None, [work.venue, work.authors])))}")
            lines += render_document_summary(work.summary)
            lines += [f"- [原文・DOI](<{work.url}>)" if not demo else "", ""]
    citations = [(work, finding) for work in works for finding in work.findings if finding.quote]
    if citations:
        lines += ["", "### 非特許文献の引用根拠", "", "| DOI | 要件 | 照合 | 箇所と原文の抜粋 | 照合メモ |", "|---|---|---|---|---|"]
        for work, finding in citations:
            doi = markdown(work.doi) if demo else f"[{markdown(work.doi)}](<{work.url}>)"
            lines.append(f"| {doi} | {finding.element} | {STATUSES[finding.status]} | {markdown(finding.location)}「{markdown(finding.quote)}」 | {markdown(finding.note)} |")
    return lines


def spreadsheet_cell(value: str) -> str:
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")) else value


def report_folder(output: Path, *, demo: bool = False) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="demo-" if demo else "research-", dir=output))


@contextmanager
def atomic_output(path: Path, *, encoding: str, newline: str | None = None):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding=encoding, newline=newline, dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            yield handle
        temporary.replace(path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def write_checkpoint(state: DeepState, folder: Path) -> None:
    with atomic_output(folder / "report.md", encoding="utf-8") as handle:
        handle.write(render_report(state))


def write_reports(state: ResearchState | DeepState, output: Path, *, demo: bool = False, folder: Path | None = None) -> Path:
    folder = folder or report_folder(output, demo=demo)
    with atomic_output(folder / "patents.csv", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "公報番号", "名称", "公開日", "最先優先日", "公開時期", "出願人", "ファミリー ID", "分類", "取得元",
            "照合状態", "一致要件数", "部分一致要件数", "原文 URL",
        ])
        for candidate in ordered_candidates(state):
            patent = candidate.patent
            writer.writerow([spreadsheet_cell(str(value)) for value in (
                patent.publication_number, patent.title, patent.publication_date or "", patent.priority_date or "",
                publication_timing(patent, state["reference_date"]), patent.applicant, patent.family_id,
                " / ".join(patent.classifications), " / ".join(candidate.origins), candidate_status(candidate),
                candidate.matches if candidate.compared else "", candidate.partials if candidate.compared else "",
                "" if demo else patent.source_url,
            )])
    if "literature" in state:
        with atomic_output(folder / "literature.csv", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["DOI", "名称", "文献種別", "公開日", "公開時期", "照合状態", "検索語", "原文 URL"])
            for work in sorted(state["literature"].values(), key=lambda item: item.doi):
                writer.writerow([spreadsheet_cell(value) for value in (
                    work.doi, work.title, work.publication_type, work.published.display if work.published else "",
                    work.timing(state["reference_date"]), literature_status(work),
                    " / ".join(work.queries), "" if demo else work.url,
                )])
        if state["detailed"]:
            with atomic_output(folder / "evidence.csv", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["公報番号・DOI", "名称", "公開時期", "要件番号", "照合", "箇所", "取得元", "原文抜粋", "メモ", "原文 URL"])
                for document in evidence_documents(state):
                    for finding in document.findings:
                        writer.writerow([spreadsheet_cell(str(value)) for value in (
                            document.reference, document.title, document.timing, finding.element, STATUSES[finding.status],
                            finding.location, finding.source, finding.quote, finding.note, "" if demo else document.url,
                        )])
    with atomic_output(folder / "report.md", encoding="utf-8") as handle:
        handle.write(render_report(state, demo=demo))
    return folder
