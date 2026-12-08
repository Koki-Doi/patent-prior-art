import re
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlencode
from xml.etree.ElementTree import Element, ParseError

import httpx
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from .budget import TimeBudget
from .models import Passage, Patent, ResearchError, SearchQuery, normalize_publication

OPS = "https://ops.epo.org/3.2"
EPS = "https://data.epo.org/publication-server/rest/v1.2/patents"
J_PLATPAT = "https://www.j-platpat.inpit.go.jp/p0100"
RESULTS_PER_QUERY = 12
OPS_FULLTEXT_OFFICES = frozenset("EP WO AT BE BG CA CH CY CZ DK EE ES FR GB GR HR IE IT LT LU MC MD ME NO PL PT RO RS SE SK".split())


class SourceError(ResearchError):
    def __init__(self, message: str, *, stop: bool = False):
        super().__init__(message)
        self.stop = stop


def cql_query(query: SearchQuery, reference_date: date, offices: tuple[str, ...]) -> str:
    clauses = [f'ta="{term}"' for term in query.terms]
    if query.mode == "any" and len(clauses) > 1:
        clauses = [f"({' or '.join(clauses)})"]
    if query.mode == "classification":
        clauses = []
    if query.cpc:
        clauses.append(f'cpc=/low "{query.cpc}"')
    if offices:
        clauses.append(f"({' or '.join(f'pn={office}' for office in offices)})")
    clauses.extend([f"pd < {reference_date:%Y%m%d}", "pd > 00000000"])
    return " and ".join(clauses)


def google_query(query: SearchQuery, reference_date: date, offices: tuple[str, ...]) -> str:
    terms = [f'"{term}"' for term in query.terms]
    if query.mode == "any" and len(terms) > 1:
        terms = [f"({' OR '.join(terms)})"]
    if query.mode == "classification":
        terms = []
    if query.cpc:
        terms.append(query.cpc)
    params = [("q", " ".join(terms)), ("before", f"publication:{reference_date:%Y%m%d}")]
    params.extend(("country", office) for office in offices)
    return "https://patents.google.com/?" + urlencode(params)


def parse_date(value: str) -> date | None:
    if re.fullmatch(r"\d{8}", value):
        try:
            return datetime.strptime(value, "%Y%m%d").date()
        except ValueError:
            pass
    return None


def node_text(node: Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def preferred_language(nodes: list[Element], original: str = "en") -> Element | None:
    if not nodes:
        return None
    return next((node for node in nodes if node.get("lang", "").casefold() == original.casefold()), nodes[0])


def section_passages(root: Element, section_name: str, language: str) -> list[Passage]:
    kinds = {"claims": ("claim", "請求項"), "description": ("p", "段落"), "abstract": ("p", "要約")}
    item, label = kinds[section_name]
    section = preferred_language(root.findall(f"./{{*}}{section_name}"), language)
    if section is None:
        return []
    passages = []
    for index, node in enumerate(section.findall(f".//{{*}}{item}") or [section], 1):
        if value := node_text(node):
            position = node.get("num") or node.get("id") or str(index)
            passages.append(Passage(location=f"{label} {position}"[:100], text=value[:16000]))
    return passages


def abstract_passages(record: Element) -> list[Passage]:
    abstract = preferred_language(record.findall("./{*}abstract"))
    if abstract is None:
        return []
    paragraphs = [node_text(p) for p in abstract.findall("./{*}p")]
    text = " ".join(part for part in paragraphs if part) or node_text(abstract)
    return [Passage(location="要約", text=text[:16000])] if text else []


def citations(numbers: list[str]) -> list[str]:
    normalized = []
    for value in numbers:
        try:
            normalized.append(normalize_publication(value))
        except ValueError:
            continue
    return list(dict.fromkeys(normalized))[:100]


def read_xml(content: bytes) -> Element:
    if len(content) > 8_000_000:
        raise SourceError("応答が 8 MB を超えています。")
    try:
        return ElementTree.fromstring(content)
    except (ParseError, DefusedXmlException):
        raise SourceError("特許データの XML を読み込めませんでした。") from None


@dataclass
class SearchResult:
    patents: list[Patent]
    total: int | None


def parse_ops(content: bytes) -> SearchResult:
    root = read_xml(content)
    search = root.find(".//{*}biblio-search")
    if search is None:
        raise SourceError("EPO OPS の検索結果を読み取れませんでした。")
    raw_total = search.get("total-result-count", "")
    total = int(raw_total) if raw_total.isdecimal() else None
    patents = parse_ops_records(search)
    if not patents and total:
        raise SourceError("EPO OPS は検索結果を返しましたが、書誌情報を取得できませんでした。")
    return SearchResult(patents, total)


def parse_ops_records(root: Element) -> list[Patent]:
    patents = []
    for record in root.findall(".//{*}exchange-document"):
        biblio = record.find("./{*}bibliographic-data")
        if biblio is None:
            continue
        country = record.get("country", "")
        number = record.get("doc-number", "")
        kind = record.get("kind", "")
        pub_date = None
        for doc in biblio.findall("./{*}publication-reference/{*}document-id"):
            identity = tuple(node_text(doc.find(f"./{{*}}{tag}")) for tag in ("country", "doc-number", "kind"))
            if doc.get("document-id-type") == "docdb" and identity == (country, number, kind):
                pub_date = parse_date(node_text(doc.find("./{*}date")))
                break
        priority_dates = [
            parsed for claim in biblio.findall("./{*}priority-claims/{*}priority-claim/{*}document-id/{*}date")
            if (parsed := parse_date(node_text(claim))) is not None
        ]
        classes = []
        for classification in biblio.findall("./{*}patent-classifications/{*}patent-classification"):
            parts = [node_text(classification.find(f"./{{*}}{tag}")) for tag in ("section", "class", "subclass", "main-group", "subgroup")]
            if all(parts):
                classes.append("".join(parts[:4]) + "/" + parts[4])
        applicant_names = biblio.findall("./{*}parties/{*}applicants/{*}applicant/{*}applicant-name/{*}name")
        title = node_text(preferred_language(biblio.findall("./{*}invention-title")))
        cited = [
            "".join(node_text(doc.find(f"./{{*}}{tag}")) for tag in ("country", "doc-number", "kind"))
            for doc in biblio.findall("./{*}references-cited/{*}citation/{*}patcit/{*}document-id")
            if doc.get("document-id-type") == "docdb"
        ]
        try:
            publication_number = normalize_publication(country + number + kind)
        except ValueError:
            continue
        patents.append(Patent(
            publication_number=publication_number,
            title=title[:600] or "名称未収録",
            publication_date=pub_date,
            priority_date=min(priority_dates, default=None),
            applicant=" / ".join(dict.fromkeys(map(node_text, applicant_names)))[:500],
            family_id=record.get("family-id", "")[:100],
            classifications=list(dict.fromkeys(classes))[:60],
            passages=abstract_passages(record),
            cited_publications=citations(cited),
        ))
    return patents


def parse_eps(content: bytes, expected_number: str, pdf_url: str) -> Patent:
    root = read_xml(content)
    actual = root.get("country", "") + root.get("doc-number", "").zfill(7) + root.get("kind", "")
    if actual != expected_number:
        raise SourceError("取得した XML の公報番号が一致しません。")
    language = root.get("lang", "en")
    biblio = root.find("./{*}SDOBI")
    if biblio is None:
        biblio = root.find("./{*}bibliographic-data")
    title = ""
    priority_dates = []
    applicants = []
    if biblio is not None:
        title = node_text(preferred_language(biblio.findall(".//{*}invention-title"), language))
        if not title:
            titles = biblio.findall(".//{*}B540/{*}B542")
            languages = list(map(node_text, biblio.findall(".//{*}B540/{*}B541")))
            if titles:
                index = languages.index(language) if language in languages else 0
                title = node_text(titles[index] if index < len(titles) else titles[0])
        date_nodes = biblio.findall(".//{*}B320/{*}date") + biblio.findall(".//{*}priority-claim/{*}date")
        priority_dates = [parsed for node in date_nodes if (parsed := parse_date(node_text(node))) is not None]
        applicants = biblio.findall(".//{*}B731/{*}snm") + biblio.findall(".//{*}applicant/{*}addressbook/{*}name")

    passages = [passage for name in ("claims", "abstract", "description") for passage in section_passages(root, name, language)]
    return Patent(
        publication_number=expected_number,
        title=title[:600] or "名称未収録",
        publication_date=parse_date(root.get("date-publ", "")),
        priority_date=min(priority_dates, default=None),
        applicant=" / ".join(dict.fromkeys(map(node_text, applicants)))[:500],
        passages=passages[:500],
        cited_publications=citations([node.get("dnum", "") for node in root.findall("./{*}description//{*}patcit")]),
        url=pdf_url,
    )


class EuropeanPublicationServer:
    def __init__(self, http: httpx.Client, budget: TimeBudget | None = None):
        self.http = http
        self.budget = budget

    def fetch(self, number: str) -> Patent:
        try:
            expected = normalize_publication(number)
        except ValueError as exc:
            raise SourceError(str(exc)) from None
        match = re.fullmatch(r"EP(\d{7})([AB]\d)", expected)
        if not match:
            raise SourceError("EP1004359B1 のように、種別コードを含む EP 公報番号を指定してください。")
        base = f"{EPS}/EP{match[1]}NW{match[2]}"
        try:
            request_options = {"timeout": self.budget.timeout(20)} if self.budget else {}
            response = self.http.get(f"{base}/document.xml", **request_options)
        except httpx.RequestError:
            raise SourceError("欧州公報サーバーに接続できませんでした。") from None
        if response.status_code != 200:
            raise SourceError(f"欧州公報サーバーから XML を取得できませんでした（HTTP {response.status_code}）。種別コードと XML の有無を確認してください。")
        return parse_eps(response.content, expected, f"{base}/document.pdf")


class OpsClient:
    def __init__(self, http: httpx.Client, key: str, secret: str, *, result_limit: int = RESULTS_PER_QUERY, budget: TimeBudget | None = None):
        self.http = http
        self.credentials = (key, secret)
        self.token: str | None = None
        self.result_limit = result_limit
        self.budget = budget
        self.last_request: dict[str, float] = {}

    def request_options(self, kind: str) -> dict:
        if self.budget is None:
            return {}
        intervals = {"search": 6.1, "family": 1.1, "retrieval": 0.35, "auth": 0.0}
        self.last_request[kind] = self.budget.pace(self.last_request.get(kind), intervals[kind])
        return {"timeout": self.budget.timeout(20)}

    def authenticate(self) -> str:
        try:
            response = self.http.post(
                f"{OPS}/auth/accesstoken", auth=self.credentials,
                data={"grant_type": "client_credentials"},
                **self.request_options("auth"),
            )
        except httpx.RequestError:
            raise SourceError("EPO OPS の認証サーバーに接続できませんでした。", stop=True) from None
        if response.status_code != 200:
            raise SourceError(f"EPO OPS の認証に失敗しました（HTTP {response.status_code}）。接続設定とキーを確認してください。", stop=True)
        try:
            token = response.json()["access_token"]
            if isinstance(token, str) and token:
                return token
        except (ValueError, AttributeError, KeyError, TypeError):
            pass
        raise SourceError("EPO OPS の認証応答からアクセストークンを取得できませんでした。", stop=True)

    def get(self, path: str, params: dict[str, str] | None = None, *, family: bool = False, accept: str = "application/xml") -> httpx.Response:
        service = "family" if family else "published-data"
        kind = "family" if family else "search" if path.startswith("search/") else "retrieval"
        for attempt in range(2):
            self.token = self.token or self.authenticate()
            try:
                response = self.http.get(
                    f"{OPS}/rest-services/{service}/{path}", params=params,
                    headers={"Authorization": f"Bearer {self.token}", "Accept": accept},
                    **self.request_options(kind),
                )
            except httpx.RequestError:
                raise SourceError("EPO OPS に接続できませんでした。", stop=True) from None
            if response.status_code == 401:
                self.token = None
                continue
            if (self.budget and attempt == 0 and response.status_code in (429, 503)
                    and self.budget.backoff(response.headers.get("retry-after", ""), default=8)):
                continue
            break
        if response.status_code not in (200, 206, 404):
            raise SourceError(
                f"EPO OPS から応答を取得できませんでした（HTTP {response.status_code}）。",
                stop=response.status_code in (401, 403, 429, 503),
            )
        return response

    def search(self, cql: str, *, first: int = 1, size: int | None = None) -> SearchResult:
        count = size if size is not None else self.result_limit
        last = min(first + count - 1, 2000)
        response = self.get("search/biblio", {"q": cql, "Range": f"{first}-{last}"})
        if response.status_code == 404:
            try:
                root = read_xml(response.content)
            except SourceError:
                pass
            else:
                details = (node_text(node).casefold() for node in root.iter() if node.tag.rsplit("}", 1)[-1] in {"message", "description"})
                if any(detail.startswith(("no results", "no documents found", "no records found")) for detail in details):
                    return SearchResult([], 0)
            raise SourceError("EPO OPS の検索結果を取得できませんでした（HTTP 404）。")
        return parse_ops(response.content)

    @staticmethod
    def docdb(publication_number: str) -> str | None:
        match = re.fullmatch(r"([A-Z]{2})([A-Z0-9]*\d)([A-Z]\d{0,2})", publication_number)
        return ".".join(match.groups()) if match else None

    def fetch_biblio(self, publication_number: str) -> Patent | None:
        docdb = self.docdb(publication_number)
        reference = f"docdb/{docdb}" if docdb else f"epodoc/{publication_number}"
        response = self.get(f"publication/{reference}/biblio")
        records = [] if response.status_code == 404 else parse_ops_records(read_xml(response.content))
        if exact := next((record for record in records if record.publication_number == publication_number), None):
            return exact
        # Some printed citations omit the numeric kind suffix, for example FR2703156A.
        partial = re.fullmatch(r"([A-Z]{2}[A-Z0-9]*\d)([A-Z])", publication_number)
        if not partial:
            return None
        response = self.get(f"publication/epodoc/{partial[1]}/biblio")
        if response.status_code == 404:
            return None
        related = [
            record for record in parse_ops_records(read_xml(response.content))
            if re.fullmatch(re.escape(publication_number) + r"\d{1,2}", record.publication_number)
        ]
        return min(related, key=lambda record: (record.publication_date or date.max, record.publication_number), default=None)

    def fetch_family(self, publication_number: str) -> list[Patent]:
        if not (docdb := self.docdb(publication_number)):
            return []
        response = self.get(f"publication/docdb/{docdb}/biblio", family=True, accept="application/ops+xml")
        return parse_ops_records(read_xml(response.content)) if response.status_code != 404 else []

    def search_citing(self, publication_number: str, offices: tuple[str, ...]) -> SearchResult:
        docdb = self.docdb(publication_number)
        reference = "".join(docdb.split(".")[:2]) if docdb else publication_number
        cql = f"ct={reference}"
        if offices:
            cql += f" and ({' or '.join(f'pn={office}' for office in offices)})"
        return self.search(cql)

    def fetch_section(self, publication_number: str, section: str) -> list[Passage]:
        if section not in ("claims", "description") or not (docdb := self.docdb(publication_number)):
            return []
        response = self.get(f"publication/docdb/{docdb}/{section}", accept="application/fulltext+xml")
        if response.status_code == 404:
            return []
        for record in read_xml(response.content).findall(".//{*}fulltext-document"):
            identities = [
                "".join(node_text(doc.find(f"./{{*}}{tag}")) for tag in ("country", "doc-number", "kind"))
                for doc in record.findall("./{*}bibliographic-data/{*}publication-reference/{*}document-id")
            ]
            if publication_number in citations(identities):
                return section_passages(record, section, "en")[:500]
        raise SourceError(f"EPO OPS の本文応答で {publication_number} の公報番号を照合できませんでした。")

    def fetch_abstract(self, publication_number: str) -> list[Passage]:
        if not (docdb := self.docdb(publication_number)):
            return []
        response = self.get(f"publication/docdb/{docdb}/abstract")
        if response.status_code == 404:
            return []
        for record in read_xml(response.content).findall(".//{*}exchange-document"):
            identity = record.get("country", "") + record.get("doc-number", "") + record.get("kind", "")
            try:
                identity = normalize_publication(identity)
            except ValueError:
                continue
            if identity == publication_number and (passages := abstract_passages(record)):
                return passages
        return []
