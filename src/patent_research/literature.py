import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from html.parser import HTMLParser
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .budget import TimeBudget
from .models import DocumentSummary, Passage, VerifiedFinding
from .sources import SourceError

CROSSREF = "https://api.crossref.org/works"
WORK_FIELDS = "DOI,title,published,published-online,published-print,posted,abstract,type,container-title,author"
DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s]+")


class TextFromMarkup(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def plain_text(markup: str) -> str:
    parser = TextFromMarkup()
    parser.feed(markup)
    parser.close()
    return " ".join(" ".join(parser.parts).split())


@dataclass(frozen=True)
class PublicationInterval:
    display: str
    first: date
    last: date

    def timing(self, target: date) -> str:
        if self.last < target:
            return "基準日前"
        if self.first > target:
            return "基準日後"
        if self.first == self.last == target:
            return "基準日当日"
        return "公開時期の確認が必要"


def publication_interval(value: object) -> PublicationInterval | None:
    if not isinstance(value, dict):
        return None
    try:
        parts = value["date-parts"][0]
        if not isinstance(parts, list) or not 1 <= len(parts) <= 3 or not all(type(part) is int for part in parts):
            return None
        first = date(*(parts + [1] * (3 - len(parts))))
        if len(parts) == 3:
            return PublicationInterval(first.isoformat(), first, first)
        if len(parts) == 2:
            last = date(first.year, first.month, calendar.monthrange(first.year, first.month)[1])
            return PublicationInterval(first.isoformat()[:7], first, last)
        return PublicationInterval(first.isoformat()[:4], first, date(first.year, 12, 31))
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


@dataclass
class Literature:
    doi: str
    title: str
    published: PublicationInterval | None
    publication_type: str
    abstract: str
    queries: list[str] = field(default_factory=list)
    findings: list[VerifiedFinding] = field(default_factory=list)
    review_attempted: bool = False
    venue: str = ""
    authors: str = ""
    fulltext: list[Passage] = field(default_factory=list)
    summary: DocumentSummary | None = None

    @property
    def url(self) -> str:
        return f"https://doi.org/{quote(self.doi, safe='/')}"

    def timing(self, target: date) -> str:
        return self.published.timing(target) if self.published else "公開日不明"

    @property
    def passage(self) -> Passage:
        return Passage(location="要約", text=self.abstract, source="Crossref")

    @property
    def passages(self) -> list[Passage]:
        return ([self.passage] if self.abstract else []) + self.fulltext


class LiteratureInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doi: str
    title: str = Field(min_length=1, max_length=600)
    year: int | None = Field(default=None, ge=1, le=9999)
    published: date | None = None
    venue: str = Field(default="", max_length=500)
    authors: str = Field(default="", max_length=500)
    passages: list[Passage] = Field(min_length=1, max_length=500)

    @field_validator("doi")
    @classmethod
    def validate_doi(cls, value: str) -> str:
        if not DOI_PATTERN.fullmatch(value):
            raise ValueError("有効な DOI を入力してください。")
        return value.lower()

    def work(self) -> Literature:
        interval = None
        if self.published:
            interval = PublicationInterval(self.published.isoformat(), self.published, self.published)
        elif self.year:
            interval = publication_interval({"date-parts": [[self.year]]})
        return Literature(
            self.doi, self.title, interval, "取込資料", "", queries=["本文・抜粋の取込"],
            venue=self.venue, authors=self.authors,
            fulltext=[passage.model_copy(update={"source": "取込資料"}) for passage in self.passages],
        )


def parse_work(item: object) -> Literature | None:
    if not isinstance(item, dict):
        return None
    doi = item.get("DOI")
    titles = item.get("title")
    if not isinstance(doi, str) or not DOI_PATTERN.fullmatch(doi):
        return None
    if not isinstance(titles, list) or not titles or not isinstance(titles[0], str):
        return None
    dates = [
        interval for key in ("published-online", "published-print", "published", "posted")
        if (interval := publication_interval(item.get(key)))
    ]
    abstract = item.get("abstract")
    kind = item.get("type")
    venue = item.get("container-title")
    authors = item.get("author")
    names = []
    if isinstance(authors, list):
        for author in authors[:5]:
            if isinstance(author, dict):
                names.append(" ".join(author[key] for key in ("given", "family", "name") if isinstance(author.get(key), str)))
    return Literature(
        doi=doi.lower(), title=plain_text(titles[0])[:600] or "名称未収録",
        published=min(dates, key=lambda period: (period.last, -len(period.display)), default=None),
        publication_type=kind if isinstance(kind, str) else "",
        abstract=plain_text(abstract)[:16000] if isinstance(abstract, str) else "",
        venue=plain_text(venue[0])[:500] if isinstance(venue, list) and venue and isinstance(venue[0], str) else "",
        authors=", ".join(name for name in names if name)[:500],
    )


class CrossrefClient:
    def __init__(self, http: httpx.Client, email: str = "", budget: TimeBudget | None = None):
        self.http = http
        self.email = email
        self.budget = budget
        self.last_request: float | None = None
        self.interval = 1.3

    def search(self, terms: str, reference_date: date, *, require_abstract: bool = False, rows: int = 8, offset: int = 0) -> tuple[list[Literature], int]:
        if reference_date == date.min:
            return [], 0
        publication_filter = f"until-pub-date:{reference_date - timedelta(days=1)}"
        if require_abstract:
            publication_filter += ",has-abstract:true"
        params = {
            "query.bibliographic": terms, "filter": publication_filter, "rows": str(rows),
            "select": WORK_FIELDS,
        }
        if offset:
            params["offset"] = str(offset)
        message = self.get(CROSSREF, params)
        try:
            items, total = message["items"], message["total-results"]
            if not isinstance(items, list) or not isinstance(total, int):
                raise TypeError
        except (KeyError, TypeError):
            raise SourceError("Crossref の検索結果を読み取れませんでした。") from None
        return [work for item in items if (work := parse_work(item)) is not None], total

    def get(self, url: str, params: dict[str, str], *, allow_missing: bool = False) -> dict:
        if self.email:
            params["mailto"] = self.email
        for attempt in range(2):
            try:
                request_options = {}
                if self.budget:
                    self.last_request = self.budget.pace(self.last_request, self.interval)
                    request_options["timeout"] = self.budget.timeout(18)
                response = self.http.get(url, params=params, headers={"User-Agent": "patent-prior-art/Crossref client"}, **request_options)
            except httpx.RequestError:
                raise SourceError("Crossref に接続できませんでした。", stop=True) from None
            if (self.budget and attempt == 0 and response.status_code in (429, 503)
                    and self.budget.backoff(response.headers.get("retry-after", ""), default=4)):
                self.interval = min(6.0, self.interval * 1.5)
                continue
            break
        if response.status_code == 404 and allow_missing:
            return {}
        if response.status_code != 200:
            raise SourceError(f"Crossref HTTP {response.status_code}。", stop=response.status_code in (401, 403, 429, 503))
        try:
            message = response.json()["message"]
            if not isinstance(message, dict):
                raise TypeError
            return message
        except (KeyError, TypeError, ValueError):
            raise SourceError("Crossref の検索結果を読み取れませんでした。") from None

    def lookup(self, doi: str) -> tuple[Literature | None, list[str]]:
        if not DOI_PATTERN.fullmatch(doi):
            return None, []
        message = self.get(f"{CROSSREF}/{quote(doi, safe='/')}", {}, allow_missing=True)
        references = message.get("reference")
        cited = []
        if isinstance(references, list):
            for entry in references:
                number = entry.get("DOI") if isinstance(entry, dict) else None
                if isinstance(number, str) and DOI_PATTERN.fullmatch(number):
                    cited.append(number.lower())
        work = parse_work(message)
        if work and work.doi != doi.lower():
            return None, []
        return work, list(dict.fromkeys(cited))
