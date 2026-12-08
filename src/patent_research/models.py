import re
import unicodedata
from datetime import date
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=320)]
Classification = Annotated[str, StringConstraints(pattern=r"^[A-HY]\d{2}[A-Z](?:\d{1,4}/\d{2,6})?$")]
EnglishTerm = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=2, max_length=48, pattern=r"^[A-Za-z0-9][A-Za-z0-9 -]*$",
)]


class ResearchError(Exception):
    pass


class ModelResponseError(ResearchError):
    """A model could not process this input, but can still process other documents."""


class SearchQuery(BaseModel):
    terms: list[EnglishTerm] = Field(min_length=1, max_length=4)
    japanese: list[Text] = Field(min_length=1, max_length=5)
    purpose: Text
    cpc: Classification | None = None
    mode: Literal["all", "any", "classification"] = "all"
    targets: list[Annotated[int, Field(ge=1, le=12)]] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def validate_mode(self):
        if self.mode == "classification" and not self.cpc:
            raise ValueError("分類検索には CPC が必要です。")
        return self

    def key(self) -> tuple[str, tuple[str, ...], str | None]:
        terms = tuple(sorted(set(term.casefold() for term in self.terms)))
        return self.mode, terms if self.mode != "classification" else (), self.cpc


class ResearchPlan(BaseModel):
    elements: list[Text] = Field(min_length=1, max_length=12)
    queries: list[SearchQuery] = Field(min_length=1, max_length=5)


class FollowupQueries(BaseModel):
    queries: list[SearchQuery] = Field(max_length=3)


def normalize_publication(value: str) -> str:
    normalized = re.sub(r"[\s.\-/]", "", unicodedata.normalize("NFKC", value).upper())
    if ep := re.fullmatch(r"EP(\d{1,7})([AB]\d)", normalized):
        return f"EP{ep[1].zfill(7)}{ep[2]}"
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{4,22}", normalized) or not any(c.isdigit() for c in normalized):
        raise ValueError("JP2020123456A のような国コード付き公報番号を指定してください。")
    return normalized


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    location: Annotated[str, Field(min_length=1, max_length=100)]
    text: Annotated[str, Field(min_length=1, max_length=16000)]
    source: str = Field(default="", exclude=True)


class Patent(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    publication_number: str
    title: str = Field(min_length=1, max_length=600)
    publication_date: date | None = None
    priority_date: date | None = None
    applicant: str = Field(default="", max_length=500)
    family_id: str = Field(default="", max_length=100)
    classifications: list[str] = Field(default_factory=list, max_length=60)
    url: str | None = None
    passages: list[Passage] = Field(default_factory=list, max_length=500)
    cited_publications: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("publication_number")
    @classmethod
    def validate_number(cls, value: str) -> str:
        return normalize_publication(value)

    @field_validator("cited_publications")
    @classmethod
    def validate_citations(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(normalize_publication(value) for value in values))

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        url = urlsplit(value)
        if not url.hostname or url.scheme != "https" or url.username or url.password or re.search(r"[\s<>()]", value):
            raise ValueError("原文 URL には有効な HTTPS URL を指定してください。")
        return value

    @property
    def source_url(self) -> str:
        return self.url or f"https://worldwide.espacenet.com/patent/search?q=pn%3D{self.publication_number}"


class Finding(BaseModel):
    element: int = Field(ge=1, le=12)
    status: Literal["match", "partial", "unconfirmed"]
    passage: int | None = Field(default=None, ge=1)
    quote: str = Field(default="", max_length=480)
    note: str = Field(default="", max_length=320)


class ModelComparison(BaseModel):
    findings: list[Finding] = Field(max_length=12)


class SourcePoint(BaseModel):
    kind: Literal["problem", "mechanism", "effect", "limitation"]
    statement: Text
    passage: int = Field(ge=1)
    quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=200)]


class DocumentAssessment(ModelComparison):
    points: list[SourcePoint] = Field(default_factory=list, max_length=8)
    distinction: str = Field(default="", max_length=900)


class VerifiedPoint(BaseModel):
    kind: Literal["problem", "mechanism", "effect", "limitation"]
    statement: str
    location: str
    source: str
    quote: str


class DocumentSummary(BaseModel):
    points: list[VerifiedPoint]
    distinction: str
    sections: list[str]
    excerpts: int
    characters: int


class VerifiedFinding(BaseModel):
    element: int
    status: Literal["match", "partial", "unconfirmed"]
    location: str = ""
    source: str = ""
    quote: str = ""
    note: str = ""


def publication_timing(patent: Patent, reference_date: date) -> str:
    published = patent.publication_date
    if published is None:
        return "公開日不明"
    if published == reference_date:
        return "基準日当日"
    return "基準日前" if published < reference_date else "基準日後"
