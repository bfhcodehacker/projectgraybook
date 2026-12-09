from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
EntryType = Literal["situation_summary", "dispatch"]


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    volume: int | None = Field(default=None, ge=1, le=8)
    year: int | None = Field(default=None, ge=1941, le=1945)
    date_from: date | None = None
    date_to: date | None = None
    theater: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$", max_length=60)
    entry_type: EntryType | None = None

    @model_validator(mode="after")
    def check_date_order(self) -> "Filters":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("The start date must be on or before the end date.")
        return self


class Turn(BaseModel):
    question: Question
    answer: str = Field(min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    question: Question
    history: list[Turn] = Field(default_factory=list, max_length=2)
    filters: Filters = Field(default_factory=Filters)


class Source(BaseModel):
    id: str
    citation: str
    volume: int
    page_number: int
    oahu_date: str
    entry_type: str
    originator: str | None = None
    dtg: str | None = None
    excerpt: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source] = Field(default_factory=list)

