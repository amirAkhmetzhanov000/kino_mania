from typing import Any, Literal

from pydantic import BaseModel


class Filters(BaseModel):
    max_minutes: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    languages: list[str] | None = None
    exclude_genres: list[str] | None = None
    must_genres: list[str] | None = None


class FilmPick(BaseModel):
    film_id: str
    why: str


class Recommendation(BaseModel):
    status: Literal["ok", "no_match", "clarify"]
    reason: str
    picks: list[FilmPick]
    question: str | None = None


class LogMessage(BaseModel):
    model: str
    request: dict[str, Any]
    outcome: str
    step: Literal["filters", "choice"] | None = None
    usage: dict[str, int] | None = None
    rejected: list[str | int] | None = None
    filter_violations: list[str | int] | None = None
    latency_sec: float | None = None
    filters: dict[str, Any] | None = None
