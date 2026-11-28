from typing import Literal

from pydantic import BaseModel


class FilmPick(BaseModel):
    film_id: str
    why: str

class Recommendation(BaseModel):
    status: Literal["ok", "no_match"]
    reason: str
    picks: list[FilmPick]


