from typing import Annotated, Literal

from pydantic import BaseModel, Field


class ChoiceQuestion(BaseModel):
    type: Literal["choice"]
    instructions: str
    criteria: dict[str, str]


class NoulCriteriaConfig(BaseModel):
    true: str
    false: str


class NoulQuestion(BaseModel):
    type: Literal["noul"]
    instructions: str
    criteria: NoulCriteriaConfig


class ScoreQuestion(BaseModel):
    type: Literal["score"]
    instructions: str
    criteria: list[str]


Question = Annotated[
    ChoiceQuestion | NoulQuestion | ScoreQuestion,
    Field(discriminator="type"),
]
