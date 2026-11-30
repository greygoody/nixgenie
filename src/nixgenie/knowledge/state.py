from typing import TypedDict


class Observation(TypedDict):
    id: str
    subject: str
    source: str
    value: str | None
    status: str
    observed_at: str


class KnowledgeState(TypedDict):
    observations: dict[str, Observation]
    routes: dict[str, list[str]]


def empty_knowledge() -> KnowledgeState:
    return {"observations": {}, "routes": {}}
