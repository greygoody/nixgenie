from typing import TypedDict

from nixgenie.knowledge.state import KnowledgeState, Observation


class GenieState(TypedDict, total=False):
    knowledge: KnowledgeState
    question: str
    route: list[str]
    observations: dict[str, Observation]
    response: str
    reused: bool
