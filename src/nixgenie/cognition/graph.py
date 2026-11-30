import hashlib
from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from nixgenie.cognition.state import GenieState
from nixgenie.knowledge.state import empty_knowledge
from nixgenie.system.observations import CATALOG, Collector

Planner = Callable[[str], list[str]]


def question_key(question: str) -> str:
    return hashlib.sha256(question.strip().casefold().encode()).hexdigest()


def build_graph(collector: Collector, planner: Planner, checkpointer):
    def select(state: GenieState):
        knowledge = state.get("knowledge") or empty_knowledge()
        key = question_key(state["question"])
        cached = knowledge["routes"].get(key)
        proposed = cached if cached is not None else planner(state["question"])
        route = list(dict.fromkeys(item for item in proposed if item in CATALOG))
        return {
            "knowledge": knowledge,
            "route": route,
            "observations": {},
            "reused": cached is not None,
        }

    def observe(state: GenieState):
        # Compile a bounded learned topology from admitted observation IDs.
        # No model-generated Python or unrestricted execution is permitted.
        builder = StateGraph(GenieState)
        previous = START
        for subject in state["route"]:
            def node(current: GenieState, subject=subject):
                evidence = collector(subject)
                return {"observations": {**current["observations"], subject: evidence}}

            builder.add_node(subject, node)
            builder.add_edge(previous, subject)
            previous = subject
        if previous == START:
            return {}
        builder.add_edge(previous, END)
        result = builder.compile().invoke(state)
        return {"observations": result["observations"]}

    def consolidate(state: GenieState):
        old = state["knowledge"]
        routes = dict(old["routes"])
        if state["route"] and all(
            item["status"] == "ok" for item in state["observations"].values()
        ):
            routes[question_key(state["question"])] = state["route"]
        else:
            routes.pop(question_key(state["question"]), None)
        # Bound route memory; observations are latest-value snapshots.
        while len(routes) > 128:
            del routes[next(iter(routes))]
        return {"knowledge": {
            "observations": {**old["observations"], **state["observations"]},
            "routes": routes,
        }}

    def respond(state: GenieState):
        lines = []
        for item in state["observations"].values():
            value = item["value"] if item["status"] == "ok" else item["status"]
            lines.append(f'{item["subject"]}: {value} (source: {item["source"]})')
        if not lines:
            lines.append("No relevant verified observations. Further investigation required.")
        if "default_config" in state["observations"]:
            lines.append(
                "Conventional files are candidates only; active source ownership is unverified."
            )
        return {"response": "\n".join(lines)}

    graph = StateGraph(GenieState)
    graph.add_node("select", select)
    graph.add_node("observe", observe)
    graph.add_node("consolidate", consolidate)
    graph.add_node("respond", respond)
    graph.add_edge(START, "select")
    graph.add_edge("select", "observe")
    graph.add_edge("observe", "consolidate")
    graph.add_edge("consolidate", "respond")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
