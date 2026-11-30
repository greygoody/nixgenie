import argparse
import os
from pathlib import Path

from nixgenie.cognition.graph import build_graph
from nixgenie.runtime.persistence import checkpoints
from nixgenie.system.observations import CATALOG, collect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--model", help="Opt in to sending your question to OpenAI")
    args = parser.parse_args()
    state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    if args.model:
        from nixgenie.integrations.openai import OpenAIPlanner

        planner = OpenAIPlanner(args.model)
    else:
        # Offline inspection mode exposes observations, not inferred answers.
        def planner(_question):
            return list(CATALOG)

    with checkpoints(state_home / "nixgenie/checkpoints.sqlite3") as saver:
        graph = build_graph(collect, planner, saver)
        result = graph.invoke(
            {"question": args.question},
            {"configurable": {"thread_id": "local-system-v1"}, "recursion_limit": 12},
        )
        print(result["response"])
