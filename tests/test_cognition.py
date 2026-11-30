from functools import partial

from nixgenie.cognition.graph import build_graph
from nixgenie.runtime.persistence import checkpoints
from nixgenie.system.observations import collect


def test_persistent_route_and_fresh_observations(tmp_path):
    root = tmp_path / "host"
    (root / "run").mkdir(parents=True)
    link = root / "run/current-system"
    link.symlink_to("/nix/store/synthetic-generation-a")
    calls = []

    def planner(question):
        calls.append(question)
        return ["active_system", "unsupported"]

    config = {"configurable": {"thread_id": "synthetic"}}
    db = tmp_path / "state/checkpoints.sqlite3"
    with checkpoints(db) as saver:
        graph = build_graph(partial(collect, root=root), planner, saver)
        first = graph.invoke({"question": "Active system?"}, config)
        assert not first["reused"]
        assert first["route"] == ["active_system"]
        assert "generation-a" in first["response"]

    link.unlink()
    link.symlink_to("/nix/store/synthetic-generation-b")
    with checkpoints(db) as saver:
        graph = build_graph(partial(collect, root=root), planner, saver)
        second = graph.invoke({"question": "Active system?"}, config)
        assert second["reused"]
        assert "generation-b" in second["response"]
        assert first["observations"] != second["observations"]
    assert len(calls) == 1


def test_candidate_not_provenance(tmp_path):
    root = tmp_path / "host"
    (root / "etc/nixos").mkdir(parents=True)
    (root / "etc/nixos/flake.nix").touch()
    with checkpoints(tmp_path / "state.sqlite3") as saver:
        graph = build_graph(
            partial(collect, root=root), lambda _: ["default_config"], saver
        )
        result = graph.invoke(
            {"question": "Configuration?"}, {"configurable": {"thread_id": "test"}}
        )
        assert "ownership is unverified" in result["response"]
        assert result["knowledge"]["observations"]["default_config"]["status"] == "ok"


def test_empty_route(tmp_path):
    with checkpoints(tmp_path / "state.sqlite3") as saver:
        graph = build_graph(partial(collect, root=tmp_path), lambda _: [], saver)
        result = graph.invoke(
            {"question": "Unknown"}, {"configurable": {"thread_id": "test"}}
        )
        assert "Further investigation required" in result["response"]
        assert not result["knowledge"]["routes"]
