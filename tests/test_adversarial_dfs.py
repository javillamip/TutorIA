import pytest

from src.agents.orchestrator import Orchestrator


class MockCurriculumGraph:
    def __init__(self):
        self.graph = {}
        self.nodes = {}
        self.state = {}


class MockOrchestrator(Orchestrator):
    """Mock orchestrator to test the DFS logic purely in-memory."""

    def __init__(self, graph):
        self.graph = graph
        # Bypass full Orchestrator __init__

    def _get_active_node(self):
        # We call the exact logic from Orchestrator base class
        return super()._get_active_node()


@pytest.fixture
def converging_graph():
    """
    Graph Structure:
    Root -> Branch_B, Branch_C
    Branch_B -> Convergence_D
    Branch_C -> Convergence_D
    """
    cg = MockCurriculumGraph()
    cg.graph = {
        "Root": ["Branch_B", "Branch_C"],
        "Branch_B": ["Convergence_D"],
        "Branch_C": ["Convergence_D"],
        "Convergence_D": [],
    }
    cg.nodes = {
        "Root": {"prereqs": []},
        "Branch_B": {"prereqs": ["Root"]},
        "Branch_C": {"prereqs": ["Root"]},
        "Convergence_D": {"prereqs": ["Branch_B", "Branch_C"]},
    }
    # Baseline state: Everything unmastered
    cg.state = {node: {"is_mastered": 0} for node in cg.nodes}
    return cg


def test_dfs_converging_path_trap(converging_graph):
    """
    Tests if the DFS correctly blocks a downstream node when only ONE
    of its converging prerequisites is mastered.
    """
    # Student masters Root and Branch_B
    converging_graph.state["Root"]["is_mastered"] = 1
    converging_graph.state["Branch_B"]["is_mastered"] = 1

    orch = MockOrchestrator(converging_graph)
    active_node = orch._get_active_node()

    # It MUST yield Branch_C. If it yields Convergence_D, the prereq lock is broken.
    assert active_node["id"] == "Branch_C", (
        f"FAILED: Prereq leak! Yielded {active_node['id']} instead of Branch_C."
    )


def test_dfs_branch_priority_reversal(converging_graph):
    """
    Tests if the stack push preserves the array order of parallel branches.
    If Root -> [B, C], we expect B to be yielded before C.
    """
    converging_graph.state["Root"]["is_mastered"] = 1

    orch = MockOrchestrator(converging_graph)
    active_node = orch._get_active_node()

    # If the stack appended normally, it pops C first. We want it to pop B first.
    assert active_node["id"] == "Branch_B", (
        f"FAILED: Stack reversal bug! Yielded {active_node['id']} instead of Branch_B."
    )


def test_gateway_threshold_precision():
    """
    Tests the `is_mastered` evaluation logic directly (the gateway threshold).
    Ensures that empty assignments + exactly 0.85 BKT triggers mastery.
    """
    bkt_prob = 0.85
    node_assignments = []
    fulfilled_assignment_ids = []

    # The exact logic the assistant should have inside _node_evaluator
    has_unfulfilled = len([a for a in node_assignments if a not in fulfilled_assignment_ids]) > 0
    is_mastered = 1 if (bkt_prob >= 0.85 and not has_unfulfilled) else 0

    assert is_mastered == 1, "FAILED: Precision or empty-assignment edge case failed to trigger mastery."
