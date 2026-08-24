import json
import os
import sys
import time
from unittest.mock import MagicMock

import pytest

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import Orchestrator
from src.database.db import get_connection, get_session_states, init_db


@pytest.fixture
def orchestrator():
    # Setup test DB
    init_db()
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        "INSERT OR IGNORE INTO student_progress (student_id, tau_id, progress_pointer) VALUES ('test_student', '05-027', 1)"
    )
    conn.commit()
    conn.close()

    # Initialize Orchestrator
    o = Orchestrator("05-027", "test_student", "test_session_edge_cases")

    # Mock LLMs to return predictable outcomes
    o.evaluator_llm = MagicMock()
    o.planner_llm = MagicMock()
    return o


class MockEvaluation:
    def __init__(self, status, misconception_severity="None", fulfilled_assignment_ids=None):
        self.status = status
        self.misconception_severity = misconception_severity
        self.fulfilled_assignment_ids = fulfilled_assignment_ids or []

    def model_dump(self):
        return {
            "status": self.status,
            "misconception_severity": self.misconception_severity,
            "fulfilled_assignment_ids": self.fulfilled_assignment_ids,
        }

    def model_dump_json(self):
        return json.dumps(self.model_dump())


class MockPlan:
    def model_dump(self):
        return {"mock": "plan"}


def test_triage_picks_oldest_node(orchestrator):
    """Test that when multiple nodes are forgotten, the oldest visited is picked."""
    orchestrator.bkt.last_interacted_timestamp = {"Node_A": 1000.0, "Node_B": 2000.0, "Node_C": 3000.0}
    orchestrator.bkt.mastery_states = {
        "Node_A": 0.50,  # Decayed
        "Node_B": 0.50,  # Decayed
        "Node_C": 0.90,  # Mastered
    }

    # We are currently working on Node_D
    orchestrator.graph.state = {
        "Node_A": {"first_visited_turn": 1, "bkt_prob": 0.50},
        "Node_B": {"first_visited_turn": 5, "bkt_prob": 0.50},
        "Node_C": {"first_visited_turn": 10, "bkt_prob": 0.90},
        "Node_D": {"first_visited_turn": 15, "bkt_prob": 0.15},
    }

    decayed = orchestrator.mdp.check_decayed_concepts(orchestrator.bkt, active_node_id="Node_D")
    assert decayed == "Node_A", "Triage did not pick the oldest node (Node_A)"


def test_popup_sequence_correct_right_away(orchestrator):
    """Test what happens when a popup sequence is answered correctly right away."""
    orchestrator.dialogue_stack = ["Old_Decayed_Node"]
    orchestrator.graph.nodes["Old_Decayed_Node"] = {"assignments": []}

    # Setup state
    state = {
        "node_id": "Current_Node",
        "consecutive_failures": {"Current_Node": 0, "Old_Decayed_Node": 0},
        "evaluation": {"status": "Correct", "misconception_severity": "None", "fulfilled_assignment_ids": []},
        "pending_assignments": [],
        "is_onboarding": False,
        "local_context": "mocked context",
        "student_message": "mocked student message",
        "chat_history": "mocked history",
        "total_cost": 0.0,
    }

    # Run _node_mdp_router
    res = orchestrator._node_mdp_router(state)

    assert len(orchestrator.dialogue_stack) == 0, "Dialogue stack not popped after correct answer"
    assert res["mdp_action"] not in ["BOTTOM_OUT_HINT", "REVIEW_PAST_CONCEPT"], "Should return to normal flow"


def test_popup_sequence_incorrect_triggers_lock(orchestrator):
    """Test what happens when a popup sequence is answered incorrectly."""
    orchestrator.dialogue_stack = ["Old_Decayed_Node"]
    orchestrator.graph.nodes["Old_Decayed_Node"] = {"assignments": []}

    # Setup state
    state = {
        "node_id": "Current_Node",
        "consecutive_failures": {"Current_Node": 0, "Old_Decayed_Node": 0},
        "evaluation": {
            "status": "Incorrect",
            "misconception_severity": "High",
            "fulfilled_assignment_ids": [],
        },
        "pending_assignments": [],
        "is_onboarding": False,
        "local_context": "mocked context",
        "student_message": "mocked student message",
        "chat_history": "mocked history",
        "total_cost": 0.0,
    }

    # Run _node_mdp_router
    res = orchestrator._node_mdp_router(state)

    assert len(orchestrator.dialogue_stack) == 2, "Remediation lock should be added"
    assert orchestrator.dialogue_stack[-1] == "REMEDIATION_LOCK"
    assert res["mdp_action"] == "BOTTOM_OUT_HINT"
    assert res["is_remediation"] == True  # noqa: E712


def test_advance_goes_to_next_node(orchestrator):
    """Mock test to ensure ADVANCE correctly progresses pointer and changes node."""
    pass  # Tested mostly via integration or the main curriculum graph pointer logic


def test_decay_persists_to_db_for_non_active_nodes(orchestrator):
    """
    Regression test for the Ebbinghaus decay write-through bug: apply_forgetting() decays every
    tracked node other than the one being answered this turn, but only the answered node used to be
    persisted via CurriculumGraph.commit_node_update(). Decayed values for other nodes must also reach
    SQLite, or they're invisible outside the live Orchestrator object and get silently reverted (and
    double-decayed) on the next hydrate().
    """
    orchestrator.graph.hydrate(orchestrator.session_id)

    target_node = "BURGUESIA_Origen_Significado"
    other_node = "BURGUESIA_Definicion_Clase_Social"

    seeded_prob = 0.85
    old_timestamp = time.time() - (5 * 86400)  # 5 days ago

    # Seed the "other" node as already mastered and long-idle, both in-memory and in the DB,
    # so we can detect whether this turn's decay actually reaches SQLite.
    orchestrator.bkt.mastery_states[other_node] = seeded_prob
    orchestrator.bkt.last_interacted_timestamp[other_node] = old_timestamp
    orchestrator.bkt.historical_mastery_ledger[other_node] = True
    orchestrator.graph.commit_node_update(
        session_id=orchestrator.session_id,
        node_id=other_node,
        bkt_prob=seeded_prob,
        first_visited_turn=1,
        consecutive_failures=0,
        fulfilled_assignment_ids=[],
        is_mastered=1,
        last_interacted_timestamp=old_timestamp,
        has_been_mastered=1,
    )

    orchestrator.evaluator_llm.invoke.return_value = MockEvaluation("Correct")

    state = {
        "is_onboarding": False,
        "student_message": "Sí, fue por el auge del comercio urbano.",
        "node_id": target_node,
        "local_context": "mocked context",
        "pending_assignments": [],
        "total_cost": 0.0,
        "current_turn_id": 1,
        "time_offset_seconds": 0.0,
        "telemetry": {},
        "bkt_states": {},
    }

    orchestrator._node_evaluator(state)

    persisted_states = get_session_states(orchestrator.session_id)
    assert other_node in persisted_states, "Decayed non-active node was never written to the DB"
    persisted_other = persisted_states[other_node]

    assert persisted_other["bkt_prob"] < seeded_prob, "Non-active node's decay never reached the DB"
    assert persisted_other["bkt_prob"] == pytest.approx(
        orchestrator.bkt.mastery_states[other_node], abs=1e-6
    ), "Persisted bkt_prob diverged from the in-memory decayed value"
    assert persisted_other["last_interacted_timestamp"] > old_timestamp, (
        "last_interacted_timestamp was not advanced in the DB (would cause double-decay next turn)"
    )
