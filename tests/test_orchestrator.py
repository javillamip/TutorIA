import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agents.orchestrator import Orchestrator, StudentEvaluation
from src.database import db


@pytest.fixture
def orchestrator():
    # Cleanup DB
    db.init_db()
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = 'test_session_orch'")
    conn.commit()
    conn.close()

    return Orchestrator(tau_id="05-027", student_id="test_student", session_id="test_session_orch")


def test_process_student_message_eval_correct_and_cost(orchestrator):
    """
    Test that the orchestrator properly returns 'eval_correct' and calculates
    the fallback cost when the callback returns 0.0 total_cost but has token usage.
    """
    node_keys = list(orchestrator.graph.nodes.keys())
    node_id = node_keys[0]
    node_assignments = orchestrator.graph.nodes[node_id].get("assignments", [])

    # Mock LLMs
    mock_eval = StudentEvaluation(
        status="Neutral_Clarification",
        reasoning="Question asked",
        fulfilled_assignment_ids=[a.get("id") for a in node_assignments],
        misconception_severity="None",
        requires_direct_intervention=False,
    )
    orchestrator.evaluator_llm = MagicMock()
    orchestrator.evaluator_llm.invoke.return_value = mock_eval

    # Mock Planner
    from src.agents.orchestrator import GeneratorOutput, PedagogicalPlan

    mock_plan = PedagogicalPlan(
        analisis_estudiante="Mock analysis",
        tactica_pedagogica="Mock tactic",
        verdad_historica="Mock ground truth",
    )
    orchestrator.planner_llm = MagicMock()
    orchestrator.planner_llm.invoke.return_value = mock_plan

    # Mock Generator Output
    mock_generator_output = GeneratorOutput(
        razonamiento_interno="Mock reasoning",
        explicacion_publica="Tutor answer",
        pregunta_cierre="Mock question",
    )

    # Mock the callback manager context to force total_cost=0.0 but >0 tokens
    class MockCallback:
        def __init__(self):
            self.total_cost = 0.0
            self.total_tokens = 1000
            self.prompt_tokens = 500
            self.completion_tokens = 500

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    # Patch ChatOpenAI to intercept the generator creation
    with patch("src.agents.orchestrator.ChatOpenAI") as MockChatOpenAI:
        mock_gen_llm = MagicMock()
        mock_gen_llm.with_structured_output.return_value = mock_gen_llm
        mock_gen_llm.invoke.return_value = mock_generator_output
        MockChatOpenAI.return_value = mock_gen_llm

        with patch.object(orchestrator, "_save_chat") as mock_save_chat:
            mock_save_chat.return_value = 2
            with patch.object(orchestrator, "_get_chat_count", return_value=2):
                with patch("src.agents.orchestrator.get_openai_callback", return_value=MockCallback()):
                    res = orchestrator.process_student_message("Mock message")  # noqa: F841

                tutor_save_call = mock_save_chat.call_args_list[-1]

        assert tutor_save_call.kwargs["cost"] > 0.0


def test_process_student_message_end_condition(orchestrator):
    """
    Test that when all DAG nodes are mastered, the orchestrator returns the END action
    and the correct eval_correct key.
    """
    # Force all nodes to be mastered
    for node_id in orchestrator.graph.nodes:
        orchestrator.bkt.mastery_states[node_id] = 1.0

    with patch.object(orchestrator, "_get_chat_count", return_value=5):
        with patch.object(orchestrator.graph, "hydrate"):
            # Mock it so that every node appears to have all assignments fulfilled via graph state
            for node_id in orchestrator.graph.nodes:
                orchestrator.graph.state[node_id] = {"is_mastered": 1}

            res = orchestrator.process_student_message("I am done")

    assert res["mdp_action"] == "END"
    assert res["mastery_prob"] == 1.0
    assert "eval_correct" in res
    assert res["eval_correct"] == "Neutral"


# test_get_fulfilled_assignment_ids removed because the method was deleted.


def test_active_node_bkt_mastered_but_assignments_pending(orchestrator):
    """
    Surgically tests the edge case where a node's BKT probability is >= 0.85,
    but it still has unfulfilled assignments. It should NOT be skipped.
    """

    # Ensure there is at least one assignment
    node_keys = list(orchestrator.graph.nodes.keys())
    node_id = node_keys[0]
    orchestrator.graph.nodes[node_id]["assignments"] = [
        {"id": "ASSG_1", "text": "assignment_1"},
        {"id": "ASSG_2", "text": "assignment_2"},
    ]

    # Force BKT to be mastered
    orchestrator.bkt.mastery_states[node_id] = 0.90

    # Mock no fulfilled assignments in the database
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = 'test_session_orch'")
    conn.commit()
    conn.close()

    active_node = orchestrator._get_active_node()

    # The active node should STILL be the first node, because assignments are not done!
    assert active_node is not None
    assert active_node["id"] == node_id

    # Now, let's fulfill the assignments
    conn = db.get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT OR REPLACE INTO session_node_states (session_id, node_id, bkt_prob, consecutive_failures, fulfilled_assignment_ids, is_mastered) 
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        (
            "test_session_orch",
            node_id,
            0.90,
            0,
            '[{"id": "ASSG_1", "text": "assignment_1"}, {"id": "ASSG_2", "text": "assignment_2"}]',
            1,
        ),
    )
    conn.commit()
    conn.close()

    orchestrator.graph.hydrate("test_session_orch")

    # Now it should skip to the next node (or return None if there's only 1 node)
    active_node_after = orchestrator._get_active_node()
    if active_node_after is not None:
        assert active_node_after["id"] != node_id


# test_active_node_does_not_regress_past_progress_pointer removed because progress_pointer was completely deleted


def test_review_mode_overrides_evaluator_context(orchestrator):
    """
    REGRESSION TEST for Bug 2: When the dialogue_stack is non-empty (review mode),
    process_student_message() must build local_context from the REVIEWED concept's
    DAG entry, NOT from the current active node.

    Before the fix: The evaluator always used local_context from _get_active_node(),
    so during a popup review of 'Origen_Concepto_Burguesia', the student's answer
    was evaluated against 'Jerarquias_Sectores_Burguesia' — producing nonsense scores.

    After the fix: The context is overridden to the concept being reviewed, so the
    evaluator receives the correct knowledge domain.

    We verify this by capturing the initial_state passed to self.app.invoke() and
    asserting that local_context references the reviewed node, not the active node.
    """
    assert len(orchestrator.graph.nodes) >= 2, "Need at least 2 DAG nodes for this test"

    node_keys = list(orchestrator.graph.nodes.keys())
    review_node_id = node_keys[0]  # The concept being reviewed (decayed)
    active_node_id = node_keys[1]  # The node the student is currently on

    # Set up BKT: node_0 mastered (satisfies prereq for node_1), node_1 is in progress
    orchestrator.bkt.mastery_states[review_node_id] = 0.90  # mastered, but decayed from the stack
    orchestrator.bkt.mastery_states[active_node_id] = 0.60

    # Push the review concept onto the dialogue stack — simulating REVIEW_PAST_CONCEPT state
    orchestrator.dialogue_stack.append(review_node_id)

    # Set mastery so _get_active_node() returns node_1 (not node_0)
    with db.get_connection() as c:
        c.execute(
            "INSERT OR REPLACE INTO session_node_states (session_id, node_id, bkt_prob, consecutive_failures, fulfilled_assignment_ids, is_mastered) VALUES (?, ?, ?, ?, ?, ?)",
            ("test_session_orch", review_node_id, 0.90, 0, "[]", 1),
        )
    orchestrator.graph.hydrate("test_session_orch")

    # Capture the initial_state that gets passed to app.invoke()
    captured_state = {}

    def capture_invoke(state, **kwargs):
        captured_state.update(state)
        return {
            "tutor_message": "Mock popup response",
            "mdp_action": "REVIEW_PAST_CONCEPT",
            "node_id": active_node_id,
            "evaluation": None,
            "consecutive_failures": {},
            "telemetry": {},
            "total_cost": 0.0,
        }

    orchestrator.app.invoke = capture_invoke

    with patch.object(orchestrator, "_save_chat"):
        with patch.object(orchestrator, "_update_last_student_metadata"):
            # Patch _get_chat_count to return > 1 so is_onboarding=False.
            # Without this, the empty test DB triggers onboarding mode which
            # skips the review context override entirely.
            with patch.object(orchestrator, "_get_chat_count", return_value=5):
                orchestrator.process_student_message("La burguesía surgió en las ciudades medievales")

    # CRITICAL ASSERTION: local_context must reference the REVIEWED node, not the active node
    local_ctx = captured_state.get("local_context", "")
    assert review_node_id in local_ctx, (
        f"local_context did not reference the reviewed node '{review_node_id}'. Got: '{local_ctx[:100]}...'"
    )
    assert active_node_id not in local_ctx, (
        f"local_context references the active node '{active_node_id}' instead of "
        f"the reviewed node '{review_node_id}' — evaluator will judge wrong concept!"
    )


def test_tutor_question_extraction_metadata(orchestrator):
    import json

    from src.database import db

    # Insert a fake tutor message into chat_history with generator_output in metadata
    meta = {"generator_output": {"pregunta_cierre": "¿Este es el cierre correcto?"}}

    with db.get_connection() as conn:
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, metadata, timestamp)
            VALUES (?, 'test_student', 'test_tau', 'tutor', 'Esta explicacion es enorme y aburrida', ?, '2023-01-01')
        """,
            ("test_session_orch", json.dumps(meta)),
        )
        conn.commit()

    node_keys = list(orchestrator.graph.nodes.keys())
    node_id = node_keys[0]

    # Create a mock AgentState
    state = {
        "is_onboarding": False,
        "node_id": node_id,
        "student_message": "Sí, es correcto",
        "local_context": "Context",
        "pending_assignments": [],
        "total_cost": 0.0,
        "bkt_states": {node_id: 0.3},
        "chat_history": [],
    }

    # Intercept evaluator_llm.invoke to see the prompt passed
    captured_prompt = ""

    def mock_invoke(messages):
        nonlocal captured_prompt
        captured_prompt = messages[1].content
        from src.agents.orchestrator import StudentEvaluation

        return StudentEvaluation(
            status="Correct",
            reasoning="",
            fulfilled_assignment_ids=[],
            misconception_severity="None",
            requires_direct_intervention=False,
        )

    orchestrator.evaluator_llm = MagicMock()
    orchestrator.evaluator_llm.invoke.side_effect = mock_invoke
    orchestrator.graph.commit_node_update = MagicMock()

    orchestrator._node_evaluator(state)

    # Assert the question is cleanly extracted from the metadata, NOT the content
    assert "¿Este es el cierre correcto?" in captured_prompt
    assert "Esta explicacion es enorme y aburrida" not in captured_prompt
