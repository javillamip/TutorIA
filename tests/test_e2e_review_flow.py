import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agents.orchestrator import GeneratorOutput, Orchestrator, PedagogicalPlan, StudentEvaluation
from src.database import db


def test_e2e_review_flow_integration():
    print("\n" + "=" * 80)
    print("STARTING E2E INTEGRATION TEST TRACE")
    print("=" * 80)

    # 1. Initialize and clean up database
    print("\n--- STEP 1: Database Cleanup & Initialization ---")
    db.init_db()
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = 'test_session_e2e'")
    c.execute("DELETE FROM session_node_states WHERE session_id = 'test_session_e2e'")
    # Insert two dummy messages to bypass onboarding
    print("Inserting dummy chat history to bypass onboarding check (chat count < 2)...")
    c.execute(
        """
        INSERT INTO chat_history (session_id, student_id, tau_id, role, content, metadata)
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        ("test_session_e2e", "test_student", "05-027", "student", "Initial hi", "{}"),
    )
    c.execute(
        """
        INSERT INTO chat_history (session_id, student_id, tau_id, role, content, metadata)
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        ("test_session_e2e", "test_student", "05-027", "tutor", "Welcome response", "{}"),
    )

    conn.commit()
    conn.close()

    # 2. Initialize Orchestrator
    print("\n--- STEP 2: Orchestrator Instantiation & Setup ---")
    orch = Orchestrator(tau_id="05-027", student_id="test_student", session_id="test_session_e2e")

    # Set up node mastery in database to simulate progress
    past_node_id = list(orch.graph.nodes.keys())[0]  # "Origen_Concepto_Burguesia"
    active_node_id = list(orch.graph.nodes.keys())[1]  # "Jerarquias_Sectores_Burguesia"

    print(f"Setting {past_node_id} as mastered to advance topological pointer...")
    conn = db.get_connection()
    c = conn.cursor()
    c.execute(
        "INSERT OR REPLACE INTO session_node_states (session_id, node_id, bkt_prob, consecutive_failures, fulfilled_assignment_ids, is_mastered) VALUES (?, ?, ?, ?, ?, ?)",
        ("test_session_e2e", past_node_id, 0.85, 0, "[]", 1),
    )
    c.execute(
        "INSERT OR REPLACE INTO session_node_states (session_id, node_id, bkt_prob, consecutive_failures, fulfilled_assignment_ids, is_mastered) VALUES (?, ?, ?, ?, ?, ?)",
        ("test_session_e2e", active_node_id, 0.30, 1, "[]", 0),
    )
    conn.commit()
    conn.close()

    # Reload orchestrator graph to read new state
    orch.graph.hydrate("test_session_e2e")

    # Force states
    orch.bkt.mastery_states[past_node_id] = 0.49
    orch.bkt.last_interacted_timestamp[past_node_id] = 1  # Must be > 0 to qualify for review
    orch.bkt.mastery_states[active_node_id] = 0.30
    orch.graph.state[past_node_id] = {"is_mastered": 1, "last_interacted_timestamp": 1}
    orch.graph.state[active_node_id] = {
        "is_mastered": 0,
        "consecutive_failures": 1,
        "fulfilled_assignment_ids": [],
    }

    print(f"Forced BKT Mastery States: {orch.bkt.mastery_states}")
    print(f"Forced Turn Trackers: {orch.bkt.last_interacted_timestamp}")

    # --- MONKEY PATCHES FOR DETAILED LOGGING ---
    print("\n--- Injecting Logging Wrappers (Monkey Patches) ---")

    # Wrap BKT get_mastery_prob
    orig_get_mastery_prob = orch.bkt.get_mastery_prob

    def logged_get_mastery_prob(node_id):
        prob = orig_get_mastery_prob(node_id)
        print(f"  [CALL] MultiSkillBKT.get_mastery_prob(node_id='{node_id}') -> {prob:.4f}")
        return prob

    orch.bkt.get_mastery_prob = logged_get_mastery_prob

    # Wrap BKT update
    orig_update = orch.bkt.update

    def logged_update(node_id, obs_val, misconception_severity="Low", *args, **kwargs):
        print(
            f"  [CALL] MultiSkillBKT.update(node_id='{node_id}', obs_val={obs_val}, severity='{misconception_severity}')"
        )
        prob = orig_update(node_id, obs_val, misconception_severity=misconception_severity, *args, **kwargs)
        print(f"         -> Updated P(L): {prob:.4f}")
        return prob

    orch.bkt.update = logged_update

    # Wrap BKT apply_forgetting
    orig_apply_forgetting = orch.bkt.apply_forgetting

    def logged_apply_forgetting(active_node_id, current_timestamp=0.0):
        print(f"  [CALL] MultiSkillBKT.apply_forgetting(active_node_id='{active_node_id}')")
        print(f"         Before: {orch.bkt.mastery_states}")
        orig_apply_forgetting(active_node_id, current_timestamp)
        print(f"         After:  {orch.bkt.mastery_states}")

    orch.bkt.apply_forgetting = logged_apply_forgetting

    # Wrap MDP get_action
    orig_get_action = orch.mdp.get_action

    def logged_get_action(
        current_p_l, are_prereqs_mastered, consecutive_failures=0, bkt=None, active_node_id=None
    ):
        print("  [CALL] DAGMasteryMDPPolicy.get_action(")
        print(f"           current_p_l={current_p_l:.4f},")
        print(f"           are_prereqs_mastered={are_prereqs_mastered},")
        print(f"           consecutive_failures={consecutive_failures},")
        print(f"           active_node_id='{active_node_id}'")
        print("         )")
        res = orig_get_action(current_p_l, are_prereqs_mastered, consecutive_failures, bkt, active_node_id)
        print(f"         -> Returned Action: {res}")
        return res

    orch.mdp.get_action = logged_get_action

    orch.graph.hydrate = MagicMock()
    # Wrap Orchestrator _get_active_node
    orig_get_active_node = orch._get_active_node

    def logged_get_active_node():
        print("  [CALL] Orchestrator._get_active_node()")
        node = orig_get_active_node()
        print(f"         -> Returned Active Node: {node['id'] if node else None}")
        return node

    orch._get_active_node = logged_get_active_node

    # Wrap Orchestrator _node_evaluator
    orig_node_evaluator = orch._node_evaluator

    def logged_node_evaluator(state):
        print("\n  >>> [NODE START] _node_evaluator")
        print(f"      Input state node_id: {state.get('node_id')}")
        print(f"      dialogue_stack: {state.get('dialogue_stack')}")
        res = orig_node_evaluator(state)
        print("  <<< [NODE END] _node_evaluator")
        return res

    orch._node_evaluator = logged_node_evaluator

    # Wrap Orchestrator _node_mdp_router
    orig_node_mdp_router = orch._node_mdp_router

    def logged_node_mdp_router(state):
        print("\n  >>> [NODE START] _node_mdp_router")
        print(f"      Input state node_id: {state.get('node_id')}")
        print(f"      dialogue_stack: {state.get('dialogue_stack')}")
        res = orig_node_mdp_router(state)
        print("  <<< [NODE END] _node_mdp_router")
        return res

    orch._node_mdp_router = logged_node_mdp_router

    # 3. Setup mock LLM outputs for the first turn (student starts turn; evaluator says Neutral)
    print("\n--- STEP 3: Simulating Turn 1 (Review Trigger) ---")
    mock_eval_1 = StudentEvaluation(
        status="Neutral_Acknowledgment",
        reasoning="Neutral response",
        fulfilled_assignment_ids=[],
        misconception_severity="None",
        requires_direct_intervention=False,
    )
    orch.evaluator_llm = MagicMock()
    orch.evaluator_llm.invoke.return_value = mock_eval_1

    mock_plan = PedagogicalPlan(
        analisis_estudiante="Student has decayed concept; need review",
        tactica_pedagogica="Introduce review popup",
        verdad_historica="Mock ground truth",
    )
    orch.planner_llm = MagicMock()
    orch.planner_llm.invoke.return_value = mock_plan

    mock_generator_output = GeneratorOutput(
        razonamiento_interno="Trigger review popup",
        explicacion_publica="Let's do a quick review of the concept of Bourgeoisie.",
        pregunta_cierre="What was the primary role of the early Bourgeoisie?",
    )

    with patch("src.agents.orchestrator.ChatOpenAI") as MockChatOpenAI:
        mock_gen_llm = MagicMock()
        mock_gen_llm.with_structured_output.return_value = mock_gen_llm
        mock_gen_llm.invoke.return_value = mock_generator_output
        MockChatOpenAI.return_value = mock_gen_llm

        print("Trackers BEFORE:", orch.bkt.last_interacted_timestamp)
        print("Processing student message: 'Hola tutor.'")
        res1 = orch.process_student_message("Hola tutor.")

    # 4. Assertions for Turn 1
    print("\n--- Asserting Turn 1 Results ---")
    print(f"Returned mdp_action: {res1['mdp_action']}")
    print(f"Orchestrator dialogue_stack: {orch.dialogue_stack}")
    assert res1["mdp_action"] == "REVIEW_PAST_CONCEPT"
    assert past_node_id in orch.dialogue_stack
    assert orch.dialogue_stack[-1] == past_node_id

    # 5. Setup mock LLM outputs for the second turn (student answers review correctly)
    print("\n--- STEP 5: Simulating Turn 2 (Answering Review) ---")
    mock_eval_2 = StudentEvaluation(
        status="Correct",
        reasoning="Correctly answered the review question",
        fulfilled_assignment_ids=[],
        misconception_severity="None",
        requires_direct_intervention=False,
    )
    orch.evaluator_llm.invoke.return_value = mock_eval_2

    # Act: Send a simulated correct student answer to the review
    with patch("src.agents.orchestrator.ChatOpenAI") as MockChatOpenAI:
        mock_gen_llm = MagicMock()
        mock_gen_llm.with_structured_output.return_value = mock_gen_llm
        mock_gen_llm.invoke.return_value = mock_generator_output
        MockChatOpenAI.return_value = mock_gen_llm

        print("Processing student message: 'They lived in the towns (burgos) and engaged in trade.'")
        res2 = orch.process_student_message("They lived in the towns (burgos) and engaged in trade.")

    # 6. Assertions for Turn 2
    print("\n--- Asserting Turn 2 Results ---")
    print(f"Orchestrator dialogue_stack: {orch.dialogue_stack}")
    print(f"Past Concept BKT: {orch.bkt.mastery_states[past_node_id]:.4f}")
    print(f"Active Concept BKT: {orch.bkt.mastery_states[active_node_id]:.4f}")
    print(f"Returned mdp_action: {res2['mdp_action']}")

    assert past_node_id not in orch.dialogue_stack
    assert len(orch.dialogue_stack) == 0

    assert orch.bkt.mastery_states[past_node_id] > 0.50

    assert orch.bkt.mastery_states[active_node_id] == pytest.approx(0.3)

    assert res2["mdp_action"] != "REVIEW_PAST_CONCEPT"

    current_active_node = orch._get_active_node()
    print(f"Final Active Node: {current_active_node['id'] if current_active_node else None}")
    assert current_active_node is not None
    assert current_active_node["id"] == active_node_id
