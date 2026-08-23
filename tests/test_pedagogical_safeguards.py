import pytest
from unittest.mock import patch, MagicMock
from src.agents.orchestrator import Orchestrator
from langchain_core.messages import SystemMessage, HumanMessage
import json

def test_planner_bottom_out_directive():
    """
    Ensure that when the MDP determines BOTTOM_OUT_HINT (3+ consecutive failures), the
    planner prompt actually sent to the LLM instructs it to close the loop with a simple,
    closed question instead of an open one.

    The BOTTOM_OUT_HINT directive text is injected at runtime into the planner prompt via
    `action_directive` in Orchestrator._node_mdp_router (not present in the static template
    in src/prompts/registry.py), so this drives a real BOTTOM_OUT_HINT scenario through the
    orchestrator and inspects the formatted prompt handed to `planner_llm.invoke`.
    """
    from src.agents.orchestrator import Orchestrator, PedagogicalPlan
    from src.database import db

    db.init_db()
    orchestrator = Orchestrator(tau_id="05-027", student_id="test_student", session_id="test_session_bottom_out")
    node_id = list(orchestrator.graph.nodes.keys())[1]
    orchestrator.graph.hydrate(orchestrator.session_id)

    mock_plan = PedagogicalPlan(
        analisis_estudiante="Mock analysis",
        tactica_pedagogica="Mock tactic",
        verdad_historica="Mock ground truth"
    )
    orchestrator.planner_llm = MagicMock()
    orchestrator.planner_llm.invoke.return_value = mock_plan

    state = {
        "node_id": node_id,
        "is_onboarding": False,
        "evaluation": {"status": "Incorrect", "reasoning": ""},
        "consecutive_failures": {node_id: 2},  # +1 on this Incorrect turn => 3 => BOTTOM_OUT_HINT
        "pending_assignments": [],
        "local_context": "mocked context",
        "chat_history": "",
        "student_message": "No sé.",
        "total_cost": 0.0,
    }

    result = orchestrator._node_mdp_router(state)
    assert result["mdp_action"] == "BOTTOM_OUT_HINT"

    assert orchestrator.planner_llm.invoke.called
    sent_messages = orchestrator.planner_llm.invoke.call_args[0][0]
    sent_prompt = "\n".join(m.content for m in sent_messages).lower()

    assert "hacer una pregunta muy simple y cerrada" in sent_prompt
    assert "bottom_out_hint" in sent_prompt

def test_evaluator_strict_incorrect():
    """
    Ensure the evaluator prompt strictly instructs the LLM to classify wrong answers 
    as Incorrect instead of Neutral_Acknowledgment.
    """
    from src.prompts.registry import get_prompt
    eval_prompt = get_prompt("tutor_evaluator")
    
    human_msg = eval_prompt.human_message_template
    
    # Check for strict wording against Neutral_Acknowledgment
    assert "nunca uses" in human_msg.lower() or "neutral_acknowledgment para intentos fallidos" in human_msg.lower()

def test_evaluator_plagiarism_detection():
    """
    Verify the 90% plagiarism threshold is present in the evaluator prompt.
    """
    from src.prompts.registry import get_prompt
    eval_prompt = get_prompt("tutor_evaluator")
    
    human_msg = eval_prompt.human_message_template
    assert "90%" in human_msg

def test_orchestrator_advance_transition():
    """
    Test the `ADVANCE` state transition locally.
    When a student completes a node, the orchestrator should immediately setup the next node context.
    """
    import os
    from src.database.db import init_db
    init_db()
    orchestrator = Orchestrator("05-027", "student_test_1", "test_session_safeguards_unique")
    
    # This requires mocking the dialogue stack and the orchestrator next node pointer
    # We've already verified the local_context is built with previous_nodes_context and next_nodes_context in the codebase.
    
    node_keys = list(orchestrator.graph.nodes.keys())
    assert len(node_keys) >= 2
    first_node = node_keys[0]
    next_node = node_keys[1]
    
    # Fulfill assignments and force mastery to simulate the node being complete
    node_assignments = orchestrator.graph.nodes[first_node].get('assignments', [])
    fulfilled_ids = [a.get("id") for a in node_assignments]
    
    with patch.object(orchestrator, '_save_chat'):
        orchestrator.bkt.mastery_states[first_node] = 1.0
        
        # Seed the database so hydrate picks up the mastery
        import src.database.db as db
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            "INSERT OR REPLACE INTO session_node_states (session_id, node_id, bkt_prob, consecutive_failures, fulfilled_assignment_ids, is_mastered) VALUES (?, ?, ?, ?, ?, ?)",
            ("test_session_safeguards_unique", first_node, 1.0, 0, str(fulfilled_ids).replace("'", '"'), 1)
        )
        conn.commit()
        conn.close()
        
        orchestrator.app.invoke = MagicMock(return_value={
            "tutor_message": "¡Excelente! Pasemos al siguiente tema.",
            "mdp_action": "ADVANCE",
            "node_id": first_node,
            "evaluation": None,
            "consecutive_failures": {},
            "total_cost": 0.0
        })
        
        # Hydrate the state
        import src.database.db as db
        orchestrator.graph.hydrate("test_session_safeguards_unique")
        
        # Fire
        res = orchestrator.process_student_message("Si, claro.")
        
        # Next active node should now be the next_node in the topological sort
        active_node = orchestrator._get_active_node()
        assert active_node["id"] == next_node

