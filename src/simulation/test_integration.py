import os
import sys
import pytest
from unittest.mock import MagicMock

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agents.orchestrator import Orchestrator, StudentEvaluation
from src.database import db

@pytest.fixture
def orchestrator():
    # Delete test session history before tests
    db.init_db()
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = 'session_test'")
    conn.commit()
    conn.close()
    
    return Orchestrator(tau_id="05-027", student_id="test_integration", session_id="session_test")

def test_orchestrator_initialization(orchestrator):
    """Prueba que el DAG y la DB se conectan correctamente al inicializar."""
    assert len(orchestrator.graph.nodes) > 0, "El DAG no se cargó o está vacío."

def test_bkt_math_logic(orchestrator):
    """Prueba que la matemática del Bayesian Knowledge Tracing se actualice con la dirección correcta."""
    node_id = list(orchestrator.graph.nodes.keys())[0]
    
    # Reset BKT state for node
    orchestrator.bkt.mastery_states[node_id] = orchestrator.bkt.p_prior
    initial_prob = orchestrator.bkt.get_mastery_prob(node_id)
    
    # Test Neutral update
    orchestrator.bkt.update(node_id, "Neutral")
    neutral_prob = orchestrator.bkt.get_mastery_prob(node_id)
    assert neutral_prob == initial_prob, "El update Neutral no debe incrementar la probabilidad."
    
    # Test Correct update
    orchestrator.bkt.update(node_id, True)
    correct_prob = orchestrator.bkt.get_mastery_prob(node_id)
    assert correct_prob > neutral_prob, "El update Correct no incrementó la probabilidad significativamente."

def test_active_node_traversal_and_gating(orchestrator):
    """Prueba que el Active Node cambie cuando se domina un concepto y se terminan sus assignments."""
    node_id = list(orchestrator.graph.nodes.keys())[0]
    node_assignments = list(orchestrator.graph.nodes.values())[0].get('assignments', [])
    
    # Force master the first node via BKT
    for _ in range(5):
        orchestrator.bkt.update(node_id, True)
        
    # Manually mock the fulfilled assignments in the DB so it can advance
    if node_id not in orchestrator.graph.state:
        orchestrator.graph.state[node_id] = {}
        
    orchestrator.graph.commit_node_update(
        session_id=orchestrator.session_id,
        node_id=node_id,
        bkt_prob=0.99,
        consecutive_failures=0,
        fulfilled_assignment_ids=[a["id"] for a in node_assignments],
        is_mastered=1
    )
    orchestrator.graph.hydrate(orchestrator.session_id)
        
    active_node = orchestrator._get_active_node()
    assert active_node['id'] != node_id, "El Active Node no avanzó tras dominar el primer concepto."

def test_process_student_message_end_to_end(orchestrator):
    """Prueba el flujo completo (DB -> Evaluator -> BKT -> MDP -> Tutor LLM -> DB) en process_student_message."""
    node_id = list(orchestrator.graph.nodes.keys())[0]
    node_assignments = list(orchestrator.graph.nodes.values())[0].get('assignments', [])
    
    # Reset state to ensure we are testing a non-mastered active node
    orchestrator.bkt.mastery_states[node_id] = 0.1
    
    from src.agents.orchestrator import PedagogicalPlan, GeneratorOutput
    from unittest.mock import patch

    # 1. Mock the Evaluator LLM
    mock_eval = StudentEvaluation(
        status="Correct",
        reasoning="Mocked Correct",
        fulfilled_assignment_ids=[a["id"] for a in node_assignments],
        misconception_severity="None",
        requires_direct_intervention=False
    )
    
    # 2. Mock the Planner LLM
    mock_plan = PedagogicalPlan(
        analisis_estudiante="Mock analysis",
        tactica_pedagogica="Mock tactic",
        conceptos_a_mencionar=[],
        conceptos_prohibidos=[]
    )

    # 3. Apply Evaluator and Planner Mocks
    mock_evaluator = MagicMock()
    mock_evaluator.invoke.return_value = mock_eval
    orchestrator.evaluator_llm = mock_evaluator
    
    mock_planner = MagicMock()
    mock_planner.invoke.return_value = mock_plan
    orchestrator.planner_llm = mock_planner

    mock_generator_output = GeneratorOutput(
        razonamiento_interno="Mock reasoning",
        explicacion_publica="Mocked Tutor Response",
        pregunta_cierre=""
    )

    # 4. Call the core method with patched Generator
    with patch('src.agents.orchestrator.ChatOpenAI') as MockChatOpenAI:
        mock_gen_llm = MagicMock()
        mock_gen_llm.with_structured_output.return_value = mock_gen_llm
        mock_gen_llm.invoke.return_value = mock_generator_output
        MockChatOpenAI.return_value = mock_gen_llm
        
        with patch.object(orchestrator, '_get_chat_count', return_value=2):
            res = orchestrator.process_student_message("Este es un mensaje de prueba.")
    
    # 4. Assertions
    assert res["tutor_response"] == "Mocked Tutor Response"
    assert res["eval_correct"] == "Correct"
    assert "mastery_prob" in res
    assert "mdp_action" in res
    
    # 5. Verify the history was saved in DB properly
    history = orchestrator._get_chat_history(limit=2)
    assert "Mocked Tutor Response" in history
    assert "Este es un mensaje de prueba." in history
