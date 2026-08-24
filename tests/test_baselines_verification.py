import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.baselines import AblationLLMBaseline, NaiveLLMBaseline, extract_pdf_text_for_tau
from src.evaluation.experiment_runner import ExperimentRunner


def test_extract_pdf_text_for_tau():
    """Verify that we can extract text from the local PDF file."""
    tau_id = "05-027"
    try:
        text = extract_pdf_text_for_tau(tau_id)
        assert len(text) > 500, "Extracted text should be significant"
        assert "burguesía" in text.lower() or "burguesia" in text.lower(), (
            "Should contain terms related to burguesía"
        )
        print(f"\n[OK] Extracted {len(text)} characters from PDF.")
    except FileNotFoundError as e:
        pytest.skip(f"PDF file for {tau_id} not found in user path: {e}")


@patch("src.evaluation.baselines.ChatOpenAI")
def test_naive_llm_baseline_pdf_loading(mock_chat_openai):
    """Verify that NaiveLLMBaseline is correctly initialized with the PDF text."""
    tau_id = "05-027"

    mock_llm_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Respuesta simulada del tutor."
    mock_llm_instance.invoke.return_value = mock_response
    mock_chat_openai.return_value = mock_llm_instance

    baseline = NaiveLLMBaseline(tau_id)
    assert hasattr(baseline, "full_tau_text"), "Baseline should have full_tau_text attribute"
    assert len(baseline.full_tau_text) > 0, "Curriculum text should be populated"

    res = baseline.process_message("¿Quiénes eran los burgueses?", "test_session_naive")
    assert res["tutor_response"] == "Respuesta simulada del tutor."
    assert res["mdp_action"] == "NAIVE_LLM"
    assert res["mastery_prob"] == 0.0


@patch("src.evaluation.baselines.ChatOpenAI")
def test_ablation_llm_baseline(mock_chat_openai):
    """Verify that AblationLLMBaseline uses node context context boundaries."""
    tau_id = "05-027"

    mock_llm_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Respuesta simulada de Ablación."
    mock_llm_instance.invoke.return_value = mock_response
    mock_chat_openai.return_value = mock_llm_instance

    baseline = AblationLLMBaseline(tau_id)
    res = baseline.process_message(
        "¿Quiénes eran los burgueses?",
        "test_session_ablation",
        node_context="Este es el contexto limitado del primer nodo.",
    )
    assert res["tutor_response"] == "Respuesta simulada de Ablación."
    assert res["mdp_action"] == "ABLATION_LLM"
    assert res["mastery_prob"] == 0.0


@patch("src.evaluation.experiment_runner.EpistemicSimulatedStudent")
def test_experiment_runner_baseline_pacing_alignment(mock_student_class):
    """Verify that baseline pacing alignment uses tutoria_full turn counts when available."""
    # Setup mocks
    mock_student = MagicMock()
    mock_student.interact.return_value = {"response": "Respuesta estudiante simulada."}
    mock_student.take_exam.return_value = "Respuesta examen simulada."
    mock_student_class.return_value = mock_student

    # Mock database helper calls
    exp_id = "mock_exp_id_123"
    runner_config = {"tau_id": "05-027", "variant": "A", "max_turns": 15, "conditions": []}

    runner = ExperimentRunner(exp_id, runner_config)
    runner.evaluator = MagicMock()
    runner.evaluator.score_answer.return_value = (1.0, "Correcto")

    # 1. Test case when NO previous tutoria_full condition exists (uses fallback = max_turns = 15)
    with patch("src.database.db.get_connection") as mock_conn:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None  # No completed tutoria_full
        mock_conn.return_value.cursor.return_value = mock_cursor

        # Mock process_message of NaiveLLMBaseline to avoid real API calls
        with patch.object(
            NaiveLLMBaseline,
            "process_message",
            return_value={"tutor_response": "Tutor msg", "total_cost": 0.01},
        ) as mock_process:
            _, _ = runner._run_naive_llm(
                mock_student, "cond_naive", "session_naive", "Fact-Collector", "none", None
            )
            assert mock_process.call_count == 15, "Should run for fallback max_turns = 15 turns"

    # 2. Test case when previous tutoria_full condition exists with 7 turns
    with patch("src.database.db.get_connection") as mock_conn:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = (7,)  # 7 turns
        mock_conn.return_value.cursor.return_value = mock_cursor

        with patch.object(
            NaiveLLMBaseline,
            "process_message",
            return_value={"tutor_response": "Tutor msg", "total_cost": 0.01},
        ) as mock_process:
            _, _ = runner._run_naive_llm(
                mock_student, "cond_naive", "session_naive", "Fact-Collector", "none", None
            )
            assert mock_process.call_count == 7, "Should run for aligned 7 turns matching tutoria_full"
