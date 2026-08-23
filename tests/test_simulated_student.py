import pytest
from unittest.mock import MagicMock, patch
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agents.simulated_student import EpistemicSimulatedStudent, UnlockedConcepts, RefinedResponse

@pytest.fixture
def student():
    return EpistemicSimulatedStudent(archetype="Fact-Collector")

def test_interact_cost_fallback(student):
    """
    Test that the simulated student properly calculates fallback cost when
    the callback returns 0.0 total_cost but has token usage.
    """
    from src.agents.simulated_student import StudentDraft, DraftSelection
    # Mock LLMs
    mock_draft = StudentDraft(razonamiento_interno="Mock reasoning", respuesta="Draft response")
    student.draft_llm = MagicMock()
    student.draft_llm.invoke.return_value = mock_draft

    mock_judge = DraftSelection(selected_index=0, reasoning="Mock selected")
    student.judge_llm = MagicMock()
    student.judge_llm.invoke.return_value = mock_judge

    mock_refine = RefinedResponse(
        refined_text="Refined response",
        leaked_concepts_pruned=["expert concept"]
    )
    student.refiner_llm = MagicMock()
    student.refiner_llm.invoke.return_value = mock_refine

    mock_learning = UnlockedConcepts(concepts=["new historical fact"])
    student.learning_llm = MagicMock()
    student.learning_llm.invoke.return_value = mock_learning

    # Mock the callback manager context to force total_cost=0.0 but >0 tokens
    class MockCallback:
        def __init__(self):
            self.total_cost = 0.0
            self.total_tokens = 2000
            self.prompt_tokens = 1500
            self.completion_tokens = 500
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch('src.agents.simulated_student.get_openai_callback', return_value=MockCallback()):
        res = student.interact("History context", "Tutor asks question")

    # The expected fallback cost is calculated using gpt-5.4-mini pricing:
    # cost = (1500 * 0.75 / 1000000) + (500 * 4.50 / 1000000) = 0.001125 + 0.00225 = 0.003375
    expected_cost = 0.003375
    
    assert res["response"] == "Refined response"
    assert res["cost"] == pytest.approx(expected_cost)
    assert "new historical fact" in student.unlocked_kg_nodes
