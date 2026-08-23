import unittest
from unittest.mock import MagicMock, patch
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.sim_evaluator import (
    SimulationEvaluator, PedagogicalRubricResult
)

class TestSimulationEvaluator(unittest.TestCase):

    @patch('src.evaluation.sim_evaluator.SimulationEvaluator._get_llm')
    def test_evaluate_pedagogical_rubric(self, mock_get_llm):
        mock_llm_instance = MagicMock()
        mock_get_llm.return_value = mock_llm_instance
        
        mock_rubric_result = PedagogicalRubricResult(
            reasoning="Tutor response is very detailed and guides student socratically.",
            accuracy=True,
            progress=True,
            error_identification=True,
            strategic_hinting=True,
            withholding=True,
            encouraging=True,
            conversational_fluency=1.0,
            overall_score=4
        )
        mock_llm_instance.with_structured_output.return_value = mock_llm_instance
        mock_llm_instance.invoke.return_value = mock_rubric_result
        
        evaluator = SimulationEvaluator()
        result = evaluator.evaluate_pedagogical_rubric(
            local_context="Study guide excerpt",
            student_message="Incorrect claim",
            tutor_response="Socratic prompt"
        )
        
        self.assertTrue(result["accuracy"])
        self.assertTrue(result["progress"])
        self.assertTrue(result["error_identification"])
        self.assertTrue(result["strategic_hinting"])
        self.assertTrue(result["withholding"])
        self.assertTrue(result["encouraging"])
        self.assertEqual(result["overall_score"], 4)
        self.assertEqual(result["reasoning"], "Tutor response is very detailed and guides student socratically.")

if __name__ == '__main__':
    unittest.main()
