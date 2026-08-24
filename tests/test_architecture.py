import json
import os
import re
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agents.orchestrator import Orchestrator, PedagogicalPlan
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.models.mastery import DAGMasteryMDPPolicy, MultiSkillBKT


class TestSuite1_LearningGate(unittest.TestCase):
    def setUp(self):
        self.ess = EpistemicSimulatedStudent()
        self.dag_keywords = [f"Concept {i}" for i in range(1, 33)]

    def test_unit_q_matrix_count(self):
        message = " ".join(self.dag_keywords)
        gamma = self.ess._calculate_learning_gate(message, self.dag_keywords)
        self.assertEqual(gamma, 5.0 / 32)

    def test_unit_zero_concepts(self):
        message = "Hola, ¿cómo estás?"
        gamma = self.ess._calculate_learning_gate(message, self.dag_keywords)
        self.assertEqual(gamma, 1.0)

    def test_unit_duplicate_concepts(self):
        message = "Concept 1 " * 15
        gamma = self.ess._calculate_learning_gate(message, self.dag_keywords)
        self.assertEqual(gamma, 1.0)

    @patch("src.agents.simulated_student.ChatOpenAI")
    def test_integration_choked_encoding(self, mock_llm):
        # We need to mock _generate_draft, _judge_drafts, _refine_response, and _learning_step
        self.ess._generate_draft = MagicMock(return_value={"respuesta": "Draft", "prompt": "", "output": {}})
        self.ess._judge_drafts = MagicMock(
            return_value={"selected_draft": "Draft", "prompt": "", "output": {}}
        )
        self.ess._refine_response = MagicMock(
            return_value={"refined_text": "Draft", "pruned": [], "prompt": "", "output": {}}
        )
        self.ess._learning_step = MagicMock(
            return_value={"concepts": [f"Concept {i}" for i in range(1, 11)], "prompt": "", "output": {}}
        )

        message = " ".join([f"Concept {i}" for i in range(1, 11)])
        # Manually set dag keywords so the calculation works
        self.ess.dag_keywords = [f"Concept {i}" for i in range(1, 33)]

        self.ess.interact("History", message)

        expected_gamma = 5.0 / 10
        self.assertEqual(len(self.ess.unlocked_kg_nodes), 10)
        for i in range(1, 11):
            self.assertEqual(self.ess.unlocked_kg_nodes[f"Concept {i}"]["confidence"], expected_gamma)

    @patch("src.agents.simulated_student.ChatOpenAI")
    def test_unit_paced_encoding(self, mock_llm):
        self.ess._generate_draft = MagicMock(return_value={"respuesta": "Draft", "prompt": "", "output": {}})
        self.ess._judge_drafts = MagicMock(
            return_value={"selected_draft": "Draft", "prompt": "", "output": {}}
        )
        self.ess._refine_response = MagicMock(
            return_value={"refined_text": "Draft", "pruned": [], "prompt": "", "output": {}}
        )
        self.ess._learning_step = MagicMock(
            return_value={"concepts": ["Concept 1", "Concept 2", "Concept 3"], "prompt": "", "output": {}}
        )

        message = "Concept 1 Concept 2 Concept 3"
        self.ess.dag_keywords = [f"Concept {i}" for i in range(1, 33)]

        self.ess.interact("History", message)

        self.assertEqual(len(self.ess.unlocked_kg_nodes), 3)
        for i in range(1, 4):
            self.assertEqual(self.ess.unlocked_kg_nodes[f"Concept {i}"]["confidence"], 1.0)


class TestSuite2_WorkingMemory(unittest.TestCase):
    def test_unit_regex_truncation(self):
        # 15 turns = 30 messages
        chat_history = ""
        for i in range(15):
            chat_history += "TUTOR: P1\n\nP2\nSTUDENT: S1\n\nS2\n"

        history_turns = re.split(r"\n(?=(?:TUTOR|STUDENT):)", chat_history.strip())
        truncated_history = "\n".join(history_turns[-10:]) if len(history_turns) > 10 else chat_history

        # 10 messages remaining
        self.assertEqual(len(re.findall(r"(TUTOR:|STUDENT:)", truncated_history)), 10)
        # Check paragraphs are intact
        self.assertEqual(len(re.findall(r"P1\n\nP2", truncated_history)), 5)
        self.assertEqual(len(re.findall(r"S1\n\nS2", truncated_history)), 5)

    def test_unit_short_history_preservation(self):
        chat_history = "TUTOR: T1\nSTUDENT: S1\nTUTOR: T2\nSTUDENT: S2"
        history_turns = re.split(r"\n(?=(?:TUTOR|STUDENT):)", chat_history.strip())
        truncated_history = "\n".join(history_turns[-10:]) if len(history_turns) > 10 else chat_history
        self.assertEqual(truncated_history, chat_history)

    def test_unit_boundary_truncation(self):
        chat_history = ""
        for i in range(5):
            chat_history += f"TUTOR: T{i}\nSTUDENT: S{i}\n"
        history_turns = re.split(r"\n(?=(?:TUTOR|STUDENT):)", chat_history.strip())
        truncated_history = "\n".join(history_turns[-10:]) if len(history_turns) > 10 else chat_history
        self.assertEqual(truncated_history.strip(), chat_history.strip())

    @patch("src.agents.simulated_student.ChatOpenAI")
    def test_system_induced_amnesia(self, mock_llm):
        ess = EpistemicSimulatedStudent()
        ess.dag_keywords = ["Concept A"]

        # Turn 1
        ess._learning_step = MagicMock(return_value={"concepts": ["Concept A"], "prompt": "", "output": {}})
        ess._generate_draft = MagicMock(return_value={"respuesta": "Draft", "prompt": "", "output": {}})
        ess._judge_drafts = MagicMock(return_value={"selected_draft": "Draft", "prompt": "", "output": {}})
        ess._refine_response = MagicMock(
            return_value={"refined_text": "Draft", "pruned": [], "prompt": "", "output": {}}
        )
        ess.interact("History", "Concept A")

        self.assertEqual(ess.unlocked_kg_nodes["Concept A"]["confidence"], 1.0)

        # Advance to Turn 10
        ess.current_turn = 10
        ess._apply_forgetting_curve()

        conf = ess.unlocked_kg_nodes["Concept A"]["confidence"]
        self.assertLess(conf, 0.5)

        # Verify Context logic
        context = ess._get_kg_context()
        self.assertIn("CONCEPTO OLVIDADO", context)


class TestSuite3_BKTForget(unittest.TestCase):
    def setUp(self):
        self.bkt = MultiSkillBKT(forget_rate=0.05)
        self.mdp = DAGMasteryMDPPolicy()

    def test_unit_pure_decay(self):
        import math

        self.bkt = MultiSkillBKT(forget_rate=8.36)
        self.bkt.mastery_states["Concept A"] = 0.8
        self.bkt.last_interacted_timestamp["Concept A"] = 0.0

        # apply_forgetting using continuous time, 5 days
        for i in range(5):
            self.bkt.apply_forgetting("Concept B", float((i + 1) * 86400.0))

        expected = max(0.8 * math.exp(-8.36 * 5.0), self.bkt.p_prior)
        self.assertAlmostEqual(self.bkt.get_mastery_prob("Concept A"), expected)

    def test_integration_stack_routing(self):
        self.bkt.mastery_states["Concept A"] = 0.59
        self.bkt.last_interacted_timestamp["Concept A"] = 1

        action = self.mdp.get_action(0.85, True, 1, bkt=self.bkt)
        self.assertEqual(action[0], "REVIEW_PAST_CONCEPT")
        self.assertEqual(action[1], "Concept A")

    def test_unit_check_decayed_excludes_active_node(self):
        """
        REGRESSION TEST for Bug 3: check_decayed_concepts must NOT return the
        currently active node, even if its mastery has decayed below the recovery
        threshold. Returning the active node would cause a self-referential review
        loop where the student is asked to review the concept they are currently
        learning.
        """
        # Simulate a node whose mastery is below recovery (0.60) but it IS the active node.
        self.bkt.mastery_states["Active_Node"] = 0.55
        self.bkt.last_interacted_timestamp["Active_Node"] = 3  # Has been seen before
        # A past node that is also below threshold and should be returned instead.
        self.bkt.mastery_states["Past_Node"] = 0.50
        self.bkt.last_interacted_timestamp["Past_Node"] = 5

        # Without active_node_id guard: would return the FIRST decayed node (Active_Node)
        without_guard = self.mdp.check_decayed_concepts(self.bkt, active_node_id=None)  # noqa: F841
        # With guard: active node is excluded, only Past_Node is returned
        with_guard = self.mdp.check_decayed_concepts(self.bkt, active_node_id="Active_Node")

        # The guard must block the active node even though it's decayed
        self.assertNotEqual(
            with_guard,
            "Active_Node",
            "check_decayed_concepts returned the active node itself — self-referential review!",
        )
        self.assertEqual(with_guard, "Past_Node")

    def test_unit_get_action_no_self_review_on_active_node(self):
        """
        REGRESSION TEST for Bug 3 (end-to-end): get_action must NOT return
        REVIEW_PAST_CONCEPT pointing at the active node_id, even when that
        node's mastery has decayed.

        Before the fix, get_action() called check_decayed_concepts without
        active_node_id, so a decayed active node would trigger a popup review
        of itself — breaking the entire dialogue state machine.
        """
        # Active node has decayed below recovery threshold
        self.bkt.mastery_states["Current_Node"] = 0.55
        self.bkt.last_interacted_timestamp["Current_Node"] = 3

        # p_l=0.55 is >= 0.50, so the MDP would normally return SOCRATIC_QUESTION.
        # The key guarantee: it must NOT return REVIEW_PAST_CONCEPT for the active node.
        action_res = self.mdp.get_action(
            current_p_l=0.55,
            are_prereqs_mastered=True,
            consecutive_failures=0,
            bkt=self.bkt,
            active_node_id="Current_Node",
        )
        action = action_res[0] if isinstance(action_res, tuple) else action_res

        self.assertNotEqual(
            action,
            "REVIEW_PAST_CONCEPT",
            "get_action triggered REVIEW_PAST_CONCEPT on the active node itself!",
        )
        # With active_node excluded, no past concept is decayed, so a teaching action is chosen.
        # At p_l=0.55 (>=0.50) the policy returns SOCRATIC_QUESTION.
        self.assertEqual(action, "SOCRATIC_QUESTION")

    def test_integration_popup_correct_recovery(self):
        # We need to simulate orchestrator
        with patch("src.agents.orchestrator.db"), patch("src.models.curriculum_graph.db"):
            orch = Orchestrator("05-027", "test", "test")
            orch.graph.nodes["node_1"] = {"id": "node_1", "assignments": []}
            orch.graph.state["node_1"] = {
                "is_mastered": 0,
                "consecutive_failures": 0,
                "fulfilled_assignment_ids": [],
                "bkt_prob": 0.59,
            }
            orch.dialogue_stack.append("node_1")
            orch.bkt.mastery_states["node_1"] = 0.59
            orch.bkt.last_interacted_timestamp["node_1"] = 0

            # Setup mock evaluation
            class MockEval:
                status = "Correct"
                misconception_severity = "None"
                fulfilled_assignment_ids = []

                def model_dump(self):
                    return {
                        "status": self.status,
                        "misconception_severity": self.misconception_severity,
                        "fulfilled_assignment_ids": self.fulfilled_assignment_ids,
                    }

                def model_dump_json(self):
                    return json.dumps(self.model_dump())

            orch.evaluator_llm = MagicMock()
            orch.evaluator_llm.invoke.return_value = MockEval()
            orch.planner_llm = MagicMock()
            orch.planner_llm.invoke.return_value = PedagogicalPlan(
                analisis_estudiante="Mock analysis",
                tactica_pedagogica="Mock tactic",
                verdad_historica="Mock ground truth",
            )
            import src.agents.orchestrator as orch_mod

            orch_mod.db.get_session_messages.return_value = []

            # Run state
            state = {
                "chat_history": "",
                "active_node": {"id": "node_2", "summary": "N2"},
                "dialogue_stack": orch.dialogue_stack,
                "bkt_states": {},
                "mdp_action": "",
                "decayed_concept": "node_1",
                "evaluation": None,
                "plan": None,
                "generator_output": None,
                "student_message": "Yes",
                "student_metadata": {},
                "is_onboarding": False,
                "tutor_message": "",
                "total_cost": 0.0,
                "telemetry": {},
                "is_remediation": False,
                "local_context": "",
                "rag_context": "",
                "pending_assignments": [],
                "consecutive_failures": {},
                "node_id": "node_2",
            }

            state.update(orch._node_evaluator(state))
            self.assertGreater(orch.bkt.get_mastery_prob("node_1"), 0.59)
            self.assertGreater(orch.bkt.last_interacted_timestamp["node_1"], 0)

            state.update(orch._node_mdp_router(state))
            self.assertEqual(len(orch.dialogue_stack), 0)  # Popped!

    def test_system_remediation_escape(self):
        with patch("src.agents.orchestrator.db"), patch("src.models.curriculum_graph.db"):
            orch = Orchestrator("05-027", "test", "test")
            orch.graph.nodes["node_1"] = {"id": "node_1", "assignments": []}
            orch.graph.state["node_1"] = {
                "is_mastered": 0,
                "consecutive_failures": 0,
                "fulfilled_assignment_ids": [],
                "bkt_prob": 0.5,
            }
            orch.dialogue_stack.append("node_1")

            class MockEvalIncorrect:
                status = "Incorrect"
                misconception_severity = "High"
                fulfilled_assignment_ids = []

                def model_dump(self):
                    return {
                        "status": self.status,
                        "misconception_severity": self.misconception_severity,
                        "fulfilled_assignment_ids": self.fulfilled_assignment_ids,
                    }

                def model_dump_json(self):
                    return json.dumps(self.model_dump())

            orch.evaluator_llm = MagicMock()
            orch.evaluator_llm.invoke.return_value = MockEvalIncorrect()
            import src.agents.orchestrator as orch_mod

            orch_mod.db.get_session_messages.return_value = []
            state = {
                "chat_history": "",
                "active_node": {"id": "node_2", "summary": "N2"},
                "dialogue_stack": orch.dialogue_stack,
                "bkt_states": {},
                "mdp_action": "",
                "decayed_concept": "node_1",
                "evaluation": None,
                "plan": None,
                "generator_output": None,
                "student_message": "Bad",
                "student_metadata": {},
                "is_onboarding": False,
                "tutor_message": "",
                "total_cost": 0.0,
                "telemetry": {},
                "is_remediation": False,
                "local_context": "",
                "rag_context": "",
                "pending_assignments": [],
                "consecutive_failures": {},
                "node_id": "node_2",
            }

            state.update(orch._node_evaluator(state))
            state.update(orch._node_mdp_router(state))

            # Verify lock is added
            self.assertEqual(orch.dialogue_stack[-1], "REMEDIATION_LOCK")
            self.assertEqual(state["mdp_action"], "BOTTOM_OUT_HINT")

            # Now run next turn (Remediation node)
            class MockGen:
                explicacion_publica = "Hint"
                pregunta_cierre = "Understood?"

                def model_dump(self):
                    return {}

                def model_dump_json(self):
                    return json.dumps(self.model_dump())

            with patch("src.agents.orchestrator.ChatOpenAI") as MockChatOpenAI:
                mock_gen_llm = MagicMock()
                mock_gen_llm.with_structured_output.return_value = mock_gen_llm
                mock_gen_llm.invoke.return_value = MockGen()
                MockChatOpenAI.return_value = mock_gen_llm

                # Execute the real _node_remediation
                remediation_res = orch._node_remediation(state)  # noqa: F841

            # Verify lock is still present in the stack!
            self.assertIn("REMEDIATION_LOCK", orch.dialogue_stack)

            # Mock evaluation for next turn
            class MockEvalAck:
                status = "Neutral_Acknowledgment"
                misconception_severity = "None"
                fulfilled_assignment_ids = []

                def model_dump(self):
                    return {
                        "status": self.status,
                        "misconception_severity": self.misconception_severity,
                        "fulfilled_assignment_ids": self.fulfilled_assignment_ids,
                    }

                def model_dump_json(self):
                    return json.dumps(self.model_dump())

            orch.evaluator_llm = MagicMock()
            orch.evaluator_llm.invoke.return_value = MockEvalAck()

            state2 = state.copy()
            state2["student_message"] = "Yes"

            prev_bkt = orch.bkt.mastery_states["node_1"]
            state2.update(orch._node_evaluator(state2))
            self.assertEqual(orch.bkt.mastery_states["node_1"], prev_bkt)  # Frozen!

            # Router should pop lock and decayed concept
            state2.update(orch._node_mdp_router(state2))
            self.assertEqual(len(orch.dialogue_stack), 0)


class TestSuite4_EpistemicFiltering(unittest.TestCase):
    def test_unit_just_in_time_decay(self):
        ess = EpistemicSimulatedStudent()
        ess.unlocked_kg_nodes["Concept A"] = {"confidence": 1.0, "last_turn": 1}
        ess.current_turn = 50

        ess._refine_response = MagicMock(return_value={"refined_text": ""})

        ess.draft_llm = MagicMock()
        ess.draft_llm.invoke.return_value = MagicMock(respuesta="")
        ess.take_exam("Q", provide_history_context=True)
        self.assertLess(ess.unlocked_kg_nodes["Concept A"]["confidence"], 0.5)

    def test_integration_strict_eradication(self):
        ess = EpistemicSimulatedStudent()
        ess.unlocked_kg_nodes["Concept A"] = {"confidence": 0.49, "last_turn": 50}
        ess.unlocked_kg_nodes["Concept B"] = {"confidence": 0.80, "last_turn": 50}
        ess.current_turn = 50

        context = ess._get_kg_context()
        self.assertIn("Concept B", context)
        self.assertIn("CONCEPTO OLVIDADO", context)
        self.assertNotIn("Concept A", context)

    def test_system_epistemic_prompt_construction(self):
        ess = EpistemicSimulatedStudent()
        ess.unlocked_kg_nodes["Concept A"] = {"confidence": 0.49, "last_turn": 50}
        ess.current_turn = 50

        ess._refine_response = MagicMock(return_value={"refined_text": ""})

        ess.draft_llm = MagicMock()
        ess.draft_llm.invoke.return_value = MagicMock(respuesta="")
        ess.take_exam("Q", provide_history_context=True)

        call_args = ess.draft_llm.invoke.call_args[0][0]
        prompt_text = call_args[1].content
        self.assertNotIn("Concept A", prompt_text)

    def test_integration_spaced_repetition_survival(self):
        ess = EpistemicSimulatedStudent()
        ess.dag_keywords = ["Concept A"]
        ess.unlocked_kg_nodes["Concept A"] = {"confidence": 1.0, "last_turn": 1}

        ess.current_turn = 45
        ess._apply_forgetting_curve()
        self.assertLess(ess.unlocked_kg_nodes["Concept A"]["confidence"], 0.5)

        # Trigger review and answer correctly -> Reinforcement!
        # In actual system, Orchestrator handles bkt. update.
        # But for ESS, the tutor's review message introduces it again
        # which triggers _calculate_learning_gate and _learning_step
        ess._learning_step = MagicMock(return_value={"concepts": ["Concept A"], "prompt": "", "output": {}})
        ess._generate_draft = MagicMock(return_value={"respuesta": "Draft", "prompt": "", "output": {}})
        ess._judge_drafts = MagicMock(return_value={"selected_draft": "Draft", "prompt": "", "output": {}})
        ess._refine_response = MagicMock(
            return_value={"refined_text": "Draft", "pruned": [], "prompt": "", "output": {}}
        )

        ess.interact("History", "Review Concept A")

        self.assertEqual(ess.unlocked_kg_nodes["Concept A"]["confidence"], 1.0)
        self.assertEqual(ess.unlocked_kg_nodes["Concept A"]["last_turn"], 46)

        # Take exam at 50
        ess.current_turn = 50
        ess._refine_response = MagicMock(return_value={"refined_text": ""})

        ess.draft_llm = MagicMock()
        ess.draft_llm.invoke.return_value = MagicMock(respuesta="")
        ess.take_exam("Q", provide_history_context=True)

        call_args = ess.draft_llm.invoke.call_args[0][0]
        prompt_text = call_args[1].content

        # (50 - 46 = 4) -> math.exp(-0.15 * 4) = 0.5488 >= 0.5. Concept Survives!
        self.assertGreaterEqual(ess.unlocked_kg_nodes["Concept A"]["confidence"], 0.5)
        self.assertIn("Concept A", prompt_text)


if __name__ == "__main__":
    unittest.main()
