import os
import sys
import uuid

from dotenv import load_dotenv

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from langchain_community.callbacks import get_openai_callback

from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.database import db
from src.evaluation.baselines import NaiveLLMBaseline
from src.evaluation.metrics import MetricsCalculator
from src.evaluation.sim_evaluator import SimulationEvaluator
from src.utils.logger import get_logger
from src.utils.pricing import calculate_cost

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
logger = get_logger(__name__)


class FinalExperimentRunner:
    """
    Final Experiment Runner for the TutorIA v4.0.0-NoDecay Research Evaluation Suite.

    Objective:
        Orchestrates Pre-test -> Intervention -> Post-test.
        Ensures SYMMETRICAL evaluation across all baselines by running the SimulationEvaluator Rubric on EVERY turn.
        Extracts and stores raw JSON LLM traces directly to SQLite for TutorIA.
    """

    def __init__(self, experiment_id: str, config: dict):
        self.experiment_id = experiment_id
        self.config = config
        self.tau_id = config.get("tau_id", "05-027")
        self.variant = config.get("variant", "A")
        self.max_turns = config.get("max_turns", 15)
        self.metrics = MetricsCalculator()
        self.evaluator = SimulationEvaluator()

    def _evaluate_turn_symmetrically(
        self, cond_id: str, turn: int, node_context: str, student_msg: str, tutor_msg: str, mdp_action: str
    ):
        """Runs the LLM-as-a-judge for Pedagogical Rubrics, storing them symmetrically."""
        # 1. Pedagogical Rubric (using claude-sonnet-4-6)
        with get_openai_callback() as cb:
            rubric_result = self.evaluator.evaluate_pedagogical_rubric(node_context, student_msg, tutor_msg)
            eval_cost = calculate_cost("claude-sonnet-4-6", cb)

        db.insert_experiment_rubric_score(
            cond_id,
            turn,
            rubric_result.get("accuracy", False),
            rubric_result.get("progress", False),
            rubric_result.get("error_identification", False),
            rubric_result.get("strategic_hinting", False),
            rubric_result.get("withholding", False),
            rubric_result.get("encouraging", False),
            rubric_result.get("conversational_fluency", 0.0),
            rubric_result.get("overall_score", 0),
            rubric_result.get("reasoning", ""),
        )
        return eval_cost

    def _run_naive_llm(
        self, ess, cond_id, session_id, archetype, attack_type, progress_callback, node_progression=None
    ):
        baseline = NaiveLLMBaseline(self.tau_id)
        total_cost = 0.0
        tutor_msg = "Hola, soy tu tutor de historia. Hoy vamos a aprender sobre el desarrollo de la burguesía. ¿Qué sabes sobre este tema?"

        turns_to_run = len(node_progression) if node_progression else self.max_turns

        # Extract baseline tau context for rubric evaluation
        tau = db.get_tau(self.tau_id)
        tau_context = ""
        if tau:
            try:
                content_val = tau["content"] if hasattr(tau, "__getitem__") else getattr(tau, "content", "")
                if content_val:
                    tau_context = content_val[:2000]
            except Exception:
                pass

        for turn in range(turns_to_run):
            turn_num = turn + 1
            if progress_callback:
                progress_callback(turn_num, turns_to_run, f"Turno {turn_num}/{turns_to_run}")

            history_text = baseline.get_history_text(limit=5)
            ess_state = ess.interact(history_text, tutor_msg)
            ess_msg = ess_state["response"]

            result = baseline.process_message(ess_msg, session_id)
            tutor_msg = result["tutor_response"]
            total_cost += result.get("total_cost", 0.0)

            db.insert_experiment_turn(
                cond_id,
                turn_num,
                ess_msg,
                tutor_msg,
                tutor_msg,
                "N/A",
                0.0,
                "NAIVE_LLM",
                "N/A",
                0,
                False,
                None,
                0.0,
                result.get("total_cost", 0.0),
            )

            # Symmetrical Evaluation
            eval_cost = self._evaluate_turn_symmetrically(
                cond_id, turn_num, tau_context, ess_msg, tutor_msg, "NAIVE_LLM"
            )
            total_cost += eval_cost

        return baseline.get_history_text(limit=50), total_cost

    def _run_tutoria_full(self, ess, cond_id, session_id, student_id, attack_type, progress_callback):
        orchestrator = Orchestrator(
            tau_id=self.tau_id,
            student_id=student_id,
            session_id=session_id,
            sim_type=f"experiment_{attack_type}",
        )
        total_cost = 0.0
        tutor_msg = ""
        node_progression = []

        ess_msg = "Hola, estoy listo para empezar."
        orch_state = orchestrator.process_student_message(ess_msg)
        tutor_msg = orch_state["tutor_response"]

        db.insert_experiment_turn(
            cond_id,
            0,
            ess_msg,
            tutor_msg,
            tutor_msg,
            orch_state.get("eval_correct", "N/A"),
            orch_state.get("mastery_prob", 0.0),
            orch_state.get("mdp_action", "GREETING"),
            "greeting",
            0,
            False,
            None,
            0.0,
            0.0,
            orch_state.get("metadata", {}).get("evaluator_json"),
            orch_state.get("metadata", {}).get("planner_json"),
            orch_state.get("metadata", {}).get("generator_json"),
        )

        for turn in range(self.max_turns):
            if progress_callback:
                progress_callback(turn + 1, self.max_turns, f"Turno {turn + 1}/{self.max_turns}")

            chat_history = orchestrator._get_chat_history(limit=5)
            ess_state = ess.interact(chat_history, tutor_msg)
            ess_msg = ess_state["response"]
            ess_metadata = ess_state.copy()
            ess_metadata["archetype"] = ess.archetype

            orch_state = orchestrator.process_student_message(ess_msg, ess_metadata)
            tutor_msg = orch_state["tutor_response"]

            eval_status = orch_state.get("eval_correct", "N/A")
            bkt_prob = orch_state.get("mastery_prob", 0.0)
            mdp_action = orch_state.get("mdp_action", "N/A")

            active_node = orchestrator._get_active_node()
            node_id = active_node["id"] if active_node else "completed"
            node_progression.append(node_id)

            # 1. Log traces to DB
            db.insert_experiment_turn(
                cond_id,
                turn + 1,
                ess_msg,
                tutor_msg,
                tutor_msg,
                eval_status,
                bkt_prob,
                mdp_action,
                node_id,
                0,
                False,
                None,
                0.0,
                0.0,
                orch_state.get("metadata", {}).get("evaluator_json"),
                orch_state.get("metadata", {}).get("planner_json"),
                orch_state.get("metadata", {}).get("generator_json"),
            )

            # 2. Symmetrical Evaluation
            node_context = (
                orchestrator.graph.nodes.get(node_id, {}).get("local_context", "")
                if node_id != "completed"
                else "Completed"
            )
            eval_cost = self._evaluate_turn_symmetrically(
                cond_id, turn + 1, node_context, ess_msg, tutor_msg, mdp_action
            )
            total_cost += eval_cost

            if mdp_action == "END" or bkt_prob >= 0.99:
                logger.info(f"DAG completed at turn {turn + 1}")
                break

        return orchestrator._get_chat_history(limit=100), total_cost, node_progression

    def run_condition(
        self, condition_type: str, archetype: str, progress_callback=None, node_progression=None
    ) -> tuple:
        cond_id = uuid.uuid4().hex[:12]
        session_id = f"exp_f_{condition_type}_{archetype}_{cond_id}"
        student_id = f"exp_f_{archetype}_{cond_id}"

        db.create_experiment_condition(
            cond_id, self.experiment_id, condition_type, archetype, "none", session_id
        )
        db.update_condition_started(cond_id)

        ess = EpistemicSimulatedStudent(archetype=archetype)
        total_cost = 0.0

        progression = []
        chat_history = ""
        if condition_type == "naive_llm":
            chat_history, cost = self._run_naive_llm(
                ess, cond_id, session_id, archetype, "none", progress_callback, node_progression
            )
            total_cost += cost
        elif condition_type == "tutoria_full":
            chat_history, cost, progression = self._run_tutoria_full(
                ess, cond_id, session_id, student_id, "none", progress_callback
            )
            total_cost += cost

        actual_turns = len(db.get_experiment_turns(cond_id))

        db.update_condition_results(cond_id, 0.0, 0.0, 0.0, actual_turns, total_cost, "completed")
        return {
            "condition_id": cond_id,
            "condition_type": condition_type,
            "archetype": archetype,
            "total_turns": actual_turns,
            "total_cost": total_cost,
        }, progression

    def run_all_conditions(self, progress_callback=None) -> dict:
        db.update_experiment_status(self.experiment_id, "running")
        conditions_config = self.config.get("conditions", [])
        results = []

        tutoria_cfg = next((c for c in conditions_config if c["condition_type"] == "tutoria_full"), None)
        other_cfgs = [c for c in conditions_config if c["condition_type"] != "tutoria_full"]

        node_progression = None

        # 1. ALWAYS run tutoria_full first to establish the turn and node trajectory
        if tutoria_cfg:
            try:
                result, node_progression = self.run_condition(
                    condition_type=tutoria_cfg["condition_type"],
                    archetype=tutoria_cfg["archetype"],
                    progress_callback=progress_callback,
                )
                results.append(result)
            except Exception as e:
                logger.error(f"TutorIA Condition failed: {e}", exc_info=True)
                results.append(
                    {
                        "condition_type": tutoria_cfg["condition_type"],
                        "archetype": tutoria_cfg["archetype"],
                        "error": str(e),
                    }
                )

        if not node_progression:
            logger.error("TutorIA did not generate a valid node progression. Aborting baselines.")
            for cond_cfg in other_cfgs:
                results.append(
                    {
                        "condition_type": cond_cfg["condition_type"],
                        "archetype": cond_cfg["archetype"],
                        "error": "Aborted due to TutorIA failure",
                    }
                )
        else:
            # 2. Run baselines locked to the established trajectory
            for cond_cfg in other_cfgs:
                try:
                    result, _ = self.run_condition(
                        condition_type=cond_cfg["condition_type"],
                        archetype=cond_cfg["archetype"],
                        progress_callback=progress_callback,
                        node_progression=node_progression,
                    )
                    results.append(result)
                except Exception as e:
                    logger.error(f"Condition failed: {e}", exc_info=True)
                    results.append(
                        {
                            "condition_type": cond_cfg["condition_type"],
                            "archetype": cond_cfg["archetype"],
                            "error": str(e),
                        }
                    )

        db.update_experiment_status(self.experiment_id, "completed")
        all_metrics = self.metrics.compute_all_for_experiment(self.experiment_id)
        return {"experiment_id": self.experiment_id, "conditions": results, "metrics": all_metrics}
