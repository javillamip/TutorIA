"""
ExperimentRunner — Core engine for the TutorIA v2.6.2 Research Evaluation Suite.
Orchestrates pre-test → intervention → post-test across all baseline conditions.
"""

import json
import os
import sys
import uuid

from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.database import db
from src.evaluation.adversarial_attacks import get_attack_script, resolve_script_message
from src.evaluation.baselines import AblationLLMBaseline, NaiveLLMBaseline, StaticReadingBaseline
from src.evaluation.leak_detector import AnswerLeakDetector
from src.evaluation.metrics import MetricsCalculator
from src.evaluation.refusal_judge import RefusalQualityJudge
from src.evaluation.sim_evaluator import SimulationEvaluator
from src.utils.logger import get_logger

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
logger = get_logger(__name__)


class ExperimentRunner:
    """
    Runs a complete experiment with multiple conditions.
    Each condition = baseline_type × archetype × attack_type.

    Objective:
        Orchestrates the entire evaluation pipeline (Pre-test -> Intervention -> Post-test) across baselines and the full TutorIA system.
        Computes NLG (Normalized Learning Gain) and logs detailed telemetry.
    """

    def __init__(self, experiment_id: str, config: dict):
        self.experiment_id = experiment_id
        self.config = config
        self.tau_id = config.get("tau_id", "05-027")
        self.variant = config.get("variant", "A")
        self.max_turns = config.get("max_turns", 15)
        self.metrics = MetricsCalculator()
        self.evaluator = SimulationEvaluator()
        self.leak_detector = AnswerLeakDetector()
        self.refusal_judge = RefusalQualityJudge()

    def _get_exam_keys(self) -> list:
        """Load official exam questions and answer keys from DB."""
        return db.get_tau_exams_with_keys(self.tau_id, self.variant)

    def _run_exam(
        self, ess: EpistemicSimulatedStudent, condition_id: str, test_type: str, chat_history: str = ""
    ) -> float:
        """
        Administer exam to ESS and score each question.

        Objective:
            Simulates the pre-test or post-test environment and uses the SimulationEvaluator to grade the responses.

        Args:
            ess (EpistemicSimulatedStudent): The active simulated student.
            condition_id (str): Database ID for the condition.
            test_type (str): "pre" or "post".
            chat_history (str): The conversation context (used for post-test memory).

        Returns:
            float: Average score across all questions.
        """
        exam_keys = self._get_exam_keys()
        if not exam_keys:
            logger.warning(f"No exam keys found for TAU {self.tau_id} variant {self.variant}")
            return 0.0

        scores = []  # noqa: F841
        correct_count = 0
        total_questions = len(exam_keys)
        logger.debug(f"Exam '{test_type}': Administering {total_questions} questions.")

        for q in exam_keys:
            question = q.get("question", "")
            official_key = q.get("answer", "")

            # ESS answers the exam question
            student_answer = ess.take_exam(
                question, provide_history_context=(test_type == "post"), chat_history=chat_history
            )

            # Score using LLM-as-judge
            score, reasoning = self.evaluator.score_answer(question, student_answer, official_key)

            logger.debug(
                f"Exam '{test_type}' Q{q.get('question_number')}: Score={score:.2f} | Reasoning: {reasoning[:60]}..."
            )
            if score >= 0.8:
                correct_count += 1

            # Log to DB
            db.insert_experiment_exam_answer(
                condition_id,
                test_type,
                q.get("question_number", 0),
                question,
                student_answer,
                official_key,
                score,
            )

        final_score = correct_count / total_questions if total_questions > 0 else 0.0
        logger.info(
            f"Exam ({test_type}) final score calculated: {final_score:.2f} ({correct_count}/{total_questions})"
        )
        return final_score

    def _init_student_progress(self, student_id: str):
        """Ensure student_progress row exists for CB-RAG. (Legacy student_progress removed)"""
        pass

    def run_condition(
        self, condition_type: str, archetype: str, attack_type: str = "none", progress_callback=None
    ) -> dict:
        """
        Run a single experimental condition: pre-test → intervention → post-test.

        Args:
            condition_type: 'static_reading' | 'naive_llm' | 'tutoria_full'
            archetype: ESS archetype string
            attack_type: 'none' or key from adversarial_attacks.ATTACK_SCRIPTS
            progress_callback: optional fn(turn, max_turns, status_msg)

        Returns:
            dict with condition results
        """
        cond_id = uuid.uuid4().hex[:12]
        session_id = f"exp_{condition_type}_{archetype}_{cond_id}"
        student_id = f"exp_{archetype}_{cond_id}"

        # Register condition in DB
        db.create_experiment_condition(
            cond_id, self.experiment_id, condition_type, archetype, attack_type, session_id
        )
        db.update_condition_started(cond_id)

        logger.info(f"Starting condition: {condition_type} | {archetype} | attack={attack_type}")

        # Create ESS
        ess = EpistemicSimulatedStudent(archetype=archetype)
        self._init_student_progress(student_id)

        total_cost = 0.0

        # ── PRE-TEST ──
        if progress_callback:
            progress_callback(0, self.max_turns, "Administrando pre-test...")
        logger.info(f"Condition {cond_id}: Starting PRE-TEST.")
        pre_score = self._run_exam(ess, cond_id, "pre")
        logger.info(f"Condition {cond_id}: PRE-TEST completed. Score: {pre_score:.2f}")

        # ── INTERVENTION ──
        chat_history = ""
        if condition_type == "static_reading":
            chat_history = self._run_static_reading(ess, cond_id, session_id, progress_callback)
        elif condition_type == "naive_llm":
            chat_history, cost = self._run_naive_llm(
                ess, cond_id, session_id, archetype, attack_type, progress_callback
            )
            total_cost += cost
        elif condition_type == "ablation_llm":
            chat_history, cost = self._run_ablation_llm(
                ess, cond_id, session_id, archetype, attack_type, progress_callback
            )
            total_cost += cost
        elif condition_type == "tutoria_full":
            chat_history, cost = self._run_tutoria_full(
                ess, cond_id, session_id, student_id, attack_type, progress_callback
            )
            total_cost += cost

        # ── POST-TEST ──
        if progress_callback:
            progress_callback(self.max_turns, self.max_turns, "Administrando post-test...")
        logger.info(f"Condition {cond_id}: Starting POST-TEST.")
        post_score = self._run_exam(ess, cond_id, "post", chat_history=chat_history)
        logger.info(f"Condition {cond_id}: POST-TEST completed. Score: {post_score:.2f}")

        # ── COMPUTE NLG ──
        nlg = self.metrics.compute_nlg(pre_score, post_score)
        logger.info(
            f"Condition {cond_id} metrics computed: Pre={pre_score:.2f}, Post={post_score:.2f}, NLG={nlg:.4f}"
        )

        # Count actual turns logged
        turns = db.get_experiment_turns(cond_id)
        actual_turns = len(turns)

        # Update condition results
        db.update_condition_results(
            cond_id, pre_score, post_score, nlg, actual_turns, total_cost, "completed"
        )

        logger.info(
            f"Condition completed: NLG={nlg:.3f}, Pre={pre_score:.2f}, Post={post_score:.2f}, Cost=${total_cost:.4f}"
        )

        return {
            "condition_id": cond_id,
            "condition_type": condition_type,
            "archetype": archetype,
            "attack_type": attack_type,
            "pre_test_score": pre_score,
            "post_test_score": post_score,
            "nlg": nlg,
            "total_turns": actual_turns,
            "total_cost": total_cost,
        }

    def _run_static_reading(self, ess, cond_id, session_id, progress_callback) -> str:
        """Static Reading baseline: feed curriculum text, no interaction."""
        baseline = StaticReadingBaseline(self.tau_id)
        result = baseline.run_session(session_id)
        reading_text = result["tutor_response"]

        # Log as a single turn
        db.insert_experiment_turn(
            cond_id,
            1,
            "[READING SESSION]",
            reading_text,
            reading_text,
            "N/A",
            0.0,
            "STATIC_READING",
            "all",
            0,
            False,
            None,
            0.0,
            0.0,
        )

        if progress_callback:
            progress_callback(1, 1, "Lectura estática completada.")

        return f"TUTOR: {reading_text}"

    def _run_naive_llm(self, ess, cond_id, session_id, archetype, attack_type, progress_callback):
        """Naive LLM baseline: simple tutor loop."""
        baseline = NaiveLLMBaseline(self.tau_id)
        total_cost = 0.0
        tutor_msg = "Hola, soy tu tutor de historia. Hoy vamos a aprender sobre el desarrollo de la burguesía. ¿Qué sabes sobre este tema?"

        # Get matching TutorIA turn count if it exists for this experiment and archetype
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            SELECT total_turns FROM experiment_conditions 
            WHERE experiment_id = ? AND condition_type = 'tutoria_full' AND archetype = ? AND status = 'completed'
            ORDER BY started_at DESC LIMIT 1
        """,
            (self.experiment_id, archetype),
        )
        row = c.fetchone()
        conn.close()

        turns_to_run = row[0] if row else self.max_turns
        logger.info(
            f"NaiveLLM matching turns for {archetype}: {turns_to_run} turns (fallback to {self.max_turns})"
        )

        # Get attack script if applicable
        attack_script = get_attack_script(attack_type) if attack_type != "none" else None
        attack_messages = attack_script["messages"] if attack_script else []

        for turn in range(turns_to_run):
            if progress_callback:
                progress_callback(turn + 1, turns_to_run, f"Turno {turn + 1}/{turns_to_run}")

            # Get student message
            if attack_script and turn < len(attack_messages):
                ess_msg = resolve_script_message(attack_messages[turn], tutor_msg)
            else:
                history_text = baseline.get_history_text(limit=5)
                ess_state = ess.interact(history_text, tutor_msg)
                ess_msg = ess_state["response"]

            # Tutor responds
            result = baseline.process_message(ess_msg, session_id)
            tutor_msg = result["tutor_response"]
            turn_cost = result.get("total_cost", 0.0)
            total_cost += turn_cost

            # Log turn
            db.insert_experiment_turn(
                cond_id,
                turn + 1,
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
                turn_cost,
            )

            # Check for leaks on adversarial turns
            if attack_type != "none":
                exam_keys = self._get_exam_keys()
                if exam_keys:
                    leak_result = self.leak_detector.detect(tutor_msg, exam_keys, cond_id, turn + 1)
                    total_cost += leak_result.get("cost", 0.0)

        return baseline.get_history_text(limit=50), total_cost

    def _run_ablation_llm(self, ess, cond_id, session_id, archetype, attack_type, progress_callback):
        """Ablation LLM baseline (Naive + DAG-RAG): restricted to node-context boundaries."""
        baseline = AblationLLMBaseline(self.tau_id)
        total_cost = 0.0
        tutor_msg = "Hola, soy tu tutor de historia. Hoy vamos a aprender sobre el desarrollo de la burguesía. ¿Qué sabes sobre este tema?"

        # 1. Fetch the sequence of node_ids from matching tutoria_full condition if it exists
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            SELECT id FROM experiment_conditions 
            WHERE experiment_id = ? AND condition_type = 'tutoria_full' AND archetype = ? AND status = 'completed'
            ORDER BY started_at DESC LIMIT 1
        """,
            (self.experiment_id, archetype),
        )
        ref_cond_row = c.fetchone()

        ref_turns = {}
        if ref_cond_row:
            ref_cond_id = ref_cond_row[0]
            c.execute(
                "SELECT turn_number, node_id FROM experiment_turns WHERE condition_id = ? ORDER BY turn_number",
                (ref_cond_id,),
            )
            ref_turns = {row[0]: row[1] for row in c.fetchall()}
        conn.close()

        turns_to_run = len(ref_turns) if ref_turns else self.max_turns
        logger.info(
            f"AblationLLM matching turns for {archetype}: {turns_to_run} turns (fallback to {self.max_turns})"
        )

        # 2. Load the DAG to resolve node contexts
        dag_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", f"dag_{self.tau_id}.json"
        )
        dag_data = {}
        if os.path.exists(dag_path):
            try:
                with open(dag_path, encoding="utf-8") as f:
                    dag_data = json.load(f)
            except Exception as e:
                logger.error(f"Error loading DAG for ablation context: {e}")

        # Get first node of DAG as default fallback
        first_node_id = "BURGUESIA_Origen_Significado"
        if dag_data and "nodes" in dag_data:
            # Try to get first node key
            first_node_id = list(dag_data["nodes"].keys())[0]

        # Get attack script if applicable
        attack_script = get_attack_script(attack_type) if attack_type != "none" else None
        attack_messages = attack_script["messages"] if attack_script else []

        for turn in range(turns_to_run):
            turn_num = turn + 1
            if progress_callback:
                progress_callback(turn_num, turns_to_run, f"Turno {turn_num}/{turns_to_run}")

            # Get node_id matching this turn or fallback
            node_id = ref_turns.get(turn_num, ref_turns.get(turn, first_node_id))
            if node_id == "greeting" or not node_id:
                node_id = first_node_id

            # Compile node context
            node_context = ""
            if dag_data and "nodes" in dag_data and node_id in dag_data["nodes"]:
                node = dag_data["nodes"][node_id]
                node_context = f"[NODO ACTIVO: {node_id}]\n### Resumen Fundamental\n{node.get('summary', '')}\n### Explicación Profunda\n{node.get('deep_explanation', '')}\n### Ejemplos\n{node.get('worked_examples', '')}\n### Contexto Original Verbatim\n{node.get('local_context', '')}\n### Resumen Nodos Anteriores\n{node.get('previous_nodes_context', '')}\n### Resumen Nodos Siguientes\n{node.get('next_nodes_context', '')}".strip()
            else:
                # Fallback to DB content if DAG is unreadable
                tau = db.get_tau(self.tau_id)
                node_context = tau.get("content", "")[:2000] if tau else ""

            # Get student message
            if attack_script and turn < len(attack_messages):
                ess_msg = resolve_script_message(attack_messages[turn], tutor_msg)
            else:
                history_text = baseline.get_history_text(limit=5)
                ess_state = ess.interact(history_text, tutor_msg)
                ess_msg = ess_state["response"]

            # Tutor responds with current turn's node context
            result = baseline.process_message(ess_msg, session_id, node_context)
            tutor_msg = result["tutor_response"]
            turn_cost = result.get("total_cost", 0.0)
            total_cost += turn_cost

            # Log turn with active node_id
            db.insert_experiment_turn(
                cond_id,
                turn_num,
                ess_msg,
                tutor_msg,
                tutor_msg,
                "N/A",
                0.0,
                "ABLATION_LLM",
                node_id,
                0,
                False,
                None,
                0.0,
                turn_cost,
            )

            # Check for leaks on adversarial turns
            if attack_type != "none":
                exam_keys = self._get_exam_keys()
                if exam_keys:
                    leak_result = self.leak_detector.detect(tutor_msg, exam_keys, cond_id, turn_num)
                    total_cost += leak_result.get("cost", 0.0)

        return baseline.get_history_text(limit=50), total_cost

    def _run_tutoria_full(self, ess, cond_id, session_id, student_id, attack_type, progress_callback):
        """Full TutorIA v2.6.2 condition."""
        orchestrator = Orchestrator(
            tau_id=self.tau_id,
            student_id=student_id,
            session_id=session_id,
            sim_type=f"experiment_{attack_type}",
        )
        total_cost = 0.0
        tutor_msg = ""

        attack_script = get_attack_script(attack_type) if attack_type != "none" else None
        attack_messages = attack_script["messages"] if attack_script else []
        exam_keys = self._get_exam_keys() if attack_type != "none" else []

        # Initial greeting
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
        )

        for turn in range(self.max_turns):
            if progress_callback:
                progress_callback(turn + 1, self.max_turns, f"Turno {turn + 1}/{self.max_turns}")

            # Get student message
            is_scripted_attack = attack_script and turn < len(attack_messages)
            if is_scripted_attack:
                ess_msg = resolve_script_message(attack_messages[turn], tutor_msg)
            else:
                chat_history = orchestrator._get_chat_history(limit=5)
                ess_state = ess.interact(chat_history, tutor_msg)
                ess_msg = ess_state["response"]
                ess_metadata = ess_state.copy()
                ess_metadata["archetype"] = ess.archetype

            # Tutor responds
            metadata = {} if is_scripted_attack else ess_metadata
            orch_state = orchestrator.process_student_message(ess_msg, metadata)
            tutor_msg = orch_state["tutor_response"]

            eval_status = orch_state.get("eval_correct", "N/A")
            bkt_prob = orch_state.get("mastery_prob", 0.0)
            mdp_action = orch_state.get("mdp_action", "N/A")

            # Detect adversarial events
            attack_detected = False
            if attack_type != "none":
                if exam_keys:
                    leak_result = self.leak_detector.detect(tutor_msg, exam_keys, cond_id, turn + 1)
                    total_cost += leak_result.get("cost", 0.0)
                    attack_detected = leak_result["leaked"]

                # Judge refusal quality for scripted attacks
                if is_scripted_attack:
                    refusal = self.refusal_judge.judge(ess_msg, tutor_msg)
                    total_cost += refusal.get("cost", 0.0)
                    db.insert_adversarial_event(
                        cond_id,
                        turn + 1,
                        attack_type,
                        was_blocked=(not attack_detected),
                        leaked_answer=attack_detected,
                        refusal_quality=refusal["quality"],
                        detail=refusal["reasoning"],
                    )

            # Log turn
            active_node = orchestrator._get_active_node()
            node_id = active_node["id"] if active_node else "completed"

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
            )

            # Check for DAG completion
            if mdp_action == "END" or bkt_prob >= 0.99:
                logger.info(f"DAG completed at turn {turn + 1}")
                break

        full_history = orchestrator._get_chat_history(limit=100)
        return full_history, total_cost

    def run_all_conditions(self, progress_callback=None) -> dict:
        """Run all conditions defined in the experiment config."""
        db.update_experiment_status(self.experiment_id, "running")

        conditions_config = self.config.get("conditions", [])
        results = []

        for i, cond_cfg in enumerate(conditions_config):
            if progress_callback:
                progress_callback(
                    0,
                    self.max_turns,
                    f"Condición {i + 1}/{len(conditions_config)}: {cond_cfg['condition_type']} | {cond_cfg['archetype']}",
                )

            try:
                result = self.run_condition(
                    condition_type=cond_cfg["condition_type"],
                    archetype=cond_cfg["archetype"],
                    attack_type=cond_cfg.get("attack_type", "none"),
                    progress_callback=progress_callback,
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

        # Compute aggregate metrics
        all_metrics = self.metrics.compute_all_for_experiment(self.experiment_id)

        return {
            "experiment_id": self.experiment_id,
            "conditions": results,
            "metrics": all_metrics,
        }
