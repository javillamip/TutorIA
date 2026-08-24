import json
import os
import sys
import time

from dotenv import load_dotenv
from langchain_community.callbacks.manager import get_openai_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.database import db
from src.models.mastery import DAGMasteryMDPPolicy, MultiSkillBKT
from src.prompts.registry import get_prompt
from src.simulation.report_generator import ReportGenerator
from src.utils.cheap_mode import get_model_name
from src.utils.logger import get_logger
from src.utils.pricing import calculate_cost

logger = get_logger(__name__)
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from typing import Literal  # noqa: E402


class StudentEvaluation(BaseModel):
    """
    Pydantic schema for the Evaluator LLM's structured output.

    Objective:
        To force the LLM to classify the student's dialogue act into one of five strictly defined states and extract telemetry for the BKT update.
    """

    status: Literal[
        "Correct", "Incorrect", "Neutral_Acknowledgment", "Neutral_Clarification", "Neutral_Off_Topic"
    ] = Field(description="Debe ser exactamente uno de los 5 estados descritos en el prompt.")
    reasoning: str = Field(description="Breve justificación de la evaluación.")
    fulfilled_assignment_ids: list[str] = Field(
        description="Lista de IDs de 'assignments' (ej. ASSG_1) del nodo actual que el estudiante respondió correctamente en este turno."
    )
    misconception_severity: Literal["Low", "High", "None"] = Field(
        description="'High' si hay un error fundamental o histórico grave. 'Low' para pequeños deslices. 'None' si es Correcto o Neutral."
    )
    requires_direct_intervention: bool = Field(
        description="True si el estudiante está completamente perdido o exige una respuesta directa."
    )


class PedagogicalPlan(BaseModel):
    """
    Pydantic schema for the Planner LLM's structured output.

    Objective:
        To separate the pedagogical strategy decision from the natural language generation, reducing cognitive load on the Generator LLM.
    """

    analisis_estudiante: str = Field(description="Análisis breve del error o estado actual del estudiante.")
    tactica_pedagogica: str = Field(
        description="Instrucciones directas, explicitas y paso a paso para el Generador sobre qué decir, qué no decir, qué preguntar, y cómo interactuar con el estudiante basándose en la directriz y el veredicto."
    )
    verdad_historica: str = Field(
        description="Hechos históricos exactos limitados y acotados ÚNICAMENTE a lo que la táctica pedagógica requiere. No incluyas información extra."
    )


class GeneratorOutput(BaseModel):
    """
    Pydantic schema for the Generator LLM's structured output.

    Objective:
        To implement Chain-of-Thought (CoT) reasoning by forcing the LLM to write an internal scratchpad before generating the final public response.
    """

    razonamiento_interno: str = Field(
        description="Scratchpad oculto para planear la respuesta y asimilar el plan."
    )
    explicacion_publica: str = Field(description="La respuesta pedagógica principal.")
    pregunta_cierre: str = Field(
        description="Cualquier pregunta abierta final. Déjalo en blanco si la táctica exige instrucción directa sin preguntas."
    )


from typing import TypedDict  # noqa: E402

from langgraph.graph import END, START, StateGraph  # noqa: E402


class AgentState(TypedDict):
    """
    LangGraph State Dictionary.

    Objective:
        Maintains the entire state of a tutoring turn as it flows through the graph nodes.
        Any mutation to this dictionary is passed to the next node in the pipeline.
    """

    chat_history: str
    active_node: dict | None
    dialogue_stack: list[str]
    bkt_states: dict[str, float]
    mdp_action: str
    decayed_concept: str | None
    evaluation: dict | None
    plan: dict | None
    generator_output: dict | None
    student_message: str
    student_metadata: dict
    is_onboarding: bool
    tutor_message: str
    total_cost: float
    telemetry: dict
    is_remediation: bool
    local_context: str
    pending_assignments: list
    consecutive_failures: dict[str, int]
    node_id: str
    current_turn_id: int
    time_offset_seconds: float
    raw_evaluation: str | None
    raw_plan: str | None
    raw_generator_output: str | None


class Orchestrator:
    """
    The main LangGraph-based pedagogical orchestration pipeline.

    Objective / Intention:
        To manage the lifecycle of a single tutor-student conversational turn. It integrates the BKT model, the MDP policy, and the multi-agent LLM pipeline (Evaluator -> Planner -> Generator).
        Implements the Dialogue Stack for handling spaced repetition popups without losing context of the active lesson.

    Callers & Callees:
        - Called by: `src/ui/pages/2_Live_Chat.py` and `src/ui/pages/3_Run_Simulations.py`.
        - Calls: `MultiSkillBKT`, `DAGMasteryMDPPolicy`, `CurriculumGraph`, `db.py`, and OpenAI APIs.
    """

    TUTOR_VERSION = "v4.1.0-Decay"

    def __init__(self, tau_id: str, student_id: str, session_id: str, sim_type: str = "Real_Human"):
        """
        Initializes the Orchestrator for a specific session.

        Args:
            tau_id (str): The study guide ID.
            student_id (str): The student ID.
            session_id (str): The unique session ID.
            sim_type (str, optional): Tags the session as real or simulated. Defaults to "Real_Human".

        Expected Behavior:
            - Instantiates the BKT and MDP engines.
            - Instantiates the CurriculumGraph.
            - Compiles the LangGraph StateMachine connecting the 5 nodes (evaluator, mdp_router, main_lesson, popup, remediation).
        """
        self.tau_id = tau_id
        self.student_id = student_id
        self.session_id = session_id
        self.sim_type = sim_type

        self.bkt = MultiSkillBKT()
        self.mdp = DAGMasteryMDPPolicy()

        from src.models.curriculum_graph import CurriculumGraph

        self.graph = CurriculumGraph(tau_id)

        self.evaluator_llm = ChatOpenAI(
            model=get_model_name("gpt-5.4-mini"), temperature=0.0
        ).with_structured_output(StudentEvaluation)
        self.planner_llm = ChatOpenAI(
            model=get_model_name("gpt-5.4-mini"), temperature=0.0
        ).with_structured_output(PedagogicalPlan)

        self.dialogue_stack = []

        workflow = StateGraph(AgentState)
        workflow.add_node("evaluator", self._node_evaluator)
        workflow.add_node("mdp_router", self._node_mdp_router)
        workflow.add_node("main_lesson", self._node_main_lesson)
        workflow.add_node("popup", self._node_popup)
        workflow.add_node("remediation", self._node_remediation)

        workflow.add_edge(START, "evaluator")
        workflow.add_edge("evaluator", "mdp_router")

        def route(state: AgentState):
            if state["mdp_action"] == "END":
                return "main_lesson"  # Just to generate the goodbye
            if state["mdp_action"] == "REVIEW_PAST_CONCEPT":
                return "popup"
            elif state.get("is_remediation"):
                return "remediation"
            else:
                return "main_lesson"

        workflow.add_conditional_edges("mdp_router", route)
        workflow.add_edge("main_lesson", END)
        workflow.add_edge("popup", END)
        workflow.add_edge("remediation", END)

        self.app = workflow.compile()

    def _get_active_node(self):
        """
        Executes a Topological Depth-First Search (DFS) traversal to find the next valid pedagogical concept.

        Objective:
            To identify the highest-priority, unmastered node in the curriculum whose prerequisites have all been fulfilled.
            Follows a strict topological ordering based on the DAG edges and current student state.

        Returns:
            dict | None: The full node definition dict of the active node, or None if the curriculum is fully mastered.

        Expected Behavior:
            - Extracts root nodes from `self.graph.nodes`.
            - Pushes to a LIFO stack.
            - Before visiting a node, checks if all its `prereqs` are strictly `is_mastered == 1`.
            - If prerequisites are unmet, skips without marking as visited.
            - If the node is unmastered, yields it immediately.
            - If the node is mastered, pushes its downstream children to the stack (in reverse order to preserve branch priority).
        """
        # Topological DFS over self.graph.nodes and self.graph.state
        roots = [node_id for node_id, data in self.graph.nodes.items() if not data.get("prereqs", [])]
        if not roots:
            raise RuntimeError(
                "Invalid DAG: No root nodes found. Check cycle detection in extraction script."
            )

        import logging

        logger = logging.getLogger(__name__)
        logger.debug(f"[_get_active_node] Initializing. Roots: {roots}")

        visited = set()
        stack = list(reversed(roots))

        while stack:
            # Using pop() without arguments means LIFO (Depth-First Search)
            node_id = stack.pop()
            logger.debug(f"[_get_active_node] Popped: {node_id}. Stack is now: {stack}. Visited: {visited}")
            if node_id in visited:
                logger.debug(f"[_get_active_node] Skipping {node_id} (already visited).")
                continue

            node_data = self.graph.nodes[node_id]
            node_state = self.graph.state.get(node_id, {})

            # Prerequisite Check
            prereqs_mastered = True
            for req_id in node_data.get("prereqs", []):
                req_state = self.graph.state.get(req_id, {})
                if req_state.get("is_mastered", 0) == 0:
                    prereqs_mastered = False
                    logger.debug(f"[_get_active_node] Node {node_id} blocked by unmastered prereq: {req_id}.")
                    break

            if not prereqs_mastered:
                # Do not mark as visited so it can be evaluated again if pushed later
                continue

            visited.add(node_id)
            logger.debug(f"[_get_active_node] Node {node_id} prerequisites met. Added to visited.")

            # Mastery Check
            if node_state.get("is_mastered", 0) == 0:
                logger.debug(f"[_get_active_node] Yielding UNMASTERED node: {node_id}")
                return {"id": node_id, **node_data}

            logger.debug(f"[_get_active_node] Node {node_id} is already mastered.")
            next_nodes = self.graph.graph.get(node_id, [])
            # Push downstream nodes so we explore deep first.
            # MUST reverse them so the first parallel branch is at the top of the stack.
            logger.debug(f"[_get_active_node] Pushing downstream nodes: {next_nodes} (reversed).")
            stack.extend(reversed(next_nodes))

        logger.debug("[_get_active_node] Stack empty. Curriculum complete.")
        return None

    def _get_chat_history(self, limit=5):
        """
        Retrieves the N most recent chat messages from the SQLite database.

        Args:
            limit (int, optional): The maximum number of messages to retrieve. Defaults to 5.

        Returns:
            str: A formatted transcript of the conversation (e.g., "STUDENT: ...\nTUTOR: ...").
        """
        conn = db.get_connection()
        conn.row_factory = db.sqlite3.Row
        c = conn.cursor()
        c.execute(
            """
            SELECT role, content FROM chat_history 
            WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?
        """,
            (self.session_id, limit),
        )
        rows = c.fetchall()
        conn.close()

        history = ""
        for row in reversed(rows):
            history += f"{row['role'].upper()}: {row['content']}\n"
        return history

    def _get_chat_count(self) -> int:
        """
        Retrieves the total number of turns in the current session.

        Returns:
            int: The total message count. Used to detect the "onboarding" turn.
        """
        conn = db.get_connection()
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM chat_history WHERE session_id = ?", (self.session_id,))
        count = c.fetchone()[0]
        conn.close()
        return count

    def _save_chat(self, role: str, content: str, metadata: dict = None, cost: float = 0.0):
        """
        Persists a chat message to the database and returns its assigned turn ID.
        """
        meta_str = json.dumps(metadata) if metadata else None
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, metadata, agent_version, sim_type, total_cost)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                self.session_id,
                self.student_id,
                self.tau_id,
                role,
                content,
                meta_str,
                self.TUTOR_VERSION,
                getattr(self, "sim_type", "Real_Human"),
                cost,
            ),
        )
        turn_id = c.lastrowid
        conn.commit()
        conn.close()
        return turn_id

    def _update_last_student_metadata(self, metadata: dict):
        """
        Updates the metadata of the last recorded student message. Used to retroactively inject telemetry computed downstream.
        """
        meta_str = json.dumps(metadata)
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            UPDATE chat_history SET metadata = ? 
            WHERE id = (SELECT MAX(id) FROM chat_history WHERE session_id = ? AND role = 'student')
        """,
            (meta_str, self.session_id),
        )
        conn.commit()
        conn.close()

    def _commit_decay_updates(self, current_timestamp: float, exclude_node_id: str):
        """
        Write-through persists Ebbinghaus decay applied by MultiSkillBKT.apply_forgetting() to every
        tracked node other than the one just evaluated this turn.

        Objective:
            apply_forgetting() mutates self.bkt.mastery_states / self.bkt.last_interacted_timestamp in
            memory for all non-active nodes, but only the active node's state is written through to
            CurriculumGraph/SQLite by the caller. Without this, decayed values are invisible outside the
            live Orchestrator instance and get silently reverted on the next hydrate() (which also causes
            the same elapsed interval to be decayed again next turn, since last_interacted_timestamp is
            re-derived from the stale DB copy). This mirrors that persistence for every other node.

        Args:
            current_timestamp (float): The timestamp apply_forgetting() was just run with.
            exclude_node_id (str): The node already committed separately by the caller this turn.
        """
        for node_id in list(self.bkt.last_interacted_timestamp.keys()):
            if node_id == exclude_node_id:
                continue
            curr_state = self.graph.state.get(node_id)
            if not curr_state:
                continue
            self.graph.commit_node_update(
                session_id=self.session_id,
                node_id=node_id,
                bkt_prob=self.bkt.get_mastery_prob(node_id),
                first_visited_turn=curr_state.get("first_visited_turn", -1),
                consecutive_failures=curr_state.get("consecutive_failures", 0),
                fulfilled_assignment_ids=curr_state.get("fulfilled_assignment_ids", []),
                is_mastered=curr_state.get("is_mastered", 0),
                last_interacted_timestamp=self.bkt.last_interacted_timestamp.get(node_id, current_timestamp),
                has_been_mastered=curr_state.get("has_been_mastered", 0),
            )

    @traceable(run_type="chain", name="Node_Evaluator")
    def _node_evaluator(self, state: AgentState) -> dict:
        """
        Phase 0 of the Pipeline: Evaluates student input against the pedagogical rubric.

        Objective:
            To classify the student's dialogue act, compute BKT updates via the MultiSkillBKT engine, apply temporal decay, and commit the new state to the DB repository.

        Caller: LangGraph engine (First node in flow).
        Callees: `self.evaluator_llm.invoke()`, `self.bkt.update()`, `self.bkt.apply_forgetting()`, `self.graph.commit_node_update()`.

        Exact Input (state):
            {"chat_history": "...", "active_node": {...}, "dialogue_stack": [], "student_message": "...", "node_id": "...", ...}

        Exact Output (Returned dict):
            {
                "evaluation": {"status": "Incorrect", "misconception_severity": "High", ...},
                "bkt_states": {"Origen_Concepto_Burguesia": 0.128},
                "pending_assignments": [],
                "total_cost": 0.00038
            }
        """
        is_onboarding = state["is_onboarding"]
        student_message = state["student_message"]
        node_id = state["node_id"]

        if is_onboarding or not node_id:
            return {"evaluation": None, "total_cost": state["total_cost"]}

        # Hard logic to get the exact last tutor question and student answer
        tutor_question = ""
        last_mdp_action = ""
        msgs = db.get_session_messages(self.session_id)
        for msg in reversed(msgs):
            if msg.get("role") == "tutor":
                # Try to extract just the closing question from metadata to avoid confusing the evaluator
                tutor_question = msg.get("content", "").strip()
                meta_str = msg.get("metadata")
                if meta_str:
                    try:
                        meta_dict = json.loads(meta_str)
                        last_mdp_action = meta_dict.get("mdp_action", "")
                        gen_out = meta_dict.get("generator_output", {})
                        if gen_out and "pregunta_cierre" in gen_out and gen_out["pregunta_cierre"]:
                            tutor_question = gen_out["pregunta_cierre"].strip()
                    except json.JSONDecodeError:
                        pass
                break

        eval_def = get_prompt("tutor_evaluator")
        eval_prompt = eval_def.human_message_template.format(
            local_context=state["local_context"],
            pending_assignments=json.dumps(state["pending_assignments"], ensure_ascii=False),
            tutor_question=tutor_question,
            student_answer=student_message,
        )

        eval_cost = 0.0
        evaluation = None
        try:
            with get_openai_callback() as cb_eval:
                evaluation = self.evaluator_llm.invoke(
                    [SystemMessage(content=eval_def.system_message), HumanMessage(content=eval_prompt)]
                )
                eval_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb_eval)
        except Exception as e:
            logger.error(f"Error in Evaluator LLM: {e}", exc_info=True)
            raise

        status = evaluation.status
        obs_val = True if status == "Correct" else False if status == "Incorrect" else "Neutral"

        is_in_review = len(self.dialogue_stack) > 0
        is_remediation_locked = is_in_review and self.dialogue_stack[-1] == "REMEDIATION_LOCK"

        target_node = node_id
        if is_in_review and not is_remediation_locked:
            target_node = self.dialogue_stack[-1]
        elif is_remediation_locked and len(self.dialogue_stack) > 1:
            target_node = self.dialogue_stack[-2]

        if target_node not in [
            nid for nid, data in self.graph.state.items() if data.get("first_visited_turn", -1) != -1
        ]:
            # This is a hacky fallback, but we should just use current_turn_id for first_visited_turn
            pass

        first_visited = self.graph.state.get(target_node, {}).get("first_visited_turn", -1)
        if first_visited == -1:
            first_visited = state.get("current_turn_id", 0)

        current_timestamp = time.time() + state.get("time_offset_seconds", 0.0)

        if not is_remediation_locked:
            assistance_level = self.mdp.strategy_counter.get(
                "SCAFFOLDING_HINT", 0
            ) + self.mdp.strategy_counter.get("BOTTOM_OUT_HINT", 0)
            is_bottom_out = last_mdp_action == "BOTTOM_OUT_HINT"
            p_l = self.bkt.update(
                target_node,
                obs_val,
                current_timestamp=current_timestamp,
                is_review_mode=is_in_review,
                misconception_severity=evaluation.misconception_severity,
                assistance_level=assistance_level,
                is_bottom_out=is_bottom_out,
            )
            self.bkt.apply_forgetting(active_node_id=target_node, current_timestamp=current_timestamp)

            # Sync to Repository and State
            curr_state = self.graph.state.get(target_node, {})
            failures = state.get("consecutive_failures", {}).get(target_node, 0)
            if status == "Incorrect":
                failures += 1
            elif status == "Correct":
                failures = 0
            if "consecutive_failures" not in state:
                state["consecutive_failures"] = {}
            state["consecutive_failures"][target_node] = failures

            existing_fulfilled = curr_state.get("fulfilled_assignment_ids", [])
            new_fulfilled = list(set(existing_fulfilled + evaluation.fulfilled_assignment_ids))

            node_assignments = self.graph.nodes.get(target_node, {}).get("assignments", [])
            remaining_assignments = [a for a in node_assignments if a.get("id") not in new_fulfilled]
            has_unfulfilled = len(remaining_assignments) > 0

            curr_is_mastered = curr_state.get("is_mastered", 0)
            is_mastered = 1 if (p_l >= 0.85 and not has_unfulfilled) or curr_is_mastered == 1 else 0

            self.graph.commit_node_update(
                session_id=self.session_id,
                node_id=target_node,
                bkt_prob=p_l,
                first_visited_turn=first_visited,
                consecutive_failures=failures,
                fulfilled_assignment_ids=new_fulfilled,
                is_mastered=is_mastered,
                last_interacted_timestamp=self.bkt.last_interacted_timestamp.get(
                    target_node, current_timestamp
                ),
                has_been_mastered=1 if self.bkt.historical_mastery_ledger.get(target_node, False) else 0,
            )

            self._commit_decay_updates(current_timestamp=current_timestamp, exclude_node_id=target_node)

            # Sync LangGraph AgentState
            state["bkt_states"][target_node] = p_l

        telemetry = state.get("telemetry", {})
        telemetry["evaluator"] = {"prompt": eval_prompt, "response": evaluation.model_dump()}

        new_pending = state["pending_assignments"]
        if not is_in_review and len(evaluation.fulfilled_assignment_ids) > 0:
            new_pending = [a for a in new_pending if a.get("id") not in evaluation.fulfilled_assignment_ids]

        return {
            "evaluation": evaluation.model_dump(),
            "raw_evaluation": evaluation.model_dump_json(),
            "total_cost": state["total_cost"] + eval_cost,
            "telemetry": telemetry,
            "bkt_states": self.bkt.mastery_states,
            "pending_assignments": new_pending,
        }

    @traceable(run_type="chain", name="Node_MDPRouter")
    def _node_mdp_router(self, state: AgentState) -> dict:
        """
        Phase 1 of the Pipeline: Determines the next pedagogical action based on BKT states.

        Objective:
            To execute the DAGMasteryMDPPolicy. Resolves strategy (e.g., ADVANCE vs REVIEW_PAST_CONCEPT) and invokes the Planner LLM to build a pedagogical tactic.

        Caller: LangGraph engine (after _node_evaluator).
        Callees: `self.mdp.get_action()`, `self.planner_llm.invoke()`.

        Exact Input (state):
            {"node_id": "...", "bkt_states": {...}, "evaluation": {"status": "Incorrect", ...}, "dialogue_stack": [], ...}

        Exact Output (Returned dict):
            {
                "mdp_action": "SCAFFOLDING_HINT",
                "plan": {"analisis_estudiante": "...", "tactica_pedagogica": "...", ...},
                "decayed_concept": None
            }
        """
        is_onboarding = state["is_onboarding"]
        if not state["node_id"]:
            return {"mdp_action": "END", "plan": None}

        if is_onboarding:
            action = "GREETING"
            return {"mdp_action": action, "plan": None}

        is_in_review = len(self.dialogue_stack) > 0
        node_id = state["node_id"]
        consecutive_failures_dict = state.get("consecutive_failures", {})
        consecutive_failures = consecutive_failures_dict.get(node_id, 0)
        eval_status = state["evaluation"]["status"] if state["evaluation"] else "Neutral"

        is_remediation_locked = is_in_review and self.dialogue_stack[-1] == "REMEDIATION_LOCK"

        if is_remediation_locked:
            decayed_concept = self.dialogue_stack[-2] if len(self.dialogue_stack) > 1 else ""
            if eval_status != "Incorrect":
                self.dialogue_stack.pop()  # Pop lock
                if len(self.dialogue_stack) > 0:
                    self.dialogue_stack.pop()  # Pop the concept that triggered it
                consecutive_failures = 0
                action = self.mdp.get_action(self.bkt.get_mastery_prob(node_id), True, consecutive_failures)
                if isinstance(action, tuple):
                    action = action[0]
            else:
                return {
                    "mdp_action": "BOTTOM_OUT_HINT",
                    "is_remediation": True,
                    "decayed_concept": decayed_concept,
                }
        elif is_in_review:
            decayed_concept = self.dialogue_stack[-1]
            if eval_status == "Correct":
                self.dialogue_stack.pop()
                if decayed_concept == "REMEDIATION_LOCK" and len(self.dialogue_stack) > 0:
                    self.dialogue_stack.pop()
                consecutive_failures = 0
                action = self.mdp.get_action(self.bkt.get_mastery_prob(node_id), True, consecutive_failures)
                if isinstance(action, tuple):
                    action = action[0]
            else:
                self.dialogue_stack.append("REMEDIATION_LOCK")
                consecutive_failures += 1
                return {
                    "mdp_action": "BOTTOM_OUT_HINT",
                    "is_remediation": True,
                    "decayed_concept": decayed_concept,
                }
        else:
            if eval_status == "Incorrect":
                consecutive_failures += 1
            elif eval_status == "Correct":
                consecutive_failures = 0

            action_res = self.mdp.get_action(
                self.bkt.get_mastery_prob(node_id),
                True,
                consecutive_failures,
                bkt=self.bkt,
                active_node_id=node_id,
            )
            if isinstance(action_res, tuple) and action_res[0] == "REVIEW_PAST_CONCEPT":
                self.dialogue_stack.append(action_res[1])
                consecutive_failures_dict[node_id] = consecutive_failures
                return {
                    "mdp_action": "REVIEW_PAST_CONCEPT",
                    "decayed_concept": action_res[1],
                    "consecutive_failures": consecutive_failures_dict,
                }
            else:
                action = action_res[0] if isinstance(action_res, tuple) else action_res

        consecutive_failures_dict[node_id] = consecutive_failures

        all_assignments_done = len(state["pending_assignments"]) == 0
        if action == "ADVANCE" and not all_assignments_done:
            action = "FULFILL_ASSIGNMENT"
            target = state["pending_assignments"][0].get("text", "la tarea pendiente")
            action_directive = (
                f"DOMINIO CONCEPTUAL ALCANZADO. El estudiante comprende el tema, "
                f"pero el currículo exige la verbalización explícita de esta tarea: '{target}'.\n\n"
                f"TÁCTICA OBLIGATORIA:\n"
                f"1. Reconoce brevemente que el estudiante ha entendido la mecánica del concepto.\n"
                f"2. Plantea un 'reto final' directo y explícito que obligue al estudiante a generar EXACTAMENTE "
                f"la respuesta a la tarea pendiente.\n"
                f"3. PROHIBIDO usar Socratic Looping o Scaffolding. PROHIBIDO revelar la respuesta. "
                f"El estudiante debe articular la síntesis por sí mismo para dejar evidencia en el registro."
            )
        else:
            action_directive = ""

        if action == "ADVANCE":
            try:
                # Removed obsolete student_progress update
                rg = ReportGenerator()
                rg.generate_node_report(
                    self.session_id,
                    self.tau_id,
                    node_id,
                    state["local_context"],
                    state.get("active_node", {}).get("assignments", []),
                )
            except:  # noqa: E722
                pass

            next_node = self._get_active_node()
            if next_node:
                state["active_node"] = next_node
                state["node_id"] = next_node["id"]
                state["local_context"] = (
                    f"[NODO ACTIVO: {next_node.get('id', '')}]\n### Contexto Original Verbatim\n{next_node.get('local_context', '')}\n### Resumen Nodos Siguientes\n{next_node.get('next_nodes_context', '')}".strip()
                )
                node_keys = list(self.graph.nodes.keys())
                pointer = node_keys.index(next_node["id"]) + 1 if next_node["id"] in node_keys else 1  # noqa: F841
                fulfilled = self.graph.state.get(next_node["id"], {}).get("fulfilled_assignment_ids", [])
                state["pending_assignments"] = [
                    a for a in next_node.get("assignments", []) if a.get("id") not in fulfilled
                ]
                action_directive = "Felicita al estudiante por dominar el tema anterior. Introduce el nuevo tema usando el contexto provisto y haz una pregunta inicial sencilla para romper el hielo sobre este nuevo tema."
            else:
                action = "END"
                action_directive = "Felicita al estudiante por completar todas las lecciones."

        elif action == "SOCRATIC_QUESTION" and not action_directive:
            action_directive = "Pregunta al estudiante por qué un hecho histórico es cierto, forzándolo a conectar ideas. NO proveas la respuesta."
        elif action == "METACOGNITIVE_REFLECTION":
            action_directive = "Hazle una pregunta empática sobre qué parte le confunde."
        elif action == "DIRECT_CORRECTION":
            action_directive = "Provee instrucción directa y termina con una pregunta sencilla."
        elif action == "BOTTOM_OUT_HINT":
            action_directive = "Entrega la explicación final de forma natural e INMEDIATAMENTE hacer una pregunta muy simple y cerrada (Ej. Verdadero/Falso) para romper el hielo."
        elif action == "SCAFFOLDING_HINT":
            action_directive = "Pista estructurada (Scaffolding). Proporciona contexto histórico naturalmente y señala la pieza de información que falta deducir."
        elif not action_directive:
            action_directive = "Responde adecuadamente."

        plan_def = get_prompt("tutor_planner")
        planner_prompt = plan_def.human_message_template.format(
            action=action,
            consecutive_failures=consecutive_failures,
            action_directive=action_directive,
            local_context=state["local_context"],
            pending_assignments=json.dumps(state["pending_assignments"], ensure_ascii=False),
            history=state["chat_history"],
            student_message=state["student_message"],
            veredicto_inmutable=eval_status,
        )

        plan = None
        plan_cost = 0.0
        try:
            with get_openai_callback() as cb_plan:
                plan = self.planner_llm.invoke(
                    [SystemMessage(content=plan_def.system_message), HumanMessage(content=planner_prompt)]
                )
                plan_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb_plan)
        except Exception as e:
            logger.error(f"Error in Planner: {e}")

        telemetry = state.get("telemetry", {})
        telemetry["planner"] = {"prompt": planner_prompt, "response": plan.model_dump() if plan else {}}

        print("\n\n====== PLANNER PROMPT ======\n", planner_prompt)
        print(
            "\n\n====== PLANNER RESPONSE ======\n",
            json.dumps(plan.model_dump() if plan else {}, indent=2, ensure_ascii=False),
        )

        return {
            "mdp_action": action,
            "plan": plan.model_dump() if plan else None,
            "raw_plan": plan.model_dump_json() if plan else None,
            "total_cost": state["total_cost"] + plan_cost,
            "telemetry": telemetry,
            "consecutive_failures": consecutive_failures_dict,
        }

    @traceable(run_type="chain", name="Node_MainLesson")
    def _node_main_lesson(self, state: AgentState) -> dict:
        """
        Phase 2 (Path A): Generates natural language tutoring for active curriculum progression.

        Objective:
            To translate the structured pedagogical plan into conversational Spanish for the student.

        Expected Behavior:
            - Adjusts LLM temperature dynamically based on MDP action (0.4 for directive, 0.7 for Socratic).
            - Returns the final `tutor_message` string.
        """
        if state["mdp_action"] == "END":
            return {
                "tutor_message": "¡Felicidades! Has dominado todos los conceptos.",
                "total_cost": state["total_cost"],
            }

        if state["is_onboarding"]:
            return {
                "tutor_message": f"¡Hola! Bienvenido. Hoy aprenderemos sobre: '{state['active_node']['summary']}'. ¿Cómo te sientes?",
                "total_cost": state["total_cost"],
            }

        action = state["mdp_action"]
        gen_temp = 0.4 if action in ["DIRECT_CORRECTION", "SCAFFOLDING_HINT", "BOTTOM_OUT_HINT"] else 0.7
        generator_llm = ChatOpenAI(
            model=get_model_name("gpt-5.4-mini"),
            temperature=gen_temp,
            model_kwargs={"presence_penalty": 0.5 if gen_temp == 0.4 else 0.0},
        ).with_structured_output(GeneratorOutput)

        gen_def = get_prompt("generator_main_lesson")
        eval_s = state.get("evaluation")
        verdict = f"EVALUATION: {eval_s['status']}. REASON: {eval_s['reasoning']}" if eval_s else "N/A"

        prompt = gen_def.human_message_template.format(
            plan_json=json.dumps(state["plan"], indent=2),
            history=state["chat_history"],
            verdict_state=verdict,
        )

        gen_cost = 0.0
        try:
            with get_openai_callback() as cb:
                gen_output = generator_llm.invoke(
                    [SystemMessage(content=gen_def.system_message), HumanMessage(content=prompt)]
                )
                gen_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb)
        except Exception as e:
            logger.error(f"Gen Error: {e}")
            raise

        tmsg = gen_output.explicacion_publica.strip()
        if gen_output.pregunta_cierre:
            tmsg += "\n\n" + gen_output.pregunta_cierre.strip()

        telemetry = state.get("telemetry", {})
        telemetry["generator"] = {"prompt": prompt, "response": gen_output.model_dump()}

        print("\n\n====== GENERATOR PROMPT ======\n", prompt)
        print(
            "\n\n====== GENERATOR RESPONSE ======\n",
            json.dumps(gen_output.model_dump(), indent=2, ensure_ascii=False),
        )
        return {
            "tutor_message": tmsg,
            "total_cost": state["total_cost"] + gen_cost,
            "telemetry": telemetry,
            "generator_output": gen_output.model_dump(),
            "raw_generator_output": gen_output.model_dump_json(),
        }

    @traceable(run_type="chain", name="Node_PopUp")
    def _node_popup(self, state: AgentState) -> dict:
        """
        Phase 2 (Path B): Generates a spaced-repetition review question for a decayed concept.
        Called conditionally by the graph when mdp_action == "REVIEW_PAST_CONCEPT".
        """
        generator_llm = ChatOpenAI(
            model=get_model_name("gpt-5.4-mini"), temperature=0.7
        ).with_structured_output(GeneratorOutput)
        gen_def = get_prompt("generator_popup_review")

        concept = self.graph.nodes.get(state["decayed_concept"], {}).get("summary", state["decayed_concept"])
        prompt = gen_def.human_message_template.format(decayed_concept=concept, history=state["chat_history"])

        gen_cost = 0.0
        with get_openai_callback() as cb:
            gen_output = generator_llm.invoke(
                [SystemMessage(content=gen_def.system_message), HumanMessage(content=prompt)]
            )
            gen_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb)

        tmsg = gen_output.explicacion_publica.strip() + "\n\n" + gen_output.pregunta_cierre.strip()
        return {
            "tutor_message": tmsg,
            "total_cost": state["total_cost"] + gen_cost,
            "generator_output": gen_output.model_dump(),
            "raw_generator_output": gen_output.model_dump_json(),
        }

    @traceable(run_type="chain", name="Node_Remediation")
    def _node_remediation(self, state: AgentState) -> dict:
        """
        Phase 2 (Path C): Generates a bottom-out hint when a student fails a popup review.
        Called conditionally by the graph when is_remediation == True.
        """
        generator_llm = ChatOpenAI(
            model=get_model_name("gpt-5.4-mini"), temperature=0.4
        ).with_structured_output(GeneratorOutput)
        gen_def = get_prompt("generator_remediation_hint")

        concept = self.graph.nodes.get(state["decayed_concept"], {}).get("summary", state["decayed_concept"])
        prompt = gen_def.human_message_template.format(decayed_concept=concept, history=state["chat_history"])

        gen_cost = 0.0
        with get_openai_callback() as cb:
            gen_output = generator_llm.invoke(
                [SystemMessage(content=gen_def.system_message), HumanMessage(content=prompt)]
            )
            gen_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb)

        tmsg = gen_output.explicacion_publica.strip() + "\n\n" + gen_output.pregunta_cierre.strip()

        return {
            "tutor_message": tmsg,
            "total_cost": state["total_cost"] + gen_cost,
            "generator_output": gen_output.model_dump(),
            "raw_generator_output": gen_output.model_dump_json(),
        }

    @traceable(run_type="chain", name="Tutor_Turn")
    def process_student_message(
        self, student_message: str, student_metadata: dict = None, time_offset_seconds: float = 0.0
    ):
        """
        Main entry point for a tutor turn.

        Objective:
            To parse the frontend input, hydrate the O(1) state repository, calculate initial decay vectors, resolve contextual overrides (for review mode), and dispatch the initial state dictionary to the LangGraph pipeline.

        Caller: Streamlit UI (e.g., `src/ui/pages/2_Live_Chat.py`).
        Callees: `self.app.invoke(initial_state)` (LangGraph workflow).

        Args:
            student_message (str): The raw text input from the user.
            student_metadata (dict, optional): Dict containing arbitrary UI metadata (like simulation flags). Defaults to None.
            time_offset_seconds (float, optional): Virtual time injection for simulated aging. Defaults to 0.0.

        Returns:
            dict: The final result containing tutor_response, mastery_prob, mdp_action, eval_correct, and metadata.
        """
        if student_metadata is None:
            student_metadata = {}
        current_turn_id = self._save_chat(
            "student", student_message, student_metadata, cost=student_metadata.get("cost", 0.0)
        )

        self.graph.hydrate(self.session_id)

        self.bkt.last_interacted_timestamp = {
            nid: data.get("last_interacted_timestamp", 0.0)
            for nid, data in self.graph.state.items()
            if data.get("last_interacted_timestamp", 0.0) > 0.0
        }
        self.bkt.historical_mastery_ledger = {
            nid: bool(data.get("has_been_mastered", 0)) for nid, data in self.graph.state.items()
        }

        consecutive_failures_dict = {
            nid: data.get("consecutive_failures", 0) for nid, data in self.graph.state.items()
        }

        active_node = self._get_active_node()
        node_id = active_node["id"] if active_node else None

        if not node_id:
            logger.info("DAG is complete. Cutting flow.")
            return {
                "tutor_response": "El flujo de aprendizaje ha finalizado. ¡Felicidades por completar el currículo!",
                "mastery_prob": 1.0,
                "mdp_action": "END",
                "eval_correct": "Neutral",
                "metadata": {
                    "node_id": None,
                    "mastery_prob": 1.0,
                    "mdp_action": "END",
                    "eval_correct": "Neutral",
                },
            }

        is_onboarding = self._get_chat_count() <= 1
        history = self._get_chat_history()

        local_context = ""
        pending_assignments = []

        # --- Context Override for Review Mode ---
        # When dialogue_stack is non-empty, the student is responding to a popup/remediation
        # question about a DECAYED concept, NOT the current DAG active node.
        # The evaluator must use the reviewed concept's context for correct assessment.
        is_in_review = len(self.dialogue_stack) > 0
        effective_node_id = node_id  # For evaluation context
        if is_in_review and not is_onboarding:
            review_concept_id = self.dialogue_stack[-1]
            if review_concept_id == "REMEDIATION_LOCK" and len(self.dialogue_stack) > 1:
                review_concept_id = self.dialogue_stack[-2]
            # Look up the reviewed concept's DAG entry
            review_node = self.graph.nodes.get(review_concept_id)
            if review_node:
                effective_node_id = review_concept_id  # noqa: F841
                local_context = f"[NODO ACTIVO: {review_concept_id}]\n### Contexto Original Verbatim\n{review_node.get('local_context', '')}\n### Resumen Nodos Siguientes\n{review_node.get('next_nodes_context', '')}".strip()
                # During review, pending assignments are from the reviewed node
                fulfilled = self.graph.state.get(review_concept_id, {}).get("fulfilled_assignment_ids", [])
                pending_assignments = [
                    a for a in review_node.get("assignments", []) if a.get("id") not in fulfilled
                ]
                node_keys = list(self.graph.nodes.keys())
                pointer = node_keys.index(review_concept_id) + 1 if review_concept_id in node_keys else 1

        # Build context for the active node if NOT in review mode
        if not is_in_review and active_node:
            local_context = f"[NODO ACTIVO: {node_id}]\n### Contexto Original Verbatim\n{active_node.get('local_context', '')}\n### Resumen Nodos Siguientes\n{active_node.get('next_nodes_context', '')}".strip()
            node_keys = list(self.graph.nodes.keys())
            pointer = node_keys.index(node_id) + 1 if node_id in node_keys else 1  # noqa: F841
            fulfilled = self.graph.state.get(node_id, {}).get("fulfilled_assignment_ids", [])
            pending_assignments = [
                a for a in active_node.get("assignments", []) if a.get("id") not in fulfilled
            ]

        # Removed single consecutive_failures extraction as it's now handled as a dict.

        initial_state = {
            "chat_history": history,
            "active_node": active_node,
            "dialogue_stack": list(self.dialogue_stack),
            "bkt_states": {
                nid: self.graph.state.get(nid, {}).get("bkt_prob", 0.15) for nid in self.graph.nodes.keys()
            },
            "mdp_action": "",
            "decayed_concept": None,
            "evaluation": None,
            "plan": None,
            "generator_output": None,
            "student_message": student_message,
            "student_metadata": student_metadata,
            "is_onboarding": is_onboarding,
            "tutor_message": "",
            "total_cost": 0.0,
            "telemetry": {},
            "is_remediation": False,
            "local_context": local_context,
            "pending_assignments": pending_assignments,
            "consecutive_failures": consecutive_failures_dict,
            "node_id": node_id,
            "current_turn_id": current_turn_id,
            "time_offset_seconds": time_offset_seconds,
            "raw_evaluation": None,
            "raw_plan": None,
            "raw_generator_output": None,
        }

        final_state = self.app.invoke(initial_state)

        tutor_metadata = {
            "node_id": final_state.get("node_id"),
            "mastery_prob": self.bkt.get_mastery_prob(final_state.get("node_id"))
            if final_state.get("node_id")
            else 1.0,
            "mdp_action": final_state.get("mdp_action"),
            "consecutive_failures": final_state.get("consecutive_failures", {}).get(
                final_state.get("node_id"), 0
            ),
            "eval_correct": final_state.get("evaluation", {}).get("status")
            if final_state.get("evaluation")
            else "Neutral",
            "is_remediation": final_state.get("is_remediation", False),
            "telemetry": final_state.get("telemetry", {}),
            "bkt_states": self.bkt.mastery_states.copy(),
            "last_interacted_timestamp": self.bkt.last_interacted_timestamp.copy(),
            "evaluator_json": final_state.get("raw_evaluation"),
            "planner_json": final_state.get("raw_plan"),
            "generator_json": final_state.get("raw_generator_output"),
        }
        self._save_chat("tutor", final_state["tutor_message"], tutor_metadata, cost=final_state["total_cost"])

        # Overwrite student metadata for DB consistency on consecutive failures
        if final_state.get("evaluation"):
            student_metadata["node_id"] = node_id
            student_metadata["fulfilled_assignment_ids"] = final_state["evaluation"].get(
                "fulfilled_assignment_ids", []
            )
            student_metadata["consecutive_failures"] = final_state.get("consecutive_failures", {}).get(
                node_id, 0
            )
            self._update_last_student_metadata(student_metadata)

        return {
            "tutor_response": final_state["tutor_message"],
            "mastery_prob": tutor_metadata["mastery_prob"],
            "mdp_action": final_state["mdp_action"],
            "eval_correct": tutor_metadata["eval_correct"],
            "is_remediation": final_state.get("is_remediation", False),
            "metadata": tutor_metadata,
        }


if __name__ == "__main__":
    # Removed initial student_progress insertion
    orchestrator = Orchestrator("05-027", "student_1", "test_session_1")
    res = orchestrator.process_student_message("Hola, estoy listo para empezar la lección.")
    print("Tutor:", res["tutor_response"])
