import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from copy import deepcopy

from src.agents.orchestrator import Orchestrator
from src.database import db


def main():
    # Initialize DB and clean up for deterministic run
    db.init_db()
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = 'real_trace_session'")
    c.execute("DELETE FROM student_progress WHERE student_id = 'real_trace_student'")

    # Insert dummy messages to bypass onboarding
    c.execute(
        """
        INSERT INTO chat_history (session_id, student_id, tau_id, role, content, metadata)
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        ("real_trace_session", "real_trace_student", "05-027", "student", "Initial hi", "{}"),
    )
    c.execute(
        """
        INSERT INTO chat_history (session_id, student_id, tau_id, role, content, metadata)
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        ("real_trace_session", "real_trace_student", "05-027", "tutor", "Welcome response", "{}"),
    )

    conn.commit()
    conn.close()

    docs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
    os.makedirs(docs_dir, exist_ok=True)
    log_file_path = os.path.join(docs_dir, "real_3_turn_trace.md")

    with open(log_file_path, "w", encoding="utf-8") as log_file:

        def log(msg):
            print(msg)
            log_file.write(msg + "\n")

        log("# Real 3-Turn Tutor Trace (Actual LLM Calls)\n")

        # Monkey patch class methods BEFORE initializing orchestrator so LangGraph binds the wrappers
        orig_node_evaluator = Orchestrator._node_evaluator

        def logged_evaluator(self, state):
            log("### `_node_evaluator`")
            # Deepcopy state to prevent modifications from hiding what the input was
            state_copy = deepcopy(state)
            # Remove objects that cannot be serialized
            if "bkt_states" in state_copy and callable(getattr(state_copy["bkt_states"], "copy", None)):
                pass  # dict is fine
            log(
                "**Exact Input (State):**\n```json\n"
                + json.dumps(state_copy, indent=2, default=str)
                + "\n```"
            )
            res = orig_node_evaluator(self, state)
            log(
                "**Exact Output (Returned Dict):**\n```json\n"
                + json.dumps(res, indent=2, default=str)
                + "\n```\n---"
            )
            return res

        Orchestrator._node_evaluator = logged_evaluator

        orig_node_mdp_router = Orchestrator._node_mdp_router

        def logged_mdp_router(self, state):
            log("### `_node_mdp_router`")
            state_copy = deepcopy(state)
            log(
                "**Exact Input (State):**\n```json\n"
                + json.dumps(state_copy, indent=2, default=str)
                + "\n```"
            )
            res = orig_node_mdp_router(self, state)
            log(
                "**Exact Output (Returned Dict):**\n```json\n"
                + json.dumps(res, indent=2, default=str)
                + "\n```\n---"
            )
            return res

        Orchestrator._node_mdp_router = logged_mdp_router

        orig_node_main_lesson = Orchestrator._node_main_lesson

        def logged_main_lesson(self, state):
            log("### `_node_main_lesson`")
            state_copy = deepcopy(state)
            log(
                "**Exact Input (State):**\n```json\n"
                + json.dumps(state_copy, indent=2, default=str)
                + "\n```"
            )
            res = orig_node_main_lesson(self, state)
            log(
                "**Exact Output (Returned Dict):**\n```json\n"
                + json.dumps(res, indent=2, default=str)
                + "\n```\n---"
            )
            return res

        Orchestrator._node_main_lesson = logged_main_lesson

        orch = Orchestrator(tau_id="05-027", student_id="real_trace_student", session_id="real_trace_session")

        turns = [
            "I think the bourgeoisie were part of the nobility who owned land.",
            "Oh, I see. They were merchants, artisans, and bankers who lived in the cities (burgos) and controlled trade and money.",
            "Ok, what happened after that?",
        ]

        for i, msg in enumerate(turns):
            log(f"## Turn {i + 1}\n**Student Message:** {msg}\n")
            log("### `process_student_message` (Entry)")
            res = orch.process_student_message(msg)
            log("### Final Output from Orchestrator (`process_student_message` return)")
            log("```json\n" + json.dumps(res, indent=2, default=str) + "\n```\n")


if __name__ == "__main__":
    main()
