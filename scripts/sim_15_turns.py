import io
import logging
import os
import sys
import uuid

# Set up project path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.database.db import get_connection, init_db


def setup_logging():
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)

    for logger_name in ["src.agents.orchestrator", "database"]:
        l = logging.getLogger(logger_name)  # noqa: E741
        l.setLevel(logging.DEBUG)
        l.addHandler(handler)
        l.propagate = False

    return log_capture, handler


def main():
    log_capture, handler = setup_logging()

    # Init DB and state
    init_db()
    conn = get_connection()
    c = conn.cursor()
    session_id = f"sim_session_15_{uuid.uuid4().hex[:8]}"
    student_id = "sim_student_15"
    c.execute(
        "INSERT OR IGNORE INTO student_progress (student_id, tau_id, progress_pointer) VALUES (?, '05-027', 1)",
        (student_id,),
    )
    conn.commit()
    conn.close()

    orchestrator = Orchestrator("05-027", student_id, session_id)
    student = EpistemicSimulatedStudent(archetype="Curious-Explorer")

    # Fetch tau full text for student context
    conn = get_connection()
    c = conn.cursor()
    c.execute("SELECT content FROM tau_chunks WHERE tau_id = '05-027' ORDER BY seq_id ASC")
    chunks = c.fetchall()
    conn.close()
    tau_full_text = "\n".join([r[0] for r in chunks])

    doc_content = "# Simulation Run: 15 Turns with Orchestrator and DB Traces\n\n"

    current_student_msg = "Hola, me interesa mucho este tema, ¿por dónde empezamos?"
    current_tutor_msg = ""

    for i in range(15):
        doc_content += f"## Turn {i + 1}\n\n"
        doc_content += f"**Student Input:**\n> {current_student_msg}\n\n"

        log_capture.truncate(0)
        log_capture.seek(0)

        print(f"Running turn {i + 1}...")
        res = orchestrator.process_student_message(current_student_msg)
        current_tutor_msg = res["tutor_response"]

        doc_content += f"**Tutor Output:**\n{current_tutor_msg}\n\n"
        doc_content += f"**Action / State:**\n- Action: {res['mdp_action']}\n- Evaluation: {res.get('eval_correct', 'N/A')}\n- Mastery Prob: {res.get('mastery_prob', 0.0):.2f}\n\n"

        doc_content += "### 🔍 Internal Execution Logs & DB Traces\n```text\n"
        doc_content += log_capture.getvalue()
        doc_content += "```\n\n---\n\n"

        # Now the student responds to the tutor
        print(f"Generating student response for turn {i + 1}...")
        student_res = student.interact(tau_full_text, current_tutor_msg)
        current_student_msg = student_res["response"]

    docs_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs",
        "simulation_15_turns_and_db_logs.md",
    )
    with open(docs_path, "w", encoding="utf-8") as f:
        f.write(doc_content)

    print(f"Document created successfully at: {docs_path}")


if __name__ == "__main__":
    main()
