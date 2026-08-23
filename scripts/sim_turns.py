import sys
import os
import io
import logging

# Set up project path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import Orchestrator
from src.database.db import get_connection

def setup_logging():
    # Capture all logs from root and specific loggers
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    
    # We want to capture orchestrator and database logs
    for logger_name in ["src.agents.orchestrator", "database"]:
        l = logging.getLogger(logger_name)
        l.setLevel(logging.DEBUG)
        l.addHandler(handler)
        l.propagate = False # Prevent duplicate logging to root if not needed
        
    return log_capture, handler

def main():
    log_capture, handler = setup_logging()
    
    # Ensure some initial state
    conn = get_connection()
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO student_progress (student_id, tau_id, progress_pointer) VALUES ('sim_student_1', '05-027', 1)")
    conn.commit()
    conn.close()

    orchestrator = Orchestrator("05-027", "sim_student_1", "sim_session_doc_01")
    
    turns = [
        "Hola, quiero empezar a estudiar sobre la Revolución Francesa.",
        "Creo que la burguesía era parte de la nobleza que tenía tierras y por eso se rebelaron.",
        "Ah, entonces eran comerciantes de las ciudades que tenían poder económico pero no poder político ni privilegios."
    ]

    doc_content = "# Simulation Run: 3 Turns with Orchestrator and DB Traces\n\n"
    
    for i, msg in enumerate(turns):
        doc_content += f"## Turn {i+1}\n\n"
        doc_content += f"**Student Input:**\n> {msg}\n\n"
        
        # Clear log capture buffer for this turn
        log_capture.truncate(0)
        log_capture.seek(0)
        
        print(f"Running turn {i+1}...")
        res = orchestrator.process_student_message(msg)
        
        doc_content += f"**Tutor Output:**\n{res['tutor_response']}\n\n"
        doc_content += f"**Action / State:**\n- Action: {res['mdp_action']}\n- Evaluation: {res.get('eval_correct', 'N/A')}\n- Mastery Prob: {res.get('mastery_prob', 0.0):.2f}\n\n"
        
        doc_content += "### 🔍 Internal Execution Logs & DB Traces\n```text\n"
        doc_content += log_capture.getvalue()
        doc_content += "```\n\n---\n\n"

    # Save to docs
    docs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "simulation_turns_and_db_logs.md")
    with open(docs_path, "w", encoding="utf-8") as f:
        f.write(doc_content)
        
    print(f"Document created successfully at: {docs_path}")

if __name__ == "__main__":
    main()
