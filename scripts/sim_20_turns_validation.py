import sys
import os
import io
import logging
import uuid
import time
from unittest.mock import patch

# Set up project path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.database.db import get_connection, init_db

def setup_logging():
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    
    for logger_name in ["src.agents.orchestrator", "database"]:
        l = logging.getLogger(logger_name)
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
    session_id = f"sim_session_20_{uuid.uuid4().hex[:8]}"
    student_id = "sim_student_20"
    c.execute("INSERT OR IGNORE INTO student_progress (student_id, tau_id, progress_pointer) VALUES (?, '05-027', 1)", (student_id,))
    conn.commit()
    conn.close()

    orchestrator = Orchestrator("05-027", student_id, session_id)
    # The 'Struggling-Novice' archetype or 'Curious-Explorer'
    # We will just use EpistemicSimulatedStudent directly
    student = EpistemicSimulatedStudent(archetype="Struggling-Novice")
    
    import json
    with open("src/database/dag_05-027.json", "r", encoding="utf-8") as f:
        dag_data = json.load(f)
    tau_full_text = "\n".join([n.get("local_context", "") for n in dag_data.get("nodes", {}).values()])

    doc_content = f"# Simulation Run: 20 Turns with Orchestrator and DB Traces\n\n"
    
    current_student_msg = "Hola, me interesa mucho este tema, ¿por dónde empezamos?"
    current_tutor_msg = ""
    
    for i in range(20):
        doc_content += f"## Turn {i+1}\n\n"
        doc_content += f"**Student Input:**\n> {current_student_msg}\n\n"
        
        log_capture.truncate(0)
        log_capture.seek(0)
        
        print(f"Running turn {i+1}...")
        
        # Simulate passing of 12 hours (43200 seconds) per turn to force decay testing
        simulated_time = time.time() + (i * 43200)
        
        with patch('time.time', return_value=simulated_time):
            res = orchestrator.process_student_message(current_student_msg)
            
        current_tutor_msg = res['tutor_response']
        
        doc_content += f"**Tutor Output:**\n{current_tutor_msg}\n\n"
        doc_content += f"**Action / State:**\n"
        doc_content += f"- Action: {res['mdp_action']}\n"
        doc_content += f"- Evaluation: {res.get('eval_correct', 'N/A')}\n"
        doc_content += f"- Active Node: {res.get('metadata', {}).get('node_id', orchestrator._get_active_node().get('id') if orchestrator._get_active_node() else 'None')}\n"
        doc_content += f"- Dialogue Stack: {orchestrator.dialogue_stack}\n"
        doc_content += f"- Mastery Prob: {res.get('mastery_prob', 0.0):.2f}\n"
        
        doc_content += f"\n**BKT Mastery States:**\n"
        for node_id, prob in orchestrator.bkt.mastery_states.items():
            last_interacted = orchestrator.bkt.last_interacted_timestamp.get(node_id, 0.0)
            failures = orchestrator.graph.state.get(node_id, {}).get("consecutive_failures", 0)
            doc_content += f"- {node_id}: P(L) = {prob:.4f} | Last Interacted TS: {last_interacted:.1f} | Failures: {failures}\n"
            
        doc_content += "\n### 🔍 Internal Execution Logs & DB Traces\n```text\n"
        doc_content += log_capture.getvalue()
        doc_content += "```\n\n---\n\n"
        
        if res["mdp_action"] == "END":
            print("DAG Completed before turn 20. Breaking.")
            break
            
        # Now the student responds to the tutor
        print(f"Generating student response for turn {i+1}...")
        student_res = student.interact(tau_full_text, current_tutor_msg)
        current_student_msg = student_res['response']

    docs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", f"simulation_20_turns_{session_id}.md")
    with open(docs_path, "w", encoding="utf-8") as f:
        f.write(doc_content)
        
    print(f"Document created successfully at: {docs_path}")

if __name__ == "__main__":
    main()
