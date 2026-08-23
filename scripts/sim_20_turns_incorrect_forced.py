import os
import uuid
import json
from src.database.db import init_db, get_connection
from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
import logging
from io import StringIO

def main():
    log_capture = StringIO()
    db_handler = logging.StreamHandler(log_capture)
    db_handler.setLevel(logging.DEBUG)
    db_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logging.getLogger('database').addHandler(db_handler)
    logging.getLogger('src.agents.orchestrator').addHandler(db_handler)
    
    init_db()
    conn = get_connection()
    c = conn.cursor()
    session_id = f"sim_session_incorrect_{uuid.uuid4().hex[:8]}"
    student_id = "sim_student_inc"
    c.execute("INSERT OR IGNORE INTO student_progress (student_id, tau_id, progress_pointer) VALUES (?, '05-027', 1)", (student_id,))
    conn.commit()
    conn.close()

    orchestrator = Orchestrator("05-027", student_id, session_id)
    student = EpistemicSimulatedStudent(archetype="Struggling-Novice")
    
    with open("src/database/dag_05-027.json", "r", encoding="utf-8") as f:
        dag_data = json.load(f)
    tau_full_text = "\n".join([n.get("local_context", "") for n in dag_data.get("nodes", {}).values()])

    doc_content = f"# Simulation Run: 20 Turns with Forced Incorrect Responses\n\n"
    
    current_student_msg = "Hola, me interesa mucho este tema, ¿por dónde empezamos?"
    current_tutor_msg = ""
    
    for i in range(25):
        doc_content += f"## Turn {i+1}\n\n"
        
        if i == 14: # Turn 15: Force an incorrect response when some nodes have decayed
            current_student_msg = "No sé, creo que el feudalismo y la burguesía eran lo mismo porque ambos eran dueños de la tierra y esclavizaban a los campesinos."
        elif i == 15: # Turn 16: Answer incorrectly to the popup question
            current_student_msg = "No me acuerdo de la verdad, creo que los burgueses eran soldados del rey."
        elif i == 16: # Turn 17: Answer correctly
            current_student_msg = "Ah, ya, habitante de la ciudad o del burgo."
            
        doc_content += f"**Student Input:**\n> {current_student_msg}\n\n"
        
        log_capture.truncate(0)
        log_capture.seek(0)
        
        print(f"Running turn {i+1}...")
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
            visited_turn = orchestrator.bkt.visited_turns.get(node_id, -1)
            failures = orchestrator.graph.state.get(node_id, {}).get("consecutive_failures", 0)
            doc_content += f"- {node_id}: P(L) = {prob:.4f} | First Visited: {visited_turn} | Failures: {failures}\n"
            
        doc_content += "\n### 🔍 Internal Execution Logs & DB Traces\n```text\n"
        doc_content += log_capture.getvalue()
        doc_content += "```\n\n---\n\n"
        
        if res["mdp_action"] == "END":
            print("DAG Completed. Breaking.")
            break
            
        if i not in [14, 15, 16]:
            print(f"Generating student response for turn {i+1}...")
            student_res = student.interact(tau_full_text, current_tutor_msg)
            current_student_msg = student_res['response']

    docs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", f"simulation_incorrect_{session_id}.md")
    with open(docs_path, "w", encoding="utf-8") as f:
        f.write(doc_content)
        
    print(f"Document created successfully at: {docs_path}")

if __name__ == "__main__":
    main()
