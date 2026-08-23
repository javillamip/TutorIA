import os
import sys
import uuid

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.database import db
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.agents.orchestrator import Orchestrator

def run_curious_audit(tau_id="05-027", turns=10):
    print(f"=== AUDIT: Curious Explorer (Turns: {turns}) ===")
    student_id = "audit_curious_01"
    session_id = f"audit_session_{uuid.uuid4().hex[:8]}"
    
    # Init DB Progress (Legacy student_progress removed)
    
    ess = EpistemicSimulatedStudent(archetype="Curious Explorer")
    orchestrator = Orchestrator(tau_id, student_id, session_id)
    
    tutor_msg = "Hola, soy tu tutor. Hoy vamos a estudiar el origen y ascenso de la burguesía. ¿Qué te gustaría saber primero?"
    orchestrator._save_chat("tutor", tutor_msg)
    print(f"Tutor: {tutor_msg}")
    
    for turn in range(turns):
        chat_history = orchestrator._get_chat_history()
        
        ess_state = ess.interact(chat_history, tutor_msg)
        ess_msg = ess_state['response']
        
        print(f"\n--- Turn {turn+1} ---")
        print(f"ESS (Curious): {ess_msg}")
            
        ess_metadata = ess_state.copy()
        ess_metadata['archetype'] = ess.archetype
        orch_state = orchestrator.process_student_message(ess_msg, ess_metadata)
        tutor_msg = orch_state['tutor_response']
        print(f"Tutor (BKT: {orch_state['mastery_prob']:.2f}): {tutor_msg}")

    # Verify if it was recorded
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM chat_history WHERE session_id = ?", (session_id,))
    count = c.fetchone()[0]
    conn.close()
    
    print("\n=== AUDIT VERIFICATION ===")
    print(f"Session ID: {session_id}")
    print(f"Total messages recorded in DB: {count}")
    if count >= (turns * 2):
        print("SUCCESS: The conversation was perfectly recorded in the database!")
    else:
        print("ERROR: Conversation might not have been recorded properly.")

if __name__ == "__main__":
    run_curious_audit()
