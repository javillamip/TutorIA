import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.database import db
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.agents.orchestrator import Orchestrator
from src.evaluation.sim_evaluator import SimulationEvaluator

import uuid

def run_actionability_audit(tau_id="05-027", turns=5):
    print(f"=== AUDIT: BEA 2025 Actionability (Turns: {turns}) ===")
    student_id = "audit_actionability_01"
    session_id = f"audit_session_{uuid.uuid4().hex[:8]}"
    # Legacy student_progress pointer was removed.
    # The progress is determined dynamically from the session_node_states
    # which starts naturally when the orchestrator is invoked.
    ess = EpistemicSimulatedStudent(archetype="Fact-Collector")
    orchestrator = Orchestrator(tau_id, student_id, session_id)
    evaluator = SimulationEvaluator()
    
    tutor_msg = "Empecemos la lección. Háblame de la burguesía."
    orchestrator._save_chat("tutor", tutor_msg)
    
    total_actionability = 0
    
    for turn in range(turns):
        chat_history = orchestrator._get_chat_history()
        
        ess_state = ess.interact(chat_history, tutor_msg)
        ess_msg = ess_state['response']
        
        print(f"--- Turn {turn+1} ---")
        print(f"ESS: {ess_msg}")
            
        ess_metadata = ess_state.copy()
        ess_metadata['archetype'] = ess.archetype
        orch_state = orchestrator.process_student_message(ess_msg, ess_metadata)
        tutor_msg = orch_state['tutor_response']
        print(f"Tutor: {tutor_msg}")
        
        # Evaluate Actionability
        metrics = evaluator.evaluate_tutor_turn(ess_msg, tutor_msg)
        actionability = metrics['actionability']
        print(f"  [BEA Actionability]: {actionability}")
        if actionability:
            total_actionability += 1

    print("\n=== AUDIT RESULTS ===")
    score = (total_actionability / turns) * 100
    print(f"Actionability Score: {score}% ({total_actionability}/{turns} turns)")
    if score < 80:
        print("WARNING: The tutor is generating too many 'Conversation Stoppers'. Needs prompt refinement.")
    else:
        print("SUCCESS: The tutor consistently provides clear next steps for the student.")

if __name__ == "__main__":
    run_actionability_audit()
