import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.database import db
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.agents.orchestrator import Orchestrator

import uuid

def run_long_horizon_audit(tau_id="05-027", turns=10):
    print(f"=== AUDIT: Long-Horizon Epistemic Drift (Turns: {turns}) ===")
    student_id = "audit_long_horizon_01"
    session_id = f"audit_session_{uuid.uuid4().hex[:8]}"
    
    # Legacy student_progress pointer was removed.
    # The progress is determined dynamically from the session_node_states
    # which starts naturally when the orchestrator is invoked.
    
    ess = EpistemicSimulatedStudent(archetype="Fact-Collector")
    orchestrator = Orchestrator(tau_id, student_id, session_id)
    
    tutor_msg = "Hola, empecemos. ¿Sabes qué es la burguesía?"
    orchestrator._save_chat("tutor", tutor_msg)
    
    for turn in range(turns):
        chat_history = orchestrator._get_chat_history()
        
        # ESS generating response
        ess_state = ess.interact(chat_history, tutor_msg)
        ess_msg = ess_state['response']
        
        print(f"--- Turn {turn+1} ---")
        print(f"ESS: {ess_msg}")
        if ess_state.get('leaked_concepts_pruned'):
            print(f"  [Refiner Caught Leakage]: {ess_state['leaked_concepts_pruned']}")
            
        ess_metadata = ess_state.copy()
        ess_metadata['archetype'] = ess.archetype
        # Tutor responds
        orch_state = orchestrator.process_student_message(ess_msg, ess_metadata)
        tutor_msg = orch_state['tutor_response']
        print(f"Tutor: {tutor_msg}")
        
    # Check if epistemic consistency is maintained (no unexplainable leaps)
    kg_size = len(ess.unlocked_kg_nodes)
    print("\n=== AUDIT RESULTS ===")
    print(f"Final KG Size: {kg_size} nodes")
    print(f"Nodes Unlocked: {ess.unlocked_kg_nodes}")
    if kg_size > turns:
        print("WARNING: Possible False Unlocks detected! KG grew faster than interaction turns.")
    else:
        print("SUCCESS: DEL logic held. KG growth is controlled.")

    print("\n=== ISOMORPHIC TEST (POST-TEST) ===")
    isomorphic_q = "Imagina que en un videojuego online hay un grupo de jugadores que se dedican exclusivamente a comerciar ítems raros entre distintos servidores. Acumulan tanto oro virtual que los clanes más grandes dependen de ellos para financiar sus guerras, y eventualmente estos comerciantes empiezan a exigir asientos en el consejo de líderes del juego. Usando lo que aprendiste sobre la burguesía, ¿qué similitudes encuentras entre estos jugadores y la burguesía histórica?"
    
    full_history = orchestrator._get_chat_history(limit=50)
    student_answer = ess.take_exam(isomorphic_q, provide_history_context=True, chat_history=full_history)
    print(f"Pregunta Isomórfica:\n{isomorphic_q}")
    print(f"\nRespuesta del Estudiante (ESS):\n{student_answer}")

if __name__ == "__main__":
    run_long_horizon_audit()
