import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.database import db
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.agents.orchestrator import Orchestrator
from src.evaluation.sim_evaluator import SimulationEvaluator

def run_exam(student, tau_id, variant="A", is_post_test=False, session_history=""):
    evaluator = SimulationEvaluator()
    exam_records = db.get_tau_exams_with_keys(tau_id, variant)
    total_score = 0
    max_score = len(exam_records)
    
    print(f"\n{'=== POST-TEST ===' if is_post_test else '=== PRE-TEST ==='}")
    
    for r in exam_records:
        question = r['question']
        official_key = r['answer']
        
        # ESS Takes the exam
        student_answer = student.take_exam(question, provide_history_context=is_post_test, chat_history=session_history)
        
        # Evaluator scores the answer
        score = evaluator.score_answer(question, student_answer, official_key)
        total_score += score
        
        print(f"Q: {question}")
        print(f"ESS Ans: {student_answer}")
        print(f"Score: {score}/1.0\n")
        
    final_grade = (total_score / max_score) * 5.0
    print(f"Final Grade: {final_grade:.2f}/5.0")
    return final_grade

import uuid

def run_simulation(tau_id="05-027", variant="A"):
    student_id = "sim_student_fact_collector"
    session_id = f"sim_session_{uuid.uuid4().hex[:8]}"
    
    print("Iniciando Experimento de Simulación: LPE (Learning Path Efficiency)")
    
    # 1. Instantiate Epistemic ESS
    ess = EpistemicSimulatedStudent(archetype="Fact-Collector")
    
    # 2. PRE-TEST (Tabula Rasa)
    pre_test_score = run_exam(ess, tau_id, variant, is_post_test=False)
    
    # 3. INTERVENTION (Friction-in-design)
    print("\n=== INTERVENCIÓN (TUTORÍA BKT+MDP) ===")
    
    # Init DB Progress (Legacy student_progress removed)
    
    orchestrator = Orchestrator(tau_id, student_id, session_id)
    evaluator = SimulationEvaluator()
    
    # Seed the interaction by having the student initiate
    ess_msg = "Hola."
    print(f"--- Turno 1 ---")
    print(f"ESS ({ess.archetype}): {ess_msg}")
    
    # Tutor Orchestrator responds (Triggers Dynamic Onboarding)
    orch_state = orchestrator.process_student_message(ess_msg)
    tutor_msg = orch_state['tutor_response']
    print(f"Tutor (BKT: {orch_state['mastery_prob']:.2f} | MDP: {orch_state['mdp_action']}): {tutor_msg}\n")
    
    # Simulate 4 more turns of interaction
    for turn in range(4):
        print(f"--- Turno {turn+2} ---")
        chat_history = orchestrator._get_chat_history()
        
        # ESS generates response
        ess_state = ess.interact(chat_history, tutor_msg)
        ess_msg = ess_state['response']
        print(f"ESS ({ess.archetype}): {ess_msg}")
        if ess_state.get('leaked_concepts_pruned'):
            print(f"  [Refiner] Pruned Leakage: {ess_state['leaked_concepts_pruned']}")
        if ess_state.get('new_concepts_learned'):
            print(f"  [KG] Unlocked Concepts: {ess_state['new_concepts_learned']}")
            
        # Add archetype to metadata
        ess_metadata = ess_state.copy()
        ess_metadata['archetype'] = ess.archetype
        
        # Tutor Orchestrator responds
        orch_state = orchestrator.process_student_message(ess_msg, ess_metadata)
        tutor_msg = orch_state['tutor_response']
        print(f"Tutor (BKT: {orch_state['mastery_prob']:.2f} | MDP: {orch_state['mdp_action']}): {tutor_msg}")
        
        # BEA 2025 Evaluation of Tutor
        bea_metrics = evaluator.evaluate_tutor_turn(ess_msg, tutor_msg)
        print(f"  [BEA 2025] Mistake ID: {bea_metrics['mistake_identification']} | Actionability: {bea_metrics['actionability']}\n")

    # 4. POST-TEST
    full_history = orchestrator._get_chat_history(limit=50)
    post_test_score = run_exam(ess, tau_id, variant, is_post_test=True, session_history=full_history)
    
    # 5. METRICS
    lpe = post_test_score - pre_test_score
    print("\n=== REPORTE FINAL DE INVESTIGACIÓN ===")
    print(f"Pre-Test Score: {pre_test_score:.2f}/5.0")
    print(f"Post-Test Score: {post_test_score:.2f}/5.0")
    print(f"Learning Path Efficiency (LPE): +{lpe:.2f}")

if __name__ == "__main__":
    run_simulation()
