import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation_final.final_experiment_runner import FinalExperimentRunner
from src.database import db

def test_run():
    print("Testing FinalExperimentRunner with 5 turns...")
    
    config = {
        "tau_id": "05-027",
        "variant": "A",
        "max_turns": 5,
        "conditions": [
            {
                "condition_type": "tutoria_full",
                "archetype": "average_student"
            }
        ]
    }
    
    runner = FinalExperimentRunner(experiment_id="TEST_5TURN_123", config=config)
    result = runner.run_all_conditions()
    
    cond_id = result["conditions"][0]["condition_id"]
    turns = db.get_experiment_turns(cond_id)
    
    print(f"Total turns logged: {len(turns)}")
    
    print("\n--- Testing JSON Tracing ---")
    for t in turns:
        print(f"Turn {t['turn_number']}:")
        print(f"  evaluator_json present: {bool(t['evaluator_json'])}")
        print(f"  planner_json present: {bool(t['planner_json'])}")
        print(f"  generator_json present: {bool(t['generator_json'])}")
        print(f"  BKT P(L): {t['bkt_probability']:.4f}")

    print("\n--- Testing Rubric Tracing ---")
    rubric_scores = db.get_experiment_rubric_scores(cond_id)
    print(f"Total rubric scores logged: {len(rubric_scores)}")
    for r in rubric_scores:
        print(f"Turn {r['turn_number']}: Score={r['overall_score']}, Accuracy={r['accuracy']}, Progress={r['progress']}")

if __name__ == "__main__":
    test_run()
