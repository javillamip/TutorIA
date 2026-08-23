import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation_final.final_experiment_runner import FinalExperimentRunner

def run_experiment():
    print("Starting Final Experiment (v4.0.0-NoDecay)")
    
    config = {
        "tau_id": "05-027",
        "variant": "A",
        "max_turns": 50,
        "conditions": [
            {
                "condition_type": "tutoria_full",
                "archetype": "average_student"
            },
            {
                "condition_type": "naive_llm",
                "archetype": "average_student"
            }
        ]
    }
    
    runner = FinalExperimentRunner(experiment_id="FINAL_EXP_NODECAY_V6", config=config)
    result = runner.run_all_conditions()
    
    print("\nExperiment Completed successfully!")
    for c in result["conditions"]:
        print(f"Condition: {c.get('condition_type')}")
        print(f"  NLG: {c.get('nlg')}")
        print(f"  Pre-test: {c.get('pre_test_score')}")
        print(f"  Post-test: {c.get('post_test_score')}")
        print(f"  Total Turns: {c.get('total_turns')}")
        print(f"  Cost: {c.get('total_cost')}")
        print("-----------------------------------")

if __name__ == "__main__":
    run_experiment()
