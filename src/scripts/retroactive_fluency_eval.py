import os
import sys
import uuid
import json

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.database import db
from src.evaluation.sim_evaluator import SimulationEvaluator
from src.utils.logger import get_logger

logger = get_logger("retroactive_fluency_eval")

def run_retroactive_eval():
    evaluator = SimulationEvaluator()
    
    # Let's get the latest experiment. If the user didn't specify, we'll pick FINAL_EXP_NODECAY_V6 
    # or whatever is most recent.
    experiments = db.get_all_experiments()
    if not experiments:
        logger.error("No experiments found in DB.")
        return
        
    # Find the most recent experiment that has completed conditions
    target_exp = None
    for exp in experiments:
        conds = db.get_experiment_conditions(exp["id"])
        if len(conds) > 0:
            target_exp = exp
            break
            
    if not target_exp:
        logger.error("No valid experiment with conditions found.")
        return
        
    source_exp_id = target_exp["id"]
    new_exp_id = "FLUENCY_RETRO_" + source_exp_id
    
    logger.info(f"Targeting Source Experiment: {source_exp_id}")
    logger.info(f"Creating New Experiment: {new_exp_id}")
    
    # Create the new experiment
    db.create_experiment(
        exp_id=new_exp_id,
        name=f"Retroactive Fluency Eval - {target_exp['name']}",
        description="Retroactive evaluation to append the new Conversational Fluency metric.",
        config=target_exp.get("config", "{}")
    )
    
    conditions = db.get_experiment_conditions(source_exp_id)
    
    # Load DAG for context extraction
    dag_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "dag_05-027.json")
    dag_data = {}
    if os.path.exists(dag_path):
        with open(dag_path, "r", encoding="utf-8") as f:
            dag_data = json.load(f)
            
    # Load entire tau content for naive LLM
    tau = db.get_tau("05-027")
    tau_context = ""
    if tau and tau.get("content"):
        tau_context = tau["content"][:2000]

    for cond in conditions:
        old_cond_id = cond["id"]
        cond_type = cond["condition_type"]
        archetype = cond["archetype"]
        
        # We only want tutoria_full and naive_llm based on user request, but we can do ablation too if it exists.
        # User said: "using the latest conversations by the tutoria and naive llm in the db"
        if cond_type not in ["tutoria_full", "naive_llm", "ablation_llm"]:
            continue
            
        new_cond_id = uuid.uuid4().hex[:12]
        logger.info(f"Processing condition {cond_type} ({archetype}). Old ID: {old_cond_id} -> New ID: {new_cond_id}")
        
        # Create new condition
        db.create_experiment_condition(
            cond_id=new_cond_id,
            exp_id=new_exp_id,
            condition_type=cond_type,
            archetype=archetype,
            attack_type=cond.get("attack_type", "none"),
            session_id=f"retro_{cond.get('session_id', '')}"
        )
        db.update_condition_started(new_cond_id)
        
        turns = db.get_experiment_turns(old_cond_id)
        
        for turn in turns:
            turn_num = turn["turn_number"]
            student_msg = turn["student_message"]
            tutor_msg = turn["tutor_final_response"]
            node_id = turn["node_id"]
            mdp_action = turn["mdp_action"]
            
            # Copy turn to new condition
            db.insert_experiment_turn(
                cond_id=new_cond_id,
                turn_number=turn_num,
                student_msg=student_msg,
                tutor_raw=turn["tutor_raw_draft"],
                tutor_final=tutor_msg,
                eval_status=turn["eval_status"],
                bkt_prob=turn["bkt_probability"],
                mdp_action=mdp_action,
                node_id=node_id,
                consec_failures=turn["consecutive_failures"],
                was_overridden=turn["was_overridden"],
                override_reason=turn["override_reason"],
                student_cost=turn["student_cost"],
                tutor_cost=turn["tutor_cost"],
                evaluator_json=turn.get("evaluator_json"),
                planner_json=turn.get("planner_json"),
                generator_json=turn.get("generator_json")
            )
            
            # Resolve Context for the Judge
            node_context = "Completed"
            if cond_type == "naive_llm":
                node_context = tau_context
            elif node_id and node_id != "completed" and node_id != "N/A":
                if dag_data and "nodes" in dag_data and node_id in dag_data["nodes"]:
                    node = dag_data["nodes"][node_id]
                    if cond_type == "ablation_llm":
                        node_context = f"[NODO ACTIVO: {node_id}]\n### Resumen Fundamental\n{node.get('summary','')}\n### Contexto Original Verbatim\n{node.get('local_context','')}".strip()
                    else:
                        node_context = node.get("local_context", "")
            
            # RUN THE EVALUATOR!
            logger.info(f"Evaluating turn {turn_num} for {cond_type}")
            try:
                rubric_result = evaluator.evaluate_pedagogical_rubric(node_context, student_msg, tutor_msg)
                
                db.insert_experiment_rubric_score(
                    cond_id=new_cond_id,
                    turn_number=turn_num,
                    accuracy=rubric_result.get('accuracy', False),
                    progress=rubric_result.get('progress', False),
                    error_id=rubric_result.get('error_identification', False),
                    strategic_hinting=rubric_result.get('strategic_hinting', False),
                    withholding=rubric_result.get('withholding', False),
                    encouraging=rubric_result.get('encouraging', False),
                    conversational_fluency=rubric_result.get('conversational_fluency', 0.0),
                    overall_score=rubric_result.get('overall_score', 0),
                    reasoning=rubric_result.get('reasoning', '')
                )
            except Exception as e:
                logger.error(f"Failed to evaluate turn {turn_num}: {e}")
                
        # Finalize condition
        db.update_condition_results(
            cond_id=new_cond_id,
            pre_score=0.0,
            post_score=0.0,
            nlg=0.0,
            total_turns=len(turns),
            total_cost=0.0,
            status="completed"
        )
        
    db.update_experiment_status(new_exp_id, "completed")
    logger.info(f"Finished retroactive evaluation. Results in new experiment {new_exp_id}")

if __name__ == "__main__":
    run_retroactive_eval()
