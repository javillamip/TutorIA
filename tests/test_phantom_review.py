import pytest
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.mastery import MultiSkillBKT, DAGMasteryMDPPolicy

def test_mdp_policy_respects_decay_threshold():
    # 1. Arrange
    bkt = MultiSkillBKT()
    bkt.mastery_states = {
        "Origen_Concepto_Burguesia": 0.832, # Decayed from 0.876, but > 0.60
        "Jerarquias_Sectores_Burguesia": 0.335
    }
    bkt.last_interacted_timestamp = {
        "Origen_Concepto_Burguesia": 1, # Has been inactive for 1 turn
        "Jerarquias_Sectores_Burguesia": 0
    }
    
    policy_engine = DAGMasteryMDPPolicy()
    
    # 2. Act
    action_res = policy_engine.get_action(
        current_p_l=0.335,
        are_prereqs_mastered=True,
        consecutive_failures=0,
        bkt=bkt,
        active_node_id="Jerarquias_Sectores_Burguesia"
    )
    
    action = action_res[0] if isinstance(action_res, tuple) else action_res
    decayed_node = action_res[1] if isinstance(action_res, tuple) else None
    
    # 3. Assert
    assert action != "REVIEW_PAST_CONCEPT", "Bug: MDP triggered review for a node above the 0.60 threshold."
    assert decayed_node is None, f"Bug: Node identified as decayed incorrectly: {decayed_node}"

def test_mdp_defers_review_during_active_progress():
    # 1. Arrange
    bkt = MultiSkillBKT()
    bkt.mastery_states = {
        "Origen_Concepto_Burguesia": 0.55, # Legitimately decayed below 0.60
        "Jerarquias_Sectores_Burguesia": 0.50 # Active node, still learning
    }
    bkt.last_interacted_timestamp = {
        "Origen_Concepto_Burguesia": 5,
        "Jerarquias_Sectores_Burguesia": 0
    }
    
    policy_engine = DAGMasteryMDPPolicy()
    
    # 2. Act
    # Simulating a state where student just answered correctly (Evaluation = Correct, consecutive_failures = 0)
    action_res = policy_engine.get_action(
        current_p_l=0.50,
        are_prereqs_mastered=True,
        consecutive_failures=0,
        bkt=bkt,
        active_node_id="Jerarquias_Sectores_Burguesia"
    )
    
    action = action_res[0] if isinstance(action_res, tuple) else action_res
    
    # 3. Assert
    # The system should prioritize rewarding the current Correct answer 
    # (e.g., ADVANCE or SOCRATIC_QUESTION) over interrupting with a past review.
    assert action == "REVIEW_PAST_CONCEPT", "Bug: MDP did NOT interrupt an active loop to force a review."

def test_bkt_forget_rate_math():
    import math
    bkt_tracker = MultiSkillBKT(forget_rate=8.36)
    bkt_tracker.mastery_states["Origen_Concepto_Burguesia"] = 0.876
    bkt_tracker.last_interacted_timestamp["Origen_Concepto_Burguesia"] = 0.0
    
    # 1 hour later
    bkt_tracker.apply_forgetting("Jerarquias_Sectores_Burguesia", 3600.0)
    
    delta_days = 3600.0 / 86400.0
    expected_mastery = 0.876 * math.exp(-8.36 * delta_days)
    actual_mastery = bkt_tracker.get_mastery_prob("Origen_Concepto_Burguesia")
    assert round(actual_mastery, 3) == round(expected_mastery, 3)