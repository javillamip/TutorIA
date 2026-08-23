import os
import sys
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.mastery import MultiSkillBKT, DAGMasteryMDPPolicy

def test_bkt_increases_on_correct_sequence():
    """Test that mastery probability increases correctly with a sequence of correct answers."""
    bkt = MultiSkillBKT(p_prior=0.3, p_learn=0.1, p_guess=0.2, p_slip=0.1)
    
    node_id = "test_node"
    initial_p = bkt.get_mastery_prob(node_id)
    assert initial_p == 0.3
    
    # First correct answer
    p1 = bkt.update(node_id, True, 0.0, 0.0)
    assert p1 > initial_p
    
    # Second correct answer
    p2 = bkt.update(node_id, True, 0.0, 0.0)
    assert p2 > p1
    
    # Third correct answer
    p3 = bkt.update(node_id, True, 0.0, 0.0)
    assert p3 > p2

def test_bkt_decreases_on_incorrect_but_does_not_collapse():
    """Test that mastery probability decreases with incorrect answers but models 'slip' gracefully."""
    bkt = MultiSkillBKT(p_prior=0.8, p_learn=0.1, p_guess=0.2, p_slip=0.1)
    
    node_id = "test_node"
    # Student makes a mistake
    p1 = bkt.update(node_id, False, 0.0, 0.0)
    assert p1 < 0.8
    # But it shouldn't collapse to 0 instantly due to slip probability
    assert p1 > 0.0
    
    p2 = bkt.update(node_id, False, 0.0, 0.0)
    assert p2 < p1
    assert p2 > 0.0

def test_mdp_policy_actions():
    """Test that the MDP policy emits the correct action based on mastery thresholds and prereqs."""
    policy = DAGMasteryMDPPolicy(mastery_threshold=0.85)
    
    # Prereqs NOT mastered -> Must be blocked or return ADVANCE to prompt gating
    # Actually, if prereqs are not mastered, it returns "PREREQ_INTERVENTION"
    assert policy.get_action(0.9, are_prereqs_mastered=False)[0] == "PREREQ_INTERVENTION"
    
    # Low mastery -> Scaffolding Hint (Direct Teaching was removed)
    assert policy.get_action(0.3, are_prereqs_mastered=True)[0] == "SCAFFOLDING_HINT"
    
    # Medium mastery -> Socratic Question
    assert policy.get_action(0.6, are_prereqs_mastered=True)[0] == "SOCRATIC_QUESTION"
    assert policy.get_action(0.84, are_prereqs_mastered=True)[0] == "SOCRATIC_QUESTION"
    
    # High mastery -> Advance
    assert policy.get_action(0.85, are_prereqs_mastered=True)[0] == "ADVANCE"
    assert policy.get_action(0.99, are_prereqs_mastered=True)[0] == "ADVANCE"
