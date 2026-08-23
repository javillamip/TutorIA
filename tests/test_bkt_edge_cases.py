import pytest
from src.models.mastery import MultiSkillBKT, DAGMasteryMDPPolicy

def test_asymptotic_convergence_wheel_spinning():
    """Test 1: Asymptotic Convergence of Wheel-Spinning"""
    bkt = MultiSkillBKT(p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1)
    bkt.mastery_states["test_node"] = 0.3
    
    current_p = 0.3
    for _ in range(20):
        current_p = bkt.update("test_node", False, 0.0, 0.0, assistance_level=0)
        
    assert current_p < 0.15, "P(L_20) should be strictly less than P(T)=0.15"
    assert current_p < 0.05, "P(L_20) should asymptotically approach 0"
    
def test_scaffolded_success_discount():
    """Test 2: The Scaffolded Success Discount"""
    # Unassisted
    bkt_a = MultiSkillBKT(p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1)
    bkt_a.mastery_states["test_node"] = 0.3
    p_unassisted = bkt_a.update("test_node", True, 0.0, assistance_level=0)
    
    # Assisted
    bkt_b = MultiSkillBKT(p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1)
    bkt_b.mastery_states["test_node"] = 0.3
    p_assisted = bkt_b.update("test_node", True, 0.0, assistance_level=1)
    
    assert p_assisted < p_unassisted, "Assisted success must yield a lower posterior than unassisted"
    
def test_catastrophic_failure_edge_case():
    """Test 3: The 'Catastrophic Failure' Edge Case"""
    bkt_unassisted = MultiSkillBKT(p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1)
    bkt_unassisted.mastery_states["test_node"] = 0.3
    p_fail_unassisted = bkt_unassisted.update("test_node", False, 0.0, assistance_level=0)
    
    bkt_assisted = MultiSkillBKT(p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1)
    bkt_assisted.mastery_states["test_node"] = 0.3
    p_fail_assisted = bkt_assisted.update("test_node", False, 0.0, assistance_level=3)
    
    assert p_fail_assisted < p_fail_unassisted, "Failing an assisted question should incur a harsher penalty"

def test_bottom_out_identity_mapping():
    """Test 4: The Bottom-Out Identity Mapping (Neutral Bypass)"""
    bkt = MultiSkillBKT()
    bkt.mastery_states["test_node"] = 0.50
    bkt.last_interacted_timestamp["test_node"] = 5 # arbitrary past turn tracker
    
    p_new = bkt.update("test_node", True, 0.0, 0.0, is_bottom_out=True)
    
    assert p_new == pytest.approx(0.50), "Bypass should return exact prior"
    assert bkt.last_interacted_timestamp["test_node"] == 0, "Turn tracker should be reset even on bypass"

def test_lazy_evaluation_markovian_forgetting():
    """Test 5: Lazy Evaluation of Markovian Forgetting"""
    bkt = MultiSkillBKT(forget_rate=0.05)
    bkt.mastery_states["test_node"] = 0.80
    bkt.last_interacted_timestamp["test_node"] = 0
    
    import math
    for i in range(3):
        bkt.apply_forgetting("other_node", float((i+1)*86400.0))
        
    p_decayed = bkt.get_mastery_prob("test_node")
    expected = max(0.80 * math.exp(-0.05 * 3.0), bkt.p_prior)
    
    assert p_decayed == pytest.approx(expected), "Lazy evaluation math must match exponential decay"
    assert bkt.last_interacted_timestamp["test_node"] == 3*86400.0, "Turn tracker must be updated"

def test_safety_threshold_recovery():
    """Test 6: Safety-Threshold Recovery (CMDP Integration)"""
    bkt = MultiSkillBKT(forget_rate=0.05)
    mdp = DAGMasteryMDPPolicy(mastery_threshold=0.85, recovery_threshold=0.60)
    
    bkt.mastery_states["test_node"] = 0.85 # Mastered
    bkt.last_interacted_timestamp["test_node"] = 0
    
    for i in range(7):
        bkt.apply_forgetting("active_node", float((i+1)*86400.0))
        
    decayed_node = mdp.check_decayed_concepts(bkt, "active_node")
    assert decayed_node == "test_node", "MDP Policy must identify decayed concept"
    
    action, node = mdp.get_action(0.2, True, 1, bkt=bkt, active_node_id="active_node")
    assert action == "REVIEW_PAST_CONCEPT"
    assert node == "test_node"
