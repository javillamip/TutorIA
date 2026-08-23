import pytest
import os
import sys
import math

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.mastery import MultiSkillBKT

class TestMultiSkillBKT:
    
    def setup_method(self):
        """Initialize a fresh BKT instance for each test."""
        # Using default BKT parameters: p_prior=0.15, p_learn=0.1, p_guess=0.3, p_slip=0.1
        self.bkt = MultiSkillBKT()
        self.node_id = "Test_Node"

    def test_asymptotic_wheel_spinning_convergence(self):
        """
        Verify that 20 consecutive failures strictly decreases P(L_t) 
        to near 0.0 and stays below P(T), proving no non-contingent inflation.
        """
        p_l_history = [self.bkt.get_mastery_prob(self.node_id)]
        
        for _ in range(20):
            new_p_l = self.bkt.update(
                node_id=self.node_id, 
                observation=False, 
                current_timestamp=0.0,
                misconception_severity="None", 
                assistance_level=0, 
                is_bottom_out=False
            )
            p_l_history.append(new_p_l)
            
        # Assert monotonically decreasing
        for i in range(1, len(p_l_history)):
            assert p_l_history[i] < p_l_history[i-1], f"P(L) increased or stalled at step {i}: {p_l_history[i]} >= {p_l_history[i-1]}"
            
        # Assert limit as t->20 is near 0.0 (and definitely below p_learn = 0.1)
        p_l_20 = p_l_history[-1]
        assert p_l_20 < 0.05, f"P(L_20) did not converge near 0: {p_l_20}"
        assert p_l_20 < self.bkt.p_t, f"P(L_20) {p_l_20} is not less than P(T) {self.bkt.p_t}. Non-contingent inflation bug present!"

    def test_scaffolded_success_discount(self):
        """
        Verify that P(L_{success|assist=3}) < P(L_{success|assist=0}), 
        proving the dynamic guess rate mathematically discounts heavily scaffolded correct answers.
        """
        # Test A: Unassisted success
        bkt_A = MultiSkillBKT()
        p_A = bkt_A.update(
            node_id=self.node_id,
            observation=True,
            current_timestamp=0.0,
            misconception_severity="None",
            assistance_level=0,
            is_bottom_out=False
        )
        
        # Test B: Scaffolded success
        bkt_B = MultiSkillBKT()
        p_B = bkt_B.update(
            node_id=self.node_id,
            observation=True,
            current_timestamp=0.0,
            misconception_severity="None",
            assistance_level=3,
            is_bottom_out=False
        )
        
        assert p_B < p_A, f"Scaffolded success (P={p_B}) did not discount the unassisted success (P={p_A})."

    def test_catastrophic_failure_baseline(self):
        """
        Verify that P(L_{failure|assist=3}) <= P(L_{failure|assist=0}), 
        proving that a failure after heavy scaffolding leverages a harsher Bayesian penalty.
        """
        # Test Unassisted failure
        bkt_unassisted = MultiSkillBKT()
        p_unassisted = bkt_unassisted.update(
            node_id=self.node_id,
            observation=False,
            current_timestamp=0.0,
            misconception_severity="None",
            assistance_level=0,
            is_bottom_out=False
        )
        
        # Test Scaffolded failure (Catastrophic)
        bkt_scaffolded = MultiSkillBKT()
        p_prior = bkt_scaffolded.get_mastery_prob(self.node_id)
        p_scaffolded = bkt_scaffolded.update(
            node_id=self.node_id,
            observation=False,
            current_timestamp=0.0,
            misconception_severity="None",
            assistance_level=3,
            is_bottom_out=False
        )
        
        # Must strictly decrease from prior
        assert p_scaffolded < p_prior, f"Catastrophic failure did not decrease mastery from prior: {p_scaffolded} >= {p_prior}"
        
        # Must penalize EQUAL OR MORE than an unassisted failure (i.e. posterior must be lower)
        assert p_scaffolded <= p_unassisted, f"Catastrophic failure ({p_scaffolded}) was less penalizing than unassisted failure ({p_unassisted})."

    def test_neutral_identity_mapping(self):
        """
        Verify that a bottom-out hint followed by a correct answer bypasses the Bayesian update 
        and returns the exact prior state.
        """
        # Force the mastery state to exactly 0.50
        self.bkt.mastery_states[self.node_id] = 0.50
        
        # Submit update with bottom-out hint and Correct (True)
        p_neutral = self.bkt.update(
            node_id=self.node_id,
            observation=True,
            current_timestamp=0.0,
            misconception_severity="None",
            assistance_level=3,
            is_bottom_out=True
        )
        
        assert p_neutral == 0.50, f"Neutral identity mapping failed. Expected 0.50, got {p_neutral}"

    def test_bounded_math_floor_decay(self):
        """
        Verify that apply_forgetting decays probabilities but strictly bounds them at p_prior.
        """
        self.bkt.last_interacted_timestamp["Node_A"] = 0.0
        self.bkt.last_interacted_timestamp["Node_B"] = 0.0
        self.bkt.mastery_states["Node_A"] = 0.80
        self.bkt.mastery_states["Node_B"] = 0.16 # Very close to prior (0.15)
        
        self.bkt.apply_forgetting(active_node_id="Node_C", current_timestamp=86400.0) # 1 day later
        
        assert self.bkt.mastery_states["Node_A"] == max(0.80 * math.exp(-self.bkt.forget_rate * 1.0), self.bkt.p_prior)
        assert self.bkt.mastery_states["Node_B"] == self.bkt.p_prior, "Decay breached the psychometric math floor!"
        
    def test_topological_triage_sort(self):
        """
        Verify that the MDP checks decayed concepts by filtering P(L) < 0.60 
        and strictly sorting by first_visited_turn ASCENDING.
        """
        from src.models.mastery import DAGMasteryMDPPolicy
        mdp = DAGMasteryMDPPolicy(recovery_threshold=0.60)
        
        self.bkt.last_interacted_timestamp = {
            "Old_Node": 1000.0,
            "Mid_Node": 2000.0,
            "New_Node": 3000.0
        }
        
        # Old Node is decayed
        self.bkt.mastery_states["Old_Node"] = 0.40
        # Mid Node is decayed
        self.bkt.mastery_states["Mid_Node"] = 0.35
        # New Node is NOT decayed
        self.bkt.mastery_states["New_Node"] = 0.90
        
        # It should return "Old_Node" because it has the smallest visited_turn
        decayed = mdp.check_decayed_concepts(self.bkt, active_node_id="Active_Node")
        assert decayed == "Old_Node", f"Triage scan sorted incorrectly! Expected Old_Node, got {decayed}"
        
        # Now make Mid Node the only decayed one
        self.bkt.mastery_states["Old_Node"] = 0.80
        decayed = mdp.check_decayed_concepts(self.bkt, active_node_id="Active_Node")
        assert decayed == "Mid_Node", "Triage scan failed to pick the only decayed node."
