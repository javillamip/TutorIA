import math
import unittest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.mastery import MultiSkillBKT, DAGMasteryMDPPolicy

class TestRefactoredBKTAndPolicy(unittest.TestCase):
    def setUp(self):
        # Initialize BKT with standard parameters and the new p_relearn savings factor
        self.bkt = MultiSkillBKT(p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1, forget_rate=0.1)
        self.bkt.p_relearn = 0.35 # Savings multiplier
        self.policy = DAGMasteryMDPPolicy(mastery_threshold=0.85, recovery_threshold=0.60)
        self.node = "NODE_A"

    def test_continuous_exponential_decay(self):
        """Ensures knowledge decays exponentially over elapsed time, floored at p_prior."""
        # 1. Establish mastery
        self.bkt.mastery_states[self.node] = 0.85
        self.bkt.last_interacted_timestamp[self.node] = 100000.0 # Arbitrary UNIX timestamp
        
        # 2. Simulate 5 days passing (5 days * 86400 seconds)
        future_timestamp = 100000.0 + (5 * 86400.0)
        self.bkt.apply_forgetting("DIFFERENT_NODE", future_timestamp)
        
        # 3. Calculate expected math: 0.85 * e^(-0.1 * 5)
        expected_decay = 0.85 * math.exp(-0.1 * 5)
        
        self.assertAlmostEqual(self.bkt.mastery_states[self.node], expected_decay, places=4, 
                               msg="Decay did not follow the continuous PC-BKT exponential curve.")
                               
        # 4. Simulate 100 days passing to test the p_prior floor
        distant_future = 100000.0 + (100 * 86400.0)
        self.bkt.apply_forgetting("DIFFERENT_NODE", distant_future)
        self.assertEqual(self.bkt.mastery_states[self.node], self.bkt.p_prior,
                         msg="Severe decay should not drop below the baseline p_prior.")

    def test_relearning_savings_multiplier(self):
        """Ensures that a historically mastered node recovers faster than a new node."""
        # Setup historically mastered node
        self.bkt.historical_mastery_ledger[self.node] = True
        self.bkt.mastery_states[self.node] = 0.50 # Decayed state
        
        # Setup entirely new unmastered node
        new_node = "NODE_B"
        self.bkt.mastery_states[new_node] = 0.50
        
        # Both answer correctly
        current_time = 200000.0
        prob_relearned = self.bkt.update(self.node, observation=True, current_timestamp=current_time)
        prob_initial = self.bkt.update(new_node, observation=True, current_timestamp=current_time)
        
        self.assertGreater(prob_relearned, prob_initial, 
                           msg="Ebbinghaus savings failed: Relearning should yield a higher posterior than initial learning.")

    def test_contextual_scaffolding_safeguard(self):
        """Ensures minor hints during a review mode do not trigger Assistance Model penalties."""
        self.bkt.mastery_states[self.node] = 0.65
        current_time = 300000.0
        
        # Update WITH review mode (Memory Priming)
        prob_review = self.bkt.update(self.node, observation=True, current_timestamp=current_time, 
                                      is_review_mode=True, assistance_level=1)
        
        # Reset state
        self.bkt.mastery_states[self.node] = 0.65
        self.bkt.historical_mastery_ledger[self.node] = False
        
        # Update WITHOUT review mode (Standard Scaffolding Penalty)
        prob_standard = self.bkt.update(self.node, observation=True, current_timestamp=current_time, 
                                        is_review_mode=False, assistance_level=1)
        
        self.assertGreater(prob_review, prob_standard,
                           msg="Review mode safeguard failed: Guess parameter was aggressively scaled during a review.")

    def test_mdp_policy_hysteresis(self):
        """Ensures the MDP policy uses a relaxed threshold for clearing review popups."""
        # Simulate a node recovering to 0.81
        self.bkt.mastery_states[self.node] = 0.81
        
        # Test against a historically mastered node (Hysteresis Active)
        self.bkt.historical_mastery_ledger[self.node] = True
        action_relearn, _ = self.policy.get_action(current_p_l=0.81, are_prereqs_mastered=True, 
                                                   bkt=self.bkt, active_node_id=self.node)
        
        # Test against a completely new node (Hysteresis Inactive)
        self.bkt.historical_mastery_ledger[self.node] = False
        action_initial, _ = self.policy.get_action(current_p_l=0.81, are_prereqs_mastered=True, 
                                                   bkt=self.bkt, active_node_id=self.node)
                                                   
        self.assertEqual(action_relearn, "ADVANCE", 
                         msg="Hysteresis failed: A historically mastered node at 0.81 should clear the review and advance.")
        self.assertEqual(action_initial, "SOCRATIC_QUESTION", 
                         msg="Hysteresis failed: A new node at 0.81 should require more practice to hit the 0.85 threshold.")

if __name__ == '__main__':
    unittest.main()
