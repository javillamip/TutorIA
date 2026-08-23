import math

class MultiSkillBKT:
    """
    Implements a Multi-Skill Bayesian Knowledge Tracing (BKT) engine where every node in the DAG has its own mastery probability variable P(L_{t,i}).
    Includes Personalized Clustered BKT (PC-BKT) parameters to model knowledge decay via continuous exponential time decay, and Ebbinghaus cognitive savings for relearning.

    Objective / Intention:
        To maintain a mathematically rigorous, dynamically updating probabilistic model of a student's cognitive state across multiple curriculum concepts.

    Mathematical Formulations:
        - BKT Posterior Update (Correct): P(L_t | obs=1) = [P(L_t) * (1 - P(S_eff))] / [P(L_t) * (1 - P(S_eff)) + (1 - P(L_t)) * P(G_eff)]
        - BKT Posterior Update (Incorrect): P(L_t | obs=0) = [P(L_t) * P(S_eff)] / [P(L_t) * P(S_eff) + (1 - P(L_t)) * (1 - P(G_eff))]
        - PC-BKT Decay: P(L_t) = max(P(L_{t_last}) * e^{-lambda * Delta_t}, P(L_0))

    Callers & Callees:
        - Called by: Orchestrator `_node_evaluator` (for updates) and `_node_mdp_router` (for action selection).
        - Calls: None (pure computational model).
    """
    def __init__(self, p_prior=0.3, p_learn=0.15, p_guess=0.3, p_slip=0.1, forget_rate=8.36, p_relearn=0.35):
        """
        Initializes the MultiSkillBKT engine.

        Args:
            p_prior (float): P(L0) Initial probability of mastery (default 0.3).
            p_learn (float): P(T) Probability of transitioning from unmastered to mastered on a single opportunity (default 0.15).
            p_guess (float): P(G) Probability of answering correctly despite not mastering the concept, capped at 0.3 (default 0.3).
            p_slip (float): P(S) Probability of answering incorrectly despite mastering the concept, capped at 0.1 (default 0.1).
            forget_rate (float): Lambda (λ) for exponential decay. Default 8.36 is calibrated so P(L)=0.85 decays to 0.60 in ~1 hour.
            p_relearn (float): Accelerated learning rate (cognitive savings) for historically mastered concepts (default 0.35).

        Expected Behavior:
            Creates empty state dictionaries for tracking nodes dynamically.
        """
        # Bound parameters to ensure stability
        self.p_t = p_learn
        self.p_g = min(p_guess, 0.3)
        self.p_s = min(p_slip, 0.1)
        self.p_prior = p_prior
        self.forget_rate = forget_rate
        self.p_relearn = p_relearn
        
        # Dictionary tracking P(L_t) for each node ID
        self.mastery_states = {}
        # Tracks the last UNIX timestamp a node was interacted with
        self.last_interacted_timestamp = {}
        # Tracks if a node has historically ever crossed the 0.85 mastery threshold
        self.historical_mastery_ledger = {}

    def get_mastery_prob(self, node_id: str):
        """
        Retrieves the current probability of mastery P(L_t) for a specific node.

        Objective:
            Fetch the current state, initializing it to P(L0) if the node hasn't been tracked yet.

        Args:
            node_id (str): The unique identifier of the DAG node.

        Returns:
            float: The current probability of mastery for the node.
        """
        if node_id not in self.mastery_states:
            self.mastery_states[node_id] = self.p_prior
            return self.mastery_states[node_id]
            
        return self.mastery_states[node_id]

    def update(self, node_id: str, observation, current_timestamp: float, is_review_mode: bool = False, misconception_severity: str = "Low", assistance_level: int = 0, is_bottom_out: bool = False):
        """
        Updates the latent mastery state based on an evaluation observation.

        Objective:
            Apply the Bayesian posterior update rule to adjust P(L_t), taking into account dynamic scaffolding assistance levels and historical cognitive savings.

        Args:
            node_id (str): The DAG node to update.
            observation (bool | str): True (Correct), False (Incorrect), or "Neutral".
            current_timestamp (float): The current UNIX timestamp.
            is_review_mode (bool, optional): Whether the update is happening during a popup review. Defaults to False.
            misconception_severity (str, optional): Not actively used in math, reserved for future heuristic scaling. Defaults to "Low".
            assistance_level (int, optional): The level of scaffolding provided to the student prior to this observation. Defaults to 0.
            is_bottom_out (bool, optional): Whether the observation was a result of a bottom-out hint. Defaults to False.

        Returns:
            float: The newly updated probability of mastery.

        Expected Behavior:
            - If `is_bottom_out` is True and observation is True, observation is coerced to "Neutral" (no learning from purely reading an answer).
            - If observation is "Neutral", the state is frozen (no update) to prevent penalizing.
            - Guesses and slips scale dynamically with `assistance_level`.
            - Incorrect observations result in P(T) = 0.0 (contingent transition).
        """
        if is_bottom_out and observation is True:
            observation = "Neutral" # Scaffolded bypass
            
        if observation == "Neutral":
            # Completely halt Bayesian update and transition on Neutral/Scaffolded
            # Return exact prior to prevent penalizing the student for forgetting
            self.last_interacted_timestamp[node_id] = current_timestamp
            return self.mastery_states.get(node_id, self.p_prior)
            
        current_p_l = self.get_mastery_prob(node_id)
        
        # Contextual Scaffolding Safeguard: Suspend guess penalty for minor hints during review
        if is_review_mode and assistance_level <= 1:
            effective_p_g = self.p_g
        else:
            # Dynamically scale guess rate based on Assistance Model, capped at 0.4
            effective_p_g = min(self.p_g + (assistance_level * 0.033), 0.4)
        
        # Dynamically compress slip rate for catastrophic failure
        effective_p_s_failure = max(self.p_s - (assistance_level * 0.03), 0.01)
        
        # Ebbinghaus Cognitive Savings: Use higher transition rate if relearning
        is_relearning = self.historical_mastery_ledger.get(node_id, False) and current_p_l < 0.85
        p_t_obs = self.p_relearn if is_relearning else self.p_t
            
        if observation is True:
            numerator = current_p_l * (1 - effective_p_s_failure)
            denominator = numerator + ((1 - current_p_l) * effective_p_g)
            p_l_given_obs = numerator / denominator if denominator > 0 else 0
        else:
            # Symmetrical Application: Use effective parameters universally across both branches
            numerator = current_p_l * effective_p_s_failure
            denominator = numerator + ((1 - current_p_l) * (1 - effective_p_g))
            p_l_given_obs = numerator / denominator if denominator > 0 else 0
            p_t_obs = 0.0 # Contingent transition on failure (prevents inflation)

        self.mastery_states[node_id] = p_l_given_obs + ((1 - p_l_given_obs) * p_t_obs)
        self.last_interacted_timestamp[node_id] = current_timestamp
        
        if self.mastery_states[node_id] >= 0.85:
            self.historical_mastery_ledger[node_id] = True
            
        return self.mastery_states[node_id]

    def apply_forgetting(self, active_node_id: str, current_timestamp: float):
        """
        Applies PC-BKT continuous exponential time decay to all tracked nodes except the active one.

        Objective:
            To operationalize the Ebbinghaus forgetting curve, reducing the mastery probability of unpracticed concepts over time.

        Args:
            active_node_id (str): The ID of the currently active DAG node (which is exempt from decay during its active session).
            current_timestamp (float): The current UNIX timestamp to calculate elapsed Delta t.

        Mathematical Formulation:
            P(L_t) = max(P(L_{t_last}) * e^{-lambda * Delta_t}, P(L_0))
            Where Delta_t is expressed in days.
            
        Expected Behavior:
            Iterates through all nodes in the timestamp ledger. Updates their P(L) in `self.mastery_states` applying the decay, floored at `p_prior`.
        """
        for node in list(self.last_interacted_timestamp.keys()):
            if node != active_node_id:
                current_p_l = self.mastery_states.get(node, self.p_prior)
                delta_days = (current_timestamp - self.last_interacted_timestamp[node]) / 86400.0
                new_p_l = current_p_l * math.exp(-self.forget_rate * delta_days)
                self.mastery_states[node] = max(new_p_l, self.p_prior)
                self.last_interacted_timestamp[node] = current_timestamp


class DAGMasteryMDPPolicy:
    """
    A Markov Decision Process (MDP) Policy that dictates pedagogical strategy based on the student's BKT state, DAG prerequisite status, and consecutive failures.

    Objective:
        To act as the decision-making brain of the TutorIA orchestrator, mapping state to discrete pedagogical actions.

    Callers & Callees:
        - Called by: Orchestrator `_node_mdp_router`.
        - Calls: `MultiSkillBKT.check_decayed_concepts` to scan for spaced repetition opportunities.
    """
    def __init__(self, mastery_threshold=0.85, recovery_threshold=0.60):
        """
        Initializes the MDP Policy.

        Args:
            mastery_threshold (float): The P(L) threshold required to trigger an 'ADVANCE' action (default 0.85).
            recovery_threshold (float): The P(L) threshold below which a node triggers a 'REVIEW_PAST_CONCEPT' action (default 0.60).
            
        Expected Behavior:
            Initializes the strategy rotation counter for SOCRATIC_QUESTION and SCAFFOLDING_HINT to prevent pedagogical monotony.
        """
        self.mastery_threshold = mastery_threshold
        self.recovery_threshold = recovery_threshold
        # Keep track of how many times a strategy has been used sequentially for the current node
        self.strategy_counter = {"SCAFFOLDING_HINT": 0, "SOCRATIC_QUESTION": 0}

    def check_decayed_concepts(self, bkt: MultiSkillBKT, active_node_id: str = None):
        """
        Checks if any previously mastered concept needs review, executing a topological triage scan.

        Objective:
            To find the oldest forgotten foundational concept that has decayed below the recovery threshold.

        Args:
            bkt (MultiSkillBKT): The current student BKT state model.
            active_node_id (str, optional): The node currently being worked on, which should be excluded from review. Defaults to None.

        Returns:
            str | None: The node ID of the most critical decayed concept, or None if no concepts require review.

        Expected Behavior:
            Scans all nodes (excluding active_node_id). Filters those with P(L) < recovery_threshold.
            Sorts the resulting list by `last_interacted_timestamp` ASCENDING (oldest untouched concept first) to prioritize the most neglected concept.
        """
        decayed_nodes = []
        for node_id in bkt.last_interacted_timestamp.keys():
            if active_node_id and node_id == active_node_id:
                continue
            
            prob = bkt.get_mastery_prob(node_id)
            if prob < self.recovery_threshold:
                decayed_nodes.append(node_id)
                
        if not decayed_nodes:
            return None
            
        # Sort by last_interacted_timestamp ASCENDING (oldest untouched concept first)
        decayed_nodes.sort(key=lambda nid: bkt.last_interacted_timestamp.get(nid, float('inf')))
        return decayed_nodes[0]

    def get_action(self, current_p_l: float, are_prereqs_mastered: bool, consecutive_failures: int = 0, bkt: MultiSkillBKT = None, active_node_id: str = None):
        """
        Determines the optimal pedagogical action based on the MDP state space.

        Objective:
            To execute the prioritized pedagogical policy: Review > Prerequisite remediation > Advance > Bottom-out hint > Socratic questioning / Scaffolding.

        Args:
            current_p_l (float): The current mastery probability of the active node.
            are_prereqs_mastered (bool): Whether all DAG prerequisites for the active node are met.
            consecutive_failures (int, optional): The current streak of incorrect student answers. Defaults to 0.
            bkt (MultiSkillBKT, optional): The student BKT model (used for checking decayed concepts and hysteresis). Defaults to None.
            active_node_id (str, optional): The currently active node. Defaults to None.

        Returns:
            tuple: (action_name (str), target_node (str | None)).
                   Example: ("REVIEW_PAST_CONCEPT", "Feudal_Origins_01") or ("ADVANCE", None)

        Expected Behavior:
            - Priority 1: Trigger popup review if any past node decayed below 0.60.
            - Priority 2: Prerequisite intervention if prereqs aren't met.
            - Priority 3: Advance if P(L) >= threshold. (Threshold drops to 0.80 if historically mastered to prevent oscillation loops).
            - Priority 4: Bottom out hint if >= 3 failures.
            - Priority 5: Socratic Question if P(L) >= 0.50 (escalates to METACOGNITIVE_REFLECTION every 3rd use).
            - Priority 6: Scaffolding Hint if P(L) < 0.50 (escalates to DIRECT_CORRECTION every 3rd use).
        """
        if bkt:
            decayed_node = self.check_decayed_concepts(bkt, active_node_id=active_node_id)
            if decayed_node:
                return "REVIEW_PAST_CONCEPT", decayed_node

        if not are_prereqs_mastered:
            return "PREREQ_INTERVENTION", None

        is_historically_mastered = False
        if bkt:
            is_historically_mastered = bkt.historical_mastery_ledger.get(active_node_id, False)
        effective_threshold = 0.80 if is_historically_mastered else self.mastery_threshold

        if current_p_l >= effective_threshold:
            self.strategy_counter = {"SCAFFOLDING_HINT": 0, "SOCRATIC_QUESTION": 0}
            return "ADVANCE", None
            
        if consecutive_failures >= 3:
            return "BOTTOM_OUT_HINT", None
            
        if current_p_l >= 0.50:
            self.strategy_counter["SOCRATIC_QUESTION"] += 1
            if self.strategy_counter["SOCRATIC_QUESTION"] > 2:
                self.strategy_counter["SOCRATIC_QUESTION"] = 0
                return "METACOGNITIVE_REFLECTION", None
            return "SOCRATIC_QUESTION", None
        else:
            self.strategy_counter["SCAFFOLDING_HINT"] += 1
            if self.strategy_counter["SCAFFOLDING_HINT"] > 2:
                self.strategy_counter["SCAFFOLDING_HINT"] = 0
                return "DIRECT_CORRECTION", None
            return "SCAFFOLDING_HINT", None
