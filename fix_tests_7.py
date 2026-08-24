import os
import re

# 1. Fix mastery.py logic error in apply_forgetting
f_mastery = "src/models/mastery.py"
if os.path.exists(f_mastery):
    with open(f_mastery) as f:
        c = f.read()
    # Find apply_forgetting and update last_interacted_timestamp
    c = c.replace(
        "self.mastery_states[node] = max(new_p_l, self.p_prior)",
        "self.mastery_states[node] = max(new_p_l, self.p_prior)\n                self.last_interacted_timestamp[node] = current_timestamp",
    )
    with open(f_mastery, "w") as f:
        f.write(c)

# 2. Fix test_phantom_review.py
f1 = "tests/test_phantom_review.py"
if os.path.exists(f1):
    with open(f1) as f:
        c1 = f.read()
    # Fix test_bkt_forget_rate_math
    replacement = """def test_bkt_forget_rate_math():
    import math
    bkt_tracker = MultiSkillBKT(forget_rate=8.36)
    bkt_tracker.mastery_states["Origen_Concepto_Burguesia"] = 0.876
    bkt_tracker.last_interacted_timestamp["Origen_Concepto_Burguesia"] = 0.0
    
    # 1 hour later
    bkt_tracker.apply_forgetting("Jerarquias_Sectores_Burguesia", 3600.0)
    
    delta_days = 3600.0 / 86400.0
    expected_mastery = 0.876 * math.exp(-8.36 * delta_days)
    actual_mastery = bkt_tracker.get_mastery_prob("Origen_Concepto_Burguesia")
    assert round(actual_mastery, 3) == round(expected_mastery, 3)"""
    # Replace the existing function
    import re

    c1 = re.sub(r"def test_bkt_forget_rate_math\(\):.*?(?=\n\n|\Z)", replacement, c1, flags=re.DOTALL)
    with open(f1, "w") as f:
        f.write(c1)

# 3. Fix test_e2e_review_flow.py signature
f2 = "tests/test_e2e_review_flow.py"
if os.path.exists(f2):
    with open(f2) as f:
        c2 = f.read()
    c2 = c2.replace(
        "def logged_apply_forgetting(self, active_node_id):",
        "def logged_apply_forgetting(self, active_node_id, current_timestamp=0.0):",
    )
    c2 = c2.replace(
        "orig_apply_forgetting(self, active_node_id)",
        "orig_apply_forgetting(self, active_node_id, current_timestamp)",
    )
    with open(f2, "w") as f:
        f.write(c2)

# 4. Fix test_bkt_edge_cases.py lazy evaluation and safety recovery
f3 = "tests/test_bkt_edge_cases.py"
if os.path.exists(f3):
    with open(f3) as f:
        c3 = f.read()
    # lazy evaluation
    # replace loop to increment timestamp
    c3 = c3.replace(
        """    for _ in range(3):
        bkt.apply_forgetting("other_node", 0.0)""",
        """    for i in range(3):
        bkt.apply_forgetting("other_node", float((i+1)*86400.0))""",
    )  # 1 day each
    # fix expected
    c3 = c3.replace(
        "expected = 0.80 * ((1 - 0.05) ** 3)", "import math\n    expected = 0.80 * math.exp(-0.05 * 3)"
    )

    # safety threshold recovery
    c3 = c3.replace(
        """    # 0.85 * (0.95^7) = 0.593
    for _ in range(7):
        bkt.apply_forgetting("active_node", 0.0)""",
        """    for i in range(7):
        bkt.apply_forgetting("active_node", float((i+1)*86400.0))""",
    )

    with open(f3, "w") as f:
        f.write(c3)
