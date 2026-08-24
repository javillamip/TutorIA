import os
import re

for file in [
    "tests/test_bkt_edge_cases.py",
    "tests/test_math_engine.py",
    "tests/test_phantom_review.py",
    "tests/test_architecture.py",
    "tests/test_orchestrator.py",
    "tests/test_e2e_review_flow.py",
    "tests/test_pedagogical_safeguards.py",
    "tests/test_ui_live_chat.py",
]:
    if not os.path.exists(file):
        continue
    with open(file) as f:
        content = f.read()

    # bkt.apply_forgetting("other_node") -> bkt.apply_forgetting("other_node", 0.0)
    # in case my previous regex didn't catch some
    content = re.sub(r"\.apply_forgetting\(([^,]+)\)", r".apply_forgetting(\1, 0.0)", content)

    # In tests/test_e2e_review_flow.py:
    # `consecutive_failures: 1` -> `consecutive_failures: {"active_node": 1}` or something?
    # Actually, in orchestrator, initial_state gets it from `consecutive_failures_dict`
    # Let's just fix any `consecutive_failures=0` to `consecutive_failures={}` in mock returns?
    # Actually it's easier to fix `final_state.get("consecutive_failures", {})` in orchestrator.py:
    # If it's an int, convert it to dict. But `consecutive_failures` is passed to MDP which expects int.
    # MDP get_action expects int!

    with open(file, "w") as f:
        f.write(content)
