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

    # turn_trackers -> last_interacted_timestamp
    content = content.replace("turn_trackers", "last_interacted_timestamp")

    # bkt.update(node_id, observation, assistance_level=...) -> bkt.update(node_id, observation, current_timestamp=0.0, assistance_level=...)
    # We will just replace bkt.update(...) manually or with regex where it's missing current_timestamp.
    # A simpler regex:
    # bkt.update("node", True) -> bkt.update("node", True, 0.0)
    # bkt.update("node", False) -> bkt.update("node", False, 0.0)
    # bkt.update(node_id, observation) -> bkt.update(node_id, observation, 0.0)
    content = re.sub(
        r'bkt\.update\(([^,]+),\s*(True|False|"Neutral")\s*,', r"bkt.update(\1, \2, 0.0,", content
    )
    content = re.sub(
        r'bkt\.update\(([^,]+),\s*(True|False|"Neutral")\s*\)', r"bkt.update(\1, \2, 0.0)", content
    )

    # same for bkt_a, bkt_b, etc
    content = re.sub(
        r'bkt_[a-z_]*\.update\(([^,]+),\s*(True|False|"Neutral")\s*,',
        r"\g<0>".replace(",", ", 0.0,"),
        content,
    )  # wait, previous line already covers it since `bkt_a.update` matches `update(`. Actually re.sub doesn't care about the object name if I just match `.update`.
    content = re.sub(r'\.update\(([^,]+),\s*(True|False|"Neutral")\s*,', r".update(\1, \2, 0.0,", content)
    content = re.sub(r'\.update\(([^,]+),\s*(True|False|"Neutral")\s*\)', r".update(\1, \2, 0.0)", content)

    # bkt.apply_forgetting("other_node") -> bkt.apply_forgetting("other_node", 0.0)
    content = re.sub(r"\.apply_forgetting\(([^,]+)\)", r".apply_forgetting(\1, 0.0)", content)

    # fix mock assert in test_ui_live_chat
    content = content.replace(
        'mock_orch.process_student_message.assert_called_once_with("¿Qué es la burguesía?")',
        'mock_orch.process_student_message.assert_called_once_with("¿Qué es la burguesía?", time_offset_seconds=0.0)',
    )

    # orch.process_student_message(...)
    # Actually wait, test_ui_live_chat might have another mock.

    with open(file, "w") as f:
        f.write(content)
