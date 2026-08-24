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

    # "consecutive_failures": 0 -> "consecutive_failures": {}
    # But ONLY when it's in a dict mock for app.invoke or similar.
    # We can just do a regex replace for `"consecutive_failures": 0` to `"consecutive_failures": {}`
    # except when it's in the DB sql strings.
    # Actually `consecutive_failures: 0` -> `consecutive_failures: {}` might break if it's supposed to be an int (like the argument to get_action).
    # Let's just do it manually for test_architecture.py, test_orchestrator.py, test_pedagogical_safeguards.py.

    content = re.sub(
        r'"consecutive_failures": 0(?!, \s*"fulfilled_assignment_ids")',
        r'"consecutive_failures": {}',
        content,
    )
    # Actually it's safer to just change the mock dicts in test_architecture
    if file == "tests/test_architecture.py":
        content = content.replace(
            '"consecutive_failures": 0, "node_id":', '"consecutive_failures": {}, "node_id":'
        )
    if file == "tests/test_orchestrator.py":
        content = content.replace('"consecutive_failures": 0,', '"consecutive_failures": {},')
    if file == "tests/test_pedagogical_safeguards.py":
        content = content.replace('"consecutive_failures": 0,', '"consecutive_failures": {},')

    with open(file, "w") as f:
        f.write(content)
