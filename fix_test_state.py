import os

f = "tests/test_e2e_review_flow.py"
if os.path.exists(f):
    with open(f, "r") as file:
        content = file.read()

    # Add orch.graph.state for past_node_id
    target = 'orch.graph.state[active_node_id] = {"is_mastered": 0, "consecutive_failures": 1, "fulfilled_assignment_ids": []}'
    replacement = 'orch.graph.state[past_node_id] = {"is_mastered": 1, "last_interacted_timestamp": 1}\n    orch.graph.state[active_node_id] = {"is_mastered": 0, "consecutive_failures": 1, "fulfilled_assignment_ids": []}'
    content = content.replace(target, replacement)

    with open(f, "w") as file:
        file.write(content)
