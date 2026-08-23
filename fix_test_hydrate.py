import os

f = "tests/test_e2e_review_flow.py"
if os.path.exists(f):
    with open(f, "r") as file:
        content = file.read()

    target = '    # Wrap Orchestrator _get_active_node'
    replacement = '    orch.graph.hydrate = MagicMock()\n    # Wrap Orchestrator _get_active_node'
    content = content.replace(target, replacement)

    with open(f, "w") as file:
        file.write(content)
