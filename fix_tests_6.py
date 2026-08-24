import os

# 1. test_orchestrator.py: mock_save_chat.return_value = 2
f1 = "tests/test_orchestrator.py"
if os.path.exists(f1):
    with open(f1) as f:
        c1 = f.read()
    c1 = c1.replace(
        "with patch.object(orchestrator, '_save_chat') as mock_save_chat:",
        "with patch.object(orchestrator, '_save_chat') as mock_save_chat:\n                mock_save_chat.return_value = 2",
    )
    with open(f1, "w") as f:
        f.write(c1)

# 2. test_phantom_review.py: remove 0.0 from get_mastery_prob
f2 = "tests/test_phantom_review.py"
if os.path.exists(f2):
    with open(f2) as f:
        c2 = f.read()
    c2 = c2.replace(
        'bkt_tracker.get_mastery_prob("Origen_Concepto_Burguesia", 0.0)',
        'bkt_tracker.get_mastery_prob("Origen_Concepto_Burguesia")',
    )
    with open(f2, "w") as f:
        f.write(c2)
