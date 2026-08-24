import os

f = "tests/test_e2e_review_flow.py"
if os.path.exists(f):
    with open(f) as file:
        content = file.read()

    # Add a print right before process_student_message
    content = content.replace(
        "print(\"Processing student message: 'Hola tutor.'\")",
        'print("Trackers BEFORE:", orch.bkt.last_interacted_timestamp)\n            print("Processing student message: \'Hola tutor.\'")',
    )

    with open(f, "w") as file:
        file.write(content)
