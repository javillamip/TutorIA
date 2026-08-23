import os

f = "src/models/mastery.py"
if os.path.exists(f):
    with open(f, "r") as file:
        content = file.read()

    # Add prints inside apply_forgetting
    target = "                self.mastery_states[node] = max(new_p_l, self.p_prior)"
    replacement = """                print(f"[BKT DEBUG] node={node}, current_p_l={current_p_l}, current_timestamp={current_timestamp}, last={self.last_interacted_timestamp[node]}, delta_days={delta_days}, new_p_l={new_p_l}")
                self.mastery_states[node] = max(new_p_l, self.p_prior)"""
    content = content.replace(target, replacement)

    with open(f, "w") as file:
        file.write(content)
