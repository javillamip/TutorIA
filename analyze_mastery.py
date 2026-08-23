import json
import re

import sys

with open(sys.argv[1], "r") as f:
    content = f.read()

# Extract all JSON blocks
json_blocks = re.findall(r'```json\n(.*?)\n```', content, re.DOTALL)

current_node = None
correct_count = 0
total_count = 0

print("Node Progression Analysis:")
print("-" * 50)

for block in json_blocks:
    try:
        state = json.loads(block)
        node = state.get("node_id")
        eval_status = state.get("eval_status")
        prob = state.get("mastery_prob")
        action = state.get("mdp_action")
        turn = state.get("turn")
        
        if node != current_node:
            if current_node is not None:
                print(f"Finished node: {current_node}")
                print(f"  Total turns: {total_count}")
                print(f"  Correct evaluations: {correct_count}")
                print(f"  Final mastery prob: {last_prob}")
                print("-" * 30)
            
            current_node = node
            correct_count = 0
            total_count = 0
            print(f"Started node: {current_node} at Turn {turn}")
            
        total_count += 1
        if eval_status == "Correct":
            correct_count += 1
            
        last_prob = prob
        
    except json.JSONDecodeError:
        pass

if current_node is not None:
    print(f"Finished node: {current_node}")
    print(f"  Total turns: {total_count}")
    print(f"  Correct evaluations: {correct_count}")
    print(f"  Final mastery prob: {last_prob}")
