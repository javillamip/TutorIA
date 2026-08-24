import os
import sys

sys.path.append(os.path.abspath("."))
from src.database.db import get_connection

conn = get_connection()
conn.row_factory = __import__("sqlite3").Row
c = conn.cursor()

c.execute(
    "SELECT * FROM experiment_conditions WHERE experiment_id = 'FINAL_EXP_NODECAY_V4' ORDER BY id DESC LIMIT 3"
)
conds = c.fetchall()

print("=== CURRENT EXPERIMENT CONDITIONS ===")
cond_ids = []
for cond in conds:
    print(
        f"ID: {cond['id']} | Type: {cond['condition_type']} | Archetype: {cond['archetype']} | Turns: {cond['total_turns']} | Status: {cond['status']}"
    )
    cond_ids.append(cond["id"])

if not cond_ids:
    print("No conditions found for FINAL_EXP_NODECAY_V4")
    sys.exit(0)

cond_ids_str = "','".join(cond_ids)

print("\n=== LATEST 3 TURNS ACROSS THESE CONDITIONS ===")
c.execute(f"SELECT * FROM experiment_turns WHERE condition_id IN ('{cond_ids_str}') ORDER BY id DESC LIMIT 3")
turns = c.fetchall()
for t in turns[::-1]:
    c_type = next((c["condition_type"] for c in conds if c["id"] == t["condition_id"]), "Unknown")
    print(
        f"[{c_type}] Turn {t['turn_number']} | BKT: {t['bkt_probability']:.2f} | Eval: {t['eval_status']} | MDP: {t['mdp_action']}"
    )
    print(f"  STUDENT: {t['student_message']}")
    print(f"  TUTOR: {t['tutor_final_response']}")
    print("-" * 60)

print("\n=== LATEST 3 RUBRICS ACROSS THESE CONDITIONS ===")
c.execute(
    f"SELECT * FROM experiment_rubric_scores WHERE condition_id IN ('{cond_ids_str}') ORDER BY id DESC LIMIT 3"
)
rubs = c.fetchall()
for r in rubs[::-1]:
    c_type = next((c["condition_type"] for c in conds if c["id"] == r["condition_id"]), "Unknown")
    print(
        f"[{c_type}] Turn {r['turn_number']} | Score: {r['overall_score']} | Acc: {r['accuracy']} | Prog: {r['progress']} | ErrId: {r['error_identification']} | Hint: {r['strategic_hinting']} | Withhold: {r['withholding']} | Encouraging: {r['encouraging']}"
    )
    print(f"  Reasoning: {r['reasoning']}")
    print("-" * 60)

conn.close()
