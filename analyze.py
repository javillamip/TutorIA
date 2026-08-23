import sys
from src.database import db
import json

session_id = "live_human_c6c3e3b1"

# Get chat history
conn = db.get_connection()
conn.row_factory = db.sqlite3.Row
c = conn.cursor()
c.execute("SELECT * FROM chat_history WHERE session_id = ? ORDER BY timestamp ASC", (session_id,))
rows = c.fetchall()
conn.close()

if not rows:
    print(f"No conversation found for {session_id}")
else:
    for r in rows:
        meta = json.loads(r["metadata"]) if r["metadata"] else {}
        print(f"[{r['timestamp']}] {r['role'].upper()}: {r['content']}")
        if r["role"] == "tutor":
            print(f"   -> NODE: {meta.get('node_id')}")
            print(f"   -> MDP_ACTION: {meta.get('mdp_action')}")
            print(f"   -> EVAL_CORRECT: {meta.get('eval_correct')}")
            print(f"   -> MASTERY: {meta.get('mastery_prob')}")
            print(f"   -> FAILURES: {meta.get('consecutive_failures')}")
            if "telemetry" in meta:
                if "evaluator" in meta["telemetry"]:
                    ev = meta["telemetry"]["evaluator"].get("response", {})
                    print(f"      [EvalReasoning]: {ev.get('reasoning')}")
                if "planner" in meta["telemetry"]:
                    pl = meta["telemetry"]["planner"].get("response", {})
                    print(f"      [Plan]: {pl.get('tactica_pedagogica')}")
        print("-" * 50)
