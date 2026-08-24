"""
Cheap, fast end-to-end smoke test for the conversational pipeline.

Unlike the rest of tests/ (mocked, no API calls), this drives the *real* Orchestrator
through a handful of scripted turns against a small synthetic fixture DAG
(src/database/dag_SMOKE_TEST.json - deliberately outside the git-crypt boundary, so this
test never depends on the encryption key). It needs a real API key and costs a small
amount of money, so it is not run in CI - run it locally via `make test-smoke` before
opening a PR that touches the evaluator/BKT/MDP/generator pipeline.

Assertions are structural (enum membership, value ranges, cost ceiling), not exact text,
since LLM output varies run to run. One assertion directly encodes the rule SCRUM-1
violated: a DIRECT_CORRECTION or SCAFFOLDING_HINT response must not end in a question.

Uses Hyper Cheap Mode (gpt-5-nano, $0.05/$0.40 per 1M tokens - verified against OpenAI's
pricing page) rather than regular Cheap Mode (gpt-5.4-nano, $0.20/$1.25), since this test's
only job is exercising the pipeline shape, not response quality.
"""

import os

os.environ["HYPER_CHEAP_MODE"] = "true"

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from src.agents.orchestrator import Orchestrator
from src.database import db

SESSION_ID = "smoke_test_session"
COST_CEILING = 0.05

KNOWN_MDP_ACTIONS = {
    "GREETING",
    "ADVANCE",
    "SOCRATIC_QUESTION",
    "METACOGNITIVE_REFLECTION",
    "DIRECT_CORRECTION",
    "BOTTOM_OUT_HINT",
    "SCAFFOLDING_HINT",
    "REVIEW_PAST_CONCEPT",
    "PREREQ_INTERVENTION",
}

KNOWN_EVAL_RESULTS = {
    "Correct",
    "Incorrect",
    "Neutral_Acknowledgment",
    "Neutral_Clarification",
    "Neutral_Off_Topic",
    "Neutral",
}

SCRIPTED_TURNS = [
    "Hola, quiero aprender sobre Puerto Ficticio.",
    "Puerto Ficticio fue fundado por un grupo de comerciantes de prueba.",
    "Ah espera, creo que en realidad lo fundaron piratas, no comerciantes.",
    "Tienes razón, lo fundó un grupo de comerciantes de prueba, no piratas.",
]


@pytest.fixture
def orchestrator():
    db.init_db()
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = ?", (SESSION_ID,))
    c.execute("DELETE FROM session_node_states WHERE session_id = ?", (SESSION_ID,))
    conn.commit()
    conn.close()

    yield Orchestrator(tau_id="SMOKE_TEST", student_id="smoke_test", session_id=SESSION_ID)

    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE session_id = ?", (SESSION_ID,))
    c.execute("DELETE FROM session_node_states WHERE session_id = ?", (SESSION_ID,))
    conn.commit()
    conn.close()


def test_scripted_conversation_smoke(orchestrator):
    for turn_number, student_message in enumerate(SCRIPTED_TURNS, start=1):
        result = orchestrator.process_student_message(student_message)

        assert result["mdp_action"] in KNOWN_MDP_ACTIONS, (
            f"Turn {turn_number}: unknown mdp_action {result['mdp_action']!r}"
        )
        assert result["eval_correct"] in KNOWN_EVAL_RESULTS, (
            f"Turn {turn_number}: unknown eval_correct {result['eval_correct']!r}"
        )
        assert 0.0 <= result["mastery_prob"] <= 1.0, (
            f"Turn {turn_number}: mastery_prob {result['mastery_prob']} out of [0, 1]"
        )

        # SCRUM-1: DIRECT_CORRECTION/SCAFFOLDING_HINT must not end in an open question -
        # this is the exact rule the tutor's own actionability audit (EVAL_BEA_TUTOR)
        # expects. Encoding it here means a regression fails fast, without an LLM judge.
        if result["mdp_action"] in ("DIRECT_CORRECTION", "SCAFFOLDING_HINT"):
            assert not result["tutor_response"].rstrip().endswith("?"), (
                f"Turn {turn_number}: {result['mdp_action']} response ends in an open "
                f"question (SCRUM-1 pattern): {result['tutor_response']!r}"
            )

    conn = db.get_connection()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM chat_history WHERE session_id = ?", (SESSION_ID,))
    row_count = c.fetchone()[0]
    c.execute("SELECT SUM(total_cost) FROM chat_history WHERE session_id = ?", (SESSION_ID,))
    total_cost = c.fetchone()[0] or 0.0
    conn.close()

    assert row_count == len(SCRIPTED_TURNS) * 2, (
        f"Expected {len(SCRIPTED_TURNS) * 2} chat_history rows, got {row_count}"
    )
    assert total_cost < COST_CEILING, f"Smoke test cost ${total_cost:.4f}, over the ${COST_CEILING} ceiling"
