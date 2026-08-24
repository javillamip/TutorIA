# TutorIA Development Checklist

**MANDATORY**: go through this checklist before considering any change "finished." `/work-on`
walks this automatically for Jira-tracked work; use it directly for anything else.

## 1. Understand & Reproduce
- [ ] **Read the ticket in full** before touching code, if one exists.
- [ ] **Reproduce it first**: if it's a bug report with repro steps, confirm you can actually
      reproduce the reported behavior before changing anything. If it's a feature/task, make sure
      the acceptance criteria are concrete enough to implement against.

## 2. Implement
- [ ] **Fix or build only what's reported.** No unrelated refactors, renames, or drive-by cleanup
      in the same change - open a separate issue for those instead.

## 3. Test
- [ ] **Write the test first (TDD)**: before implementing, write a test capturing the expected
      behavior and confirm it fails for the right reason. Prefer a fast, free unit test against
      the specific logic over `make test-smoke` - that's a general pipeline health check, not a
      per-bug regression test.
- [ ] **Lint**: `make lint` passes clean.
- [ ] **Unit tests**: `make test-unit` passes. If you modified core logic (LLM orchestrators,
      Pydantic schemas, new models like `judge_llm`), update the corresponding tests in `tests/`.
      If you added new behavior or edge-case handling, add a new test for it.
- [ ] **Conversation smoke test**: if the change touches the evaluator, BKT, MDP router,
      generator, or `src/prompts/registry.py`, run `make test-smoke` (real API calls, cheap mode,
      a few scripted turns - catches integration-level regressions unit tests can't).
- [ ] **Audits** (if changing prompts or LLM logic):
      - `python src/simulation/audits/test_actionability.py` - tutor isn't stuck in infinite
        Socratic loops or generating "Conversation Stoppers."
      - `python src/simulation/audits/test_long_horizon.py` - epistemic consistency over multiple
        turns, no knowledge leakage.

## 4. Review
- [ ] **`/code-review`** on the diff before opening a PR.
- [ ] **`/security-review`** too, if the change touches anything secret- or auth-adjacent.

## 5. Versioning & Documentation
- [ ] **Bump Version**: update `TUTOR_VERSION` in `src/agents/orchestrator.py`.
- [ ] **Update Docs**: log a brief summary of the change in `docs/versions/`.

## 6. Final Checks
- [ ] **Cost Check**: new features log/calculate their token cost correctly (especially with
      fallback or multiple LLM calls).
- [ ] **No Hardcoded Data**: no leftover hardcoded `session_id`s or mock data in production code.

## 7. Ship
- [ ] **Never push directly to `main`** - a properly named branch (`<JIRA-KEY>-<slug>`, or a
      descriptive slug if there's no ticket) and a PR, always. This is enforced by GitHub branch
      protection and a local hook, not just this checklist - but don't rely on the enforcement
      catching it, get it right in the first place.
- [ ] **PR description** states what changed and why, references the Jira key if there is one
      (say explicitly if there isn't). Keep it short by default - a few lines is normal. Only
      go longer for real complexity a reviewer actually needs explained.
- [ ] **CI green** (`make lint` + `make test-unit`, run automatically on push/PR) - wait for the
      actual run to finish, don't just trust the push succeeded.
- [ ] **`/code-review` run on the PR diff** before asking for merge approval.
- [ ] **Explicit user approval in chat before merging** - CI passing and a clean code review are
      not approval. Never merge on your own judgment.
- [ ] **Jira transitioned** to reflect status, if the work is ticket-tracked.
