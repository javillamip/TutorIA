---
name: work-on
description: Work a Jira issue (bug, story, task, or feature) end-to-end - branch, implement, test, review, PR, transition. Invoke directly as /work-on <JIRA-KEY>.
disable-model-invocation: true
---

Work Jira issue **$ARGUMENTS** end to end, following `dev_checklist.md`. Applies to any issue
type (Error/Bug, Historia/Story, Tarea/Task, Feature, Epic) - not bug-specific.

1. **Fetch**: use the Atlassian MCP `getJiraIssue` to pull the ticket for $ARGUMENTS. Read it in
   full before doing anything else.

2. **Reproduce/understand**: if the ticket describes a bug with repro steps, actually reproduce it
   before touching code. If it's a feature/task, make sure the acceptance criteria are concrete
   enough to implement against - ask the user if not.

3. **Branch**: create and check out a branch named `$ARGUMENTS-<short-slug>` off `main`.

4. **Plan**: if the change is nontrivial (touches more than a couple of files, or involves a
   design decision), use plan mode before writing code.

5. **Write a failing test first (TDD)**: before implementing, write a test that captures the
   ticket's expected behavior and confirm it actually fails for the right reason. Prefer a fast,
   free unit test against the specific logic involved (e.g. calling `DAGMasteryMDPPolicy.get_action()`
   directly with a mocked BKT state) over routing through `test_conversation_smoke.py` - the smoke
   test is a general pipeline health check, not the place for one ticket's specific regression
   test. Only use a smoke-test-style, real-LLM-call test when the bug/feature genuinely can't be
   captured any other way (e.g. it depends on actual LLM output, not just the deterministic logic
   around it).

6. **Implement**: fix or build only what the ticket describes, until the new test passes - no
   unrelated scope creep, per `dev_checklist.md`.

7. **Test**:
   - `make lint` and `make test-unit` (including the new test from step 5) - always.
   - `make test-smoke` - if the change touches the conversation pipeline (evaluator, BKT, MDP,
     generator, or anything in `src/prompts/registry.py`).
   - The relevant `src/simulation/audits/` script - if the change touches prompts or LLM logic,
     per `dev_checklist.md`.

8. **Version & document**: bump `Orchestrator.TUTOR_VERSION` in `src/agents/orchestrator.py` and
   log the change in `docs/versions/`, per `dev_checklist.md`.

9. **Review**: run `/code-review` on the diff. Run `/security-review` too if the change touches
   anything secret- or auth-adjacent.

10. **Ship**: commit referencing $ARGUMENTS in the message, push the *branch* (never `main`),
    open a PR with `gh pr create`. Keep the description short by default - what changed, why,
    reference to $ARGUMENTS - a few lines is normal. Only go longer when there's real complexity
    to explain (a non-obvious tradeoff, something a reviewer needs to know to trust the change).
    Watch the CI run to actual completion via `gh run watch` - don't just trust the push.

11. **Update Jira**: use `transitionJiraIssue` to move $ARGUMENTS to In Review once the PR is open.

12. **Wait for explicit approval**: report the PR link and ask the user to review it. **Do not
    merge the PR yourself under any circumstances** - not when CI is green, not when
    `/code-review` found nothing, not when it seems obviously fine. Only call `gh pr merge` after
    the user explicitly says to merge, in this conversation.

13. **Merge & close out**: once approved, merge, then `transitionJiraIssue` to Done and report
    back with the final PR/Jira links.
