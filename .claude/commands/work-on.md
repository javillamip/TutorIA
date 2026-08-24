---
description: Work a Jira issue (bug, story, task, or feature) end-to-end - branch, implement, test, review, PR, transition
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

5. **Implement**: fix or build only what the ticket describes - no unrelated scope creep, per
   `dev_checklist.md`.

6. **Test**:
   - `make lint` and `make test-unit` - always.
   - `make test-smoke` - if the change touches the conversation pipeline (evaluator, BKT, MDP,
     generator, or anything in `src/prompts/registry.py`).
   - The relevant `src/simulation/audits/` script - if the change touches prompts or LLM logic,
     per `dev_checklist.md`.

7. **Version & document**: bump `Orchestrator.TUTOR_VERSION` in `src/agents/orchestrator.py` and
   log the change in `docs/versions/`, per `dev_checklist.md`.

8. **Review**: run `/code-review` on the diff. Run `/security-review` too if the change touches
   anything secret- or auth-adjacent.

9. **Ship**: commit referencing $ARGUMENTS in the message, push the branch, open a PR with
   `gh pr create` (reference the Jira key in the PR body too).

10. **Update Jira**: use `transitionJiraIssue` to move $ARGUMENTS to the appropriate status (e.g.
    In Progress when starting, In Review once the PR is open).

11. **Report back**: give the user the PR link and the Jira link.
