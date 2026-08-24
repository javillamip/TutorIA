# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

TutorIA is a research project (Spanish-language AI history tutor for 8th-grade students) built around Bayesian
Knowledge Tracing (BKT) + a Markov Decision Process (MDP) pedagogical policy + a multi-agent LangGraph pipeline.
It includes a full research/evaluation harness (Epistemic Simulated Student, adversarial attacks, LLM-judge
rubrics) used to produce the paper material under `docs/`.

## Research grounding

The code isn't the only context that matters here - `docs/` (git-crypt encrypted) holds the literature this
project's design decisions are actually grounded in. Consult it, don't just infer from code, when working on:
- **BKT/MDP design or changes**: `docs/bkt_literature_review.md`, `docs/bkt_extraction_synthesis.md`,
  `docs/bkt_mdp_pedagogical_philosophy.md`, `docs/bkt_extractions/` (per-paper extractions).
- **Comparing against other tutoring systems**: `docs/sota_literature_review.md`,
  `docs/sota_extraction_synthesis.md`, `docs/sota_extractions/`.
- **LLM-as-judge / evaluation rubric design**: `docs/llm_as_a_judge_evaluation_framework.md` (the
  `_DEPRECATED` version in the same directory is superseded - don't use it), `docs/consolidated_llm_judge_review.md`,
  `docs/evaluation_and_results_blueprint.md`.
- **Known gaps/critiques already identified**: `docs/literature_gap_critique.md`, `docs/literature_rigor_review.md`
  - check these before treating a limitation as newly discovered.

## Commands

All commands assume the `.venv` created by `make install` and run from the project root.

```bash
make install        # python3 -m venv .venv && pip install -r requirements.txt + pytest + ruff
make lint            # ruff check . (no changes made, CI-safe)
make format          # ruff format . && ruff check --fix . (auto-fixes)
make run             # streamlit run src/ui/app.py  (the Streamlit dashboard/UI)
make run-sim         # python src/simulation_runner.py (scripted CLI simulation)
make extract-dag     # python src/scripts/extract_dag.py (LLM-extract curriculum DAG into src/database/dag_*.json)

make test-unit       # pytest tests/ excluding the UI test files
make test-ui         # pytest tests/test_ui_*.py (run separately — streamlit module shadowing otherwise)
make test-integration # pytest src/simulation/test_integration.py
make test-audits     # pytest src/simulation/audits/ (Gaslighter, Adversarial, etc. scripted student audits)
make test-smoke      # tests/test_conversation_smoke.py - real API calls under Hyper Cheap Mode
                     #   (gpt-4.1-nano, cheaper than regular Cheap Mode's gpt-5.4-nano floor -
                     #   gpt-5-nano/gpt-5-mini are cheaper still but rejected outright, they don't
                     #   support the presence_penalty param the generator call passes), a few
                     #   scripted turns through the actual Orchestrator. Catches integration-level
                     #   regressions (e.g. an MDP action's response violating its own actionability
                     #   rule) that mocked unit tests can't. Not run in CI - run locally pre-PR.
make test-all        # unit + ui + integration + audits
make test            # default: unit + ui (this is what `make test` alone runs)
make test-cov        # full suite with coverage, fails under 60%
make clean           # remove .venv, __pycache__, .pytest_cache
```

CI (`.github/workflows/ci.yml`) runs `make lint` + `make test-unit` on every push/PR to `main` -
no API keys involved, so it can't run `test-smoke`, `test-audits`, or `test-integration`. Those
stay manual, per `dev_checklist.md`.

## Fixing or building something

Use `/work-on <JIRA-KEY>` for anything tracked in Jira (bug, story, task, feature) - it runs the
full loop: fetch the ticket, branch, implement, lint + test (+ smoke/audits when the conversation
pipeline is touched), version bump, `/code-review`, PR, Jira transition. For anything not
Jira-tracked, follow `dev_checklist.md` directly.

**No direct pushes to `main`, ever - no exceptions.** Every change is a properly named branch +
PR: CI must pass, `/code-review` must run, and the user must give **explicit** approval in chat
before the PR is merged - never merge on your own judgment, even if CI is green and the diff
looks obviously correct. This is enforced two ways, not just by following instructions: GitHub
branch protection on `main` (PR required, CI required, enforced even for admins, no force-push)
rejects it server-side, and a local `PreToolUse` hook (`scripts/no_direct_push_guard.sh`) blocks
the attempt before it even reaches the network.

Tests are always invoked with `PYTHONPATH=.` (see Makefile) because modules import as `from src.xxx import yyy`.
To run a single test outside `make`:

```bash
PYTHONPATH=. .venv/bin/pytest tests/test_orchestrator.py::test_name -v
PYTHONPATH=. .venv/bin/pytest src/simulation/audits/test_gaslighter.py -v
```

Test layout: most unit tests live in `tests/`; a few live beside the code they test (`src/tests/`,
`src/simulation/test_integration.py`, `src/simulation/audits/test_*.py`, `src/evaluation_final/test_logging.py`).
There is no `conftest.py` — fixtures/setup are local to each test file.

`.env` is loaded from **`src/.env`**, not the project root. Required keys: `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`,
`LANGSMITH_PROJECT`. LangSmith tracing (`@traceable`) is wired throughout the orchestrator and simulated student.

### Cheap Mode

`src/utils/cheap_mode.py` is a global switch (env var `CHEAP_MODE`, or a `.cheap_mode` file at the project root —
currently **enabled** in this checkout) that transparently downgrades every `get_model_name(...)` call
(`gpt-5.5* → gpt-5.4-mini`, `gpt-5.4* / gpt-4o → gpt-5.4-nano`). Every LLM call site in the codebase routes its
model name through `get_model_name()`. If tutor/student output quality looks off, check this flag first.

## Architecture

### Turn pipeline (`src/agents/orchestrator.py`)

`Orchestrator` is a LangGraph `StateGraph` over a single `AgentState` TypedDict, compiled once per session in
`__init__`. One call to `process_student_message()` runs one conversational turn through 5 nodes:

```
START → evaluator → mdp_router → route() → {main_lesson | popup | remediation} → END
```

- **evaluator**: classifies the student's message into one of 5 dialogue acts (`Correct` / `Incorrect` /
  `Neutral_Acknowledgment` / `Neutral_Clarification` / `Neutral_Off_Topic`), feeds the result into
  `MultiSkillBKT.update()`, and write-through commits the new mastery state via `CurriculumGraph.commit_node_update()`.
- **mdp_router**: runs `DAGMasteryMDPPolicy.get_action()` against the updated BKT state to pick a pedagogical
  action (`ADVANCE`, `SOCRATIC_QUESTION`, `SCAFFOLDING_HINT`, `BOTTOM_OUT_HINT`, `DIRECT_CORRECTION`,
  `METACOGNITIVE_REFLECTION`, `REVIEW_PAST_CONCEPT`, `PREREQ_INTERVENTION`), then calls the Planner LLM to turn
  that action into a `PedagogicalPlan` (tactic + scoped ground truth) for the generator.
- **main_lesson / popup / remediation**: three separate Generator LLM calls that turn the plan into the actual
  Spanish tutor message. `popup`/`remediation` handle the spaced-repetition review path.

`self.dialogue_stack` (a LIFO list, with a special `"REMEDIATION_LOCK"` sentinel) lets the tutor pause the active
DAG node to review a decayed concept without losing its place — this is orthogonal to `AgentState` and lives on
the `Orchestrator` instance, not in the graph state.

`_get_active_node()` implements a topological DFS over the curriculum DAG (`CurriculumGraph.graph` /
`.nodes`) to find the next unmastered node whose prerequisites are all mastered — this is the "what should we
teach next" logic and is independent of the LangGraph pipeline.

Every LLM node uses `.with_structured_output(<PydanticModel>)` and reports cost via
`get_openai_callback()` + `src/utils/pricing.calculate_cost()`, accumulated into `AgentState["total_cost"]`.

### Knowledge model (`src/models/mastery.py`)

- `MultiSkillBKT`: one BKT mastery probability `P(L)` per DAG node. `update()` implements the standard BKT
  posterior with dynamic guess/slip rates that scale with hint `assistance_level`, plus "Ebbinghaus cognitive
  savings" (`p_relearn`) for concepts historically mastered before. A bottom-out hint followed by a correct
  answer is coerced to `"Neutral"` so the student doesn't get free credit for reading the answer.
  `apply_forgetting()` (time-decay of unpracticed nodes) is fully implemented but **currently short-circuited
  with an early `return`** — disabled per a research decision for the final experiments; the math is intentionally
  left in place.
- `DAGMasteryMDPPolicy`: stateless-ish policy (keeps a small strategy-rotation counter to avoid repeating the
  same tactic 3 times in a row) mapping `(P(L), prereqs mastered, consecutive_failures)` → next action, with
  decayed-concept review taking top priority via `check_decayed_concepts()`.

### Curriculum data (`src/models/curriculum_graph.py`, `src/database/db.py`)

`CurriculumGraph` is a write-through "Eager Repository": static structure (`graph` adjacency list, `nodes`
definitions — summary, deep_explanation, verbatim `local_context`, `assignments`, `prereqs`) is loaded once from
`src/database/dag_{tau_id}.json`; per-session dynamic state (`bkt_prob`, `is_mastered`, `consecutive_failures`,
`fulfilled_assignment_ids`, timestamps) is loaded into memory via `hydrate(session_id)` from the SQLite
`session_node_states` table and every mutation is immediately persisted via `commit_node_update()` →
`db.upsert_node_state()`. The `"ROOT"` node id is a hardcoded sentinel that's always auto-mastered.

The DAG JSON blueprint itself is produced offline by `src/scripts/extract_dag.py`, which prompts an LLM
(`EXTRACT_DAG` in the prompt registry) to partition a source study-guide text into 8–14 DAG nodes, explicitly
filtering out meta-study instructions and adapting physical assignments into conversational goals.

SQLite lives at `src/database/tutor_v2.db` (WAL mode, `init_db()` runs migrations idempotently via `PRAGMA
table_info` checks on every import of `db.py`). Besides curriculum/chat tables, it holds the full research
experiment schema (`experiments`, `experiment_conditions`, `experiment_turns`, `experiment_rubric_scores`,
`adversarial_events`, `experiment_bea_metrics`, `experiment_exam_answers`) used by the evaluation harness below.

### Prompts (`src/prompts/registry.py`)

Every prompt in the system (tutor evaluator/planner/generators, simulated-student draft/judge/refiner/learner/exam,
DAG extraction, evaluation judges) is a `PromptDefinition` Pydantic object in one central registry, fetched via
`get_prompt(name)`. All human-facing prompts and tutor output are in Spanish. When changing tutor behavior, this
file — not scattered inline strings — is the place to look; there are no other prompt strings in the codebase.

### Simulated student (`src/agents/simulated_student.py`)

`EpistemicSimulatedStudent` (ESS) role-plays a student with a persona ("archetype": `Fact-Collector`,
`Critical Skeptic`, `Gaslighter`, `Curious Explorer`, `dumb_student`) and its own private knowledge graph that
only unlocks concepts as they're taught, to keep responses epistemically bounded. Each turn runs a 4-LLM
pipeline: **Draft** (N candidates with an internal "plan to be imperfect/stubborn") → **Judge** (beam-search
selection, explicitly penalizing sycophancy / perfect-student behavior) → **Refiner** (prunes any expert-knowledge
leakage against the student's unlocked KG) → **Learner** (extracts newly-unlocked concepts from the tutor's
message). This is the core mechanism the evaluation harness uses to generate realistic, imperfect, non-sycophantic
student behavior instead of hand-written test transcripts.

### Evaluation / research harness (`src/evaluation/`, `src/evaluation_final/`, `src/simulation/`)

Research-grade experiment runner comparing the BKT+MDP tutor against baselines (`StaticReadingBaseline`,
`NaiveLLMBaseline`, `AblationLLMBaseline` in `evaluation/baselines.py`) across student archetypes and adversarial
attack scripts (`adversarial_attacks.py`), grading via pre/post exams (`exam_metric.py`), BEA-2025 pedagogical
metrics and a 6-axis pedagogical rubric (LLM-judge prompts in the registry), and answer-leak / refusal-quality
detection (`leak_detector.py`, `refusal_judge.py`). `evaluation_final/` is a later, parallel iteration of the
runner (`final_experiment_runner.py`, `run_final_experiment.py`) used for the final experiment batch — check
which one a script actually imports before assuming they're interchangeable.

`src/simulation/audits/` are scripted stress tests (Gaslighter, Adversarial, Actionability, Long Horizon, Curious)
run directly as scripts/tests against the live orchestrator to catch pedagogical regressions (infinite Socratic
loops, knowledge leakage, etc.) — `dev_checklist.md` requires running these after any prompt/LLM logic change.

### UI (`src/ui/`)

Multi-page Streamlit app (`app.py` + `pages/1..6_*.py`): Live Chat (drives `Orchestrator` directly), Run
Simulations, Curriculum Graph viewer, Audit Dashboard, System Logs, Research Experiments.

### Ingestion (`src/ingestion/`)

`exam_ingestor.py` and `vlm_processor.py` (PyMuPDF-based) turn source PDFs/study guides into DB rows and the
domain map consumed by `extract_dag.py`.

## Conventions worth knowing

- Every entry-point/script does `sys.path.append(<project root>)` at the top and then imports as
  `from src.xxx import yyy` — there's no installed package; this is why tests need `PYTHONPATH=.`.
- Docstrings across `orchestrator.py`, `mastery.py`, `curriculum_graph.py`, `db.py`, `prompts/registry.py`,
  `evaluation/*.py` are intentionally exhaustive (Objective / Callers & Callees / Expected Behavior / exact
  input-output shapes) — read them before changing behavior, they're accurate and detailed by design.
- `dev_checklist.md` is the definition-of-done this project actually uses — see "Fixing or
  building something" above.
