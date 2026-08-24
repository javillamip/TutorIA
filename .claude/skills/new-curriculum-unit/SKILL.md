---
name: new-curriculum-unit
description: Onboard a new topic/tau_id - ingest its source PDF and extract the curriculum DAG. Honestly documents a currently-manual step, not a fully automated pipeline.
---

# New curriculum unit

Wraps onboarding a new topic (`tau_id`) into the curriculum. **Honest caveat**: only the second
half of this is actually automated today - `src/ingestion/exam_ingestor.py` and
`vlm_processor.py` exist but aren't wired into any CLI or the Streamlit UI yet, so step 1 below is
a manual function call, not a `make` target. Don't present it as more automated than it is.

1. **Ingest the source PDF** (manual today):
   ```python
   import sys; sys.path.append(".")
   from src.ingestion.vlm_processor import process_pdf_with_vlm
   process_pdf_with_vlm(tau_id="<new-tau-id>", pdf_path="<path/to/source.pdf>")
   ```
   This turns the PDF into structured markdown + DB rows and a domain map (see
   `src/ingestion/domain_map_<tau_id>.json` for the shape an existing one produced). If the source
   is an exam/question document instead of a study guide, `exam_ingestor.extract_exam_questions()`
   is the relevant function instead - read both files before assuming which applies.

2. **Extract the DAG** (this part is a real CLI):
   ```bash
   make extract-dag
   ```
   Runs `src/scripts/extract_dag.py`, which prompts an LLM (`EXTRACT_DAG` in
   `src/prompts/registry.py`) to partition the ingested content into 8-14 DAG nodes and writes
   `src/database/dag_<tau_id>.json`. Check `extract_dag.py` for how it currently picks which
   `tau_id` to run against before invoking - it may need editing per-run rather than taking an
   argument (verify this before assuming a CLI flag exists).

3. **Verify**: the new `dag_<tau_id>.json` should match the git-crypt pattern
   `src/database/dag_[0-9]*.json` in `.gitattributes` (i.e. its `tau_id` should be numeric-led,
   like the existing `05-027`) so it's automatically protected - don't assume this without
   checking if the new tau_id doesn't follow that convention.
