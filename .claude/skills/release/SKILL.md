---
name: release
description: Bump TUTOR_VERSION and write the docs/versions/ entry - the version-bump ritual from dev_checklist.md as one command.
---

# Release

Encodes the versioning step from `dev_checklist.md` §5 ("Versioning & Documentation").

1. Read the current value of `TUTOR_VERSION` in `src/agents/orchestrator.py` (currently a class
   constant near the top of the `Orchestrator` class, e.g. `TUTOR_VERSION = "v4.1.0-Decay"`).
2. Ask the user for the new version string if it's not obvious from context (e.g. what changed -
   a suffix like `-Decay` describes the headline feature of that version, not just a number).
3. Update the `TUTOR_VERSION` constant in `src/agents/orchestrator.py`.
4. Write `docs/versions/v<X.Y.Z>_current_state.md` (new file - this repo does not overwrite old
   version docs, each version gets its own file). Match the structure of the existing files in
   that directory: an "Architecture Status" section summarizing what's true of the system as of
   this version, and a "Next Steps" section. Read at least one existing file in
   `docs/versions/` first to match tone/structure - don't invent a new format.
5. Note: as of this skill being written, `TUTOR_VERSION` was already at `v4.1.0-Decay` with no
   corresponding `docs/versions/v4.1.0_current_state.md` - that gap predates this skill and isn't
   something to silently backfill (the actual history of what changed isn't reliably
   reconstructable). Only write the doc for the version you're releasing now.
