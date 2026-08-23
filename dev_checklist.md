# TutorIA Development Checklist

**MANDATORY**: ALWAYS go through this checklist before considering a feature "finished" and committing code.

## 1. Testing Rigor
- [ ] **Run Unit Tests**: Execute `make test` locally. Ensure ALL tests pass with an `Exit code 0`.
- [ ] **Update Tests**: If you modified core logic (e.g., changing LLM orchestrators, modifying Pydantic schemas, or adding new models like `judge_llm`), you **MUST** update the corresponding tests in the `tests/` directory.
- [ ] **Add New Tests**: If you added a new feature or edge-case handling, write a new unit test for it.

## 2. Simulations & Audits (If changing Prompts or LLM Logic)
- [ ] **Actionability Audit**: Run `python src/simulation/audits/test_actionability.py` to ensure the tutor isn't getting stuck in infinite Socratic loops or generating "Conversation Stoppers".
- [ ] **Long Horizon Audit**: Run `python src/simulation/audits/test_long_horizon.py` to verify epistemic consistency over multiple turns and prevent knowledge leakage.

## 3. Versioning & Documentation
- [ ] **Bump Version**: Update `TUTOR_VERSION` in `src/agents/orchestrator.py`.
- [ ] **Update Docs**: Increment the system version in `docs/versions/v1.0.0_current_state.md` and log a brief summary of the changes.

## 4. Final Review
- [ ] **Cost Check**: Verify that your new features are properly logging and calculating their token costs (especially if using fallback or multiple LLM calls).
- [ ] **No Hardcoded Data**: Ensure there are no leftover hardcoded `session_id`s or mock data in production code.
