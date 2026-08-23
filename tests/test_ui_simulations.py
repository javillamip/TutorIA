"""
Tests for the Run Simulations UI page (src/ui/pages/3_Run_Simulations.py).

Strategy: Patch EpistemicSimulatedStudent and Orchestrator entirely so no
LLM calls are made. Validate that:
  - The form renders correctly (archetype selectbox, turns slider, TAU input).
  - After form submission, the onboarding turn (Turno 0) is shown.
  - Errors inside the simulation loop are caught and shown via st.error.

Note on form submission in AppTest (Streamlit 1.57):
  st.form_submit_button renders as a regular button in the element tree.
  Access it via at.button[0].click().
"""
import pytest
from unittest.mock import patch, MagicMock
from streamlit.testing.v1 import AppTest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_ess(response: str = "Respuesta del estudiante simulado."):
    mock_ess = MagicMock()
    mock_ess.archetype = "Fact-Collector"
    mock_ess.interact.return_value = {
        "response": response,
        "pruned_leakage": None,
        "unlocked_concepts": None,
    }
    return mock_ess


def _make_mock_orchestrator(action: str = "SOCRATIC_QUESTION"):
    mock_orch = MagicMock()
    mock_orch._get_active_node.return_value = {"id": "n1"}
    mock_orch.dag = [{"id": "n1"}, {"id": "n2"}]
    mock_orch.bkt.get_mastery_prob.return_value = 0.0
    mock_orch._get_chat_history.return_value = ""
    mock_orch.process_student_message.return_value = {
        "tutor_response": "Pregunta socrática del tutor.",
        "mastery_prob": 0.33,
        "mdp_action": action,
        "eval_correct": "Neutral",
    }
    return mock_orch


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRunSimulationsForm:

    def test_simulations_page_loads(self):
        """The page must load without exceptions."""
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert not at.exception

    def test_simulations_page_title(self):
        """The page title must mention 'Simulador'."""
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert any("Simulador" in t.value for t in at.title)

    def test_sticky_header_rendered_on_initial_load(self):
        """
        The sticky progress header must render even BEFORE the form is submitted
        (idle state: '—' node, 0% progress). This ensures the bar is always
        visible regardless of simulation state.
        """
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert not at.exception
        all_html = " ".join(m.value for m in at.markdown)
        # The idle header should render with the dash placeholder and 0% progress
        assert "custom-sticky-header" in all_html, (
            "Expected sticky header HTML to be rendered on initial page load"
        )
        assert "Tema activo" in all_html, "Expected 'Tema activo' label in idle header"

    def test_sticky_header_positioned_below_streamlit_toolbar(self):
        """
        The CSS must use top: 58px (not top: 0px), to ensure the bar sits
        BELOW Streamlit's own 58px header and is not hidden behind it.
        """
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        all_html = " ".join(m.value for m in at.markdown)
        assert "top: 58px" in all_html, (
            "Sticky header must use top: 58px to sit below Streamlit's toolbar, not top: 0"
        )
        assert "top: 0;" not in all_html or "top: 0" not in all_html.split("custom-sticky-header")[1][:200], (
            "Sticky header must NOT use top: 0 — it would be hidden behind Streamlit's toolbar"
        )

    def test_simulations_form_has_archetype_selector(self):
        """Form must render an archetype selectbox."""
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert len(at.selectbox) >= 1, "Expected at least one selectbox for archetype"
        options = at.selectbox[0].options
        assert "Fact-Collector" in options
        assert "Gaslighter" in options

    def test_simulations_form_has_turns_slider(self):
        """Form must render a slider for max turns."""
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert len(at.slider) >= 1, "Expected a slider for max turns"

    def test_simulations_form_has_tau_input_with_default(self):
        """Form must render a text_input for TAU ID with default '05-027'."""
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert len(at.text_input) >= 1, "Expected a text_input for TAU ID"
        assert at.text_input[0].value == "05-027"


class TestRunSimulationsExecution:

    def test_simulation_onboarding_turn_shown_on_submit(self):
        """
        After submitting the form, the onboarding turn (Turno 0) and the
        mocked tutor GREETING response must appear in the rendered output.
        """
        mock_orch = _make_mock_orchestrator(action="GREETING")
        mock_orch.process_student_message.return_value = {
            "tutor_response": "¡Bienvenido al tutor!",
            "mastery_prob": 0.0,
            "mdp_action": "GREETING",
            "eval_correct": "Neutral",
        }
        mock_ess = _make_mock_ess()

        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=mock_orch),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=mock_ess),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()
            # Submit the form: in AppTest 1.57 form_submit_button is accessed via at.button
            at.button[0].click().run()

        all_md = " ".join(m.value for m in at.markdown)
        assert "Turno 0" in all_md, "Expected 'Turno 0' onboarding label in output"
        assert "¡Bienvenido al tutor!" in all_md, "Expected tutor GREETING response in output"

    def test_simulation_error_handled_gracefully(self):
        """
        If the Orchestrator raises during a turn, the error must be caught
        and displayed via st.error — not bubble up as an unhandled exception.
        """
        mock_orch = _make_mock_orchestrator()
        # First call (onboarding) succeeds; second call raises
        mock_orch.process_student_message.side_effect = [
            {
                "tutor_response": "¡Hola!",
                "mastery_prob": 0.0,
                "mdp_action": "GREETING",
                "eval_correct": "Neutral",
            },
            RuntimeError("Simulated backend failure"),
        ]
        mock_ess = _make_mock_ess()

        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=mock_orch),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=mock_ess),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()
            at.button[0].click().run()

        # Page must NOT raise an unhandled exception
        assert not at.exception, f"Unexpected exception: {at.exception}"
        # An st.error element must be present
        assert len(at.error) >= 1, "Expected st.error to be displayed on backend failure"
        error_text = " ".join(e.value for e in at.error)
        assert "Simulated backend failure" in error_text or "Error" in error_text


class TestRunSimulationsImports:
    """
    Regression tests for the sys.path / import bug.

    Root cause: the original code used only 3 `os.path.dirname` calls, which
    resolved to `src/` instead of the project root. `from src.agents...` then
    raised ModuleNotFoundError because `src` is not a package inside itself.

    Fix: use 4 `os.path.dirname` calls (pages→ui→src→project_root), matching
    the pattern in 2_Live_Chat.py.
    """

    def test_page_loads_without_module_not_found_error(self):
        """
        The page must NOT raise ModuleNotFoundError for 'src'.
        This is the exact error that occurred in production when sys.path only
        contained the `src/` directory instead of the project root.
        """
        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            at = AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        module_errors = [
            e for e in at.exception
            if "No module named" in str(e.message) or "ModuleNotFoundError" in str(e.message)
        ]
        assert not module_errors, (
            f"ModuleNotFoundError on page load — sys.path is incorrect: "
            f"{[e.message for e in module_errors]}"
        )

    def test_project_root_on_sys_path(self):
        """
        After the page executes its path setup, the project root (containing
        the `src/` package) must be present on sys.path.
        """
        import sys
        import os

        page_file = os.path.abspath("src/ui/pages/3_Run_Simulations.py")
        expected_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(page_file))))

        with (
            patch("src.agents.orchestrator.Orchestrator", return_value=_make_mock_orchestrator()),
            patch("src.agents.simulated_student.EpistemicSimulatedStudent", return_value=_make_mock_ess()),
        ):
            AppTest.from_file("src/ui/pages/3_Run_Simulations.py").run()

        assert expected_root in sys.path, (
            f"Project root '{expected_root}' not found in sys.path after page load. "
            f"Imports like `from src.agents...` will fail in MPA mode."
        )
