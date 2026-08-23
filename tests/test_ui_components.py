"""
Unit tests for src/ui/components.py.

Tests cover:
  - _format_node_id: underscore removal, Spanish accent restoration,
    title-casing, and passthrough for special values.
  - _dynamic_font_size: correct size tier for short / medium / long labels.
  - render_sticky_header: correct HTML output, wrapping CSS, compact bar width,
    font size injected, and top: 58px positioning.
"""
import pytest
import sys
import os

# Ensure project root on path for direct import
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.ui.components import _format_node_id, _dynamic_font_size, render_sticky_header


# ── _format_node_id ───────────────────────────────────────────────────────────

class TestFormatNodeId:

    def test_underscores_replaced_with_spaces(self):
        result = _format_node_id("Contexto_Leccion_05_027")
        assert "_" not in result, f"Underscores must be replaced, got: {result!r}"

    def test_known_spanish_word_gets_accent(self):
        result = _format_node_id("Contexto_Leccion_05_027")
        assert "Lección" in result, f"Expected 'Lección', got: {result!r}"

    def test_evaluacion_gets_accent(self):
        result = _format_node_id("Evaluacion_Final")
        assert "Evaluación" in result, f"Expected 'Evaluación', got: {result!r}"

    def test_title_case_applied(self):
        result = _format_node_id("el_desarrollo_de_la_burguesia")
        # Each word should start with a capital
        words = result.split()
        for w in words:
            assert w[0].isupper(), f"Word {w!r} should be title-cased in {result!r}"

    def test_passthrough_dash_placeholder(self):
        assert _format_node_id("—") == "—"

    def test_passthrough_na(self):
        assert _format_node_id("N/A") == "N/A"

    def test_passthrough_empty(self):
        assert _format_node_id("") == ""

    def test_no_underscores_in_output(self):
        for raw in [
            "Contexto_Leccion_05_027",
            "Introduccion_Capitalismo",
            "Ejercicio_1_Evaluacion",
        ]:
            assert "_" not in _format_node_id(raw), f"Underscore found in output for {raw!r}"


# ── _dynamic_font_size ────────────────────────────────────────────────────────

class TestDynamicFontSize:

    def test_short_label_gets_largest_font(self):
        size = _dynamic_font_size("Contexto")        # 8 chars
        assert size == "0.82em"

    def test_medium_label_gets_medium_font(self):
        size = _dynamic_font_size("Contexto Lección 05 027")  # 23 chars
        assert size == "0.72em"

    def test_long_label_gets_small_font(self):
        size = _dynamic_font_size("El Desarrollo De La Burguesía")  # ~29 chars
        assert size == "0.72em"

    def test_very_long_label_gets_smallest_font(self):
        size = _dynamic_font_size("A" * 55)
        assert size == "0.54em"

    def test_boundary_exactly_20_chars(self):
        assert _dynamic_font_size("A" * 20) == "0.82em"

    def test_boundary_exactly_21_chars(self):
        assert _dynamic_font_size("A" * 21) == "0.72em"

    def test_boundary_exactly_35_chars(self):
        assert _dynamic_font_size("A" * 35) == "0.72em"

    def test_boundary_exactly_36_chars(self):
        assert _dynamic_font_size("A" * 36) == "0.62em"

    def test_boundary_exactly_50_chars(self):
        assert _dynamic_font_size("A" * 50) == "0.62em"

    def test_boundary_exactly_51_chars(self):
        assert _dynamic_font_size("A" * 51) == "0.54em"


# ── render_sticky_header HTML output ─────────────────────────────────────────

class TestRenderStickyHeaderHTML:
    """
    Calls render_sticky_header in a headless context (mocking st.markdown)
    and inspects the generated HTML string directly.
    """

    def _capture_html(self, node_id, pct=0.0, mastered=0, total=10):
        """Run render_sticky_header and capture the injected HTML."""
        from unittest.mock import patch, MagicMock
        captured = {}
        with patch("src.ui.components.st") as mock_st:
            render_sticky_header(node_id, pct, mastered, total)
            assert mock_st.markdown.called, "st.markdown must be called"
            captured["html"] = mock_st.markdown.call_args[0][0]
        return captured["html"]

    def test_top_58px_positioning(self):
        html = self._capture_html("n1")
        assert "top: 58px" in html, "Header must be positioned at top: 58px"

    def test_progress_bar_compact_width(self):
        html = self._capture_html("n1")
        assert "220px" in html, "Progress bar container should be 220px (compact)"

    def test_topic_text_wraps_not_nowrap(self):
        html = self._capture_html("Contexto_Leccion_05_027")
        assert "white-space: nowrap" not in html, (
            "Topic text must NOT use nowrap — it should be allowed to wrap"
        )
        assert "white-space: normal" in html, "Topic text must use white-space: normal to allow wrapping"

    def test_node_id_formatted_no_underscores(self):
        html = self._capture_html("Contexto_Leccion_05_027")
        # The display text inside the HTML must not contain the raw underscore form
        # (but CSS class names with underscores are fine)
        display_section = html.split("topic-text")[1].split("</div>")[0] if "topic-text" in html else ""
        assert "Contexto_Leccion" not in display_section, (
            "Raw underscore node ID must not appear in the rendered topic-text"
        )

    def test_accent_in_rendered_html(self):
        html = self._capture_html("Contexto_Leccion_05_027")
        assert "Lección" in html, "Spanish accent must appear in rendered HTML"

    def test_dynamic_font_size_injected(self):
        """Long node ID must produce a smaller font-size than a short one."""
        html_short = self._capture_html("n1")            # very short → 0.82em
        html_long  = self._capture_html("A" * 55)        # very long  → 0.54em
        assert "0.82em" in html_short
        assert "0.54em" in html_long

    def test_progress_bar_fill_width_reflects_pct(self):
        html = self._capture_html("n1", pct=42.5)
        assert "42.5%" in html, "Fill width must match the given progress percentage"

    def test_height_is_compact(self):
        html = self._capture_html("n1")
        assert "height: 44px" in html, "Header height should be compact (44px)"

    def test_line_clamp_applied(self):
        html = self._capture_html("Contexto_Leccion_05_027")
        assert "-webkit-line-clamp: 2" in html, "Topic text should clamp at 2 lines"


class TestRenderCheapModeToggle:
    """Test that render_cheap_mode_toggle calls the right st.sidebar functions."""

    def test_sidebar_calls_toggle_and_subheader(self):
        from unittest.mock import patch
        from src.ui.components import render_cheap_mode_toggle

        with patch("src.ui.components.st") as mock_st:
            render_cheap_mode_toggle()
            assert mock_st.sidebar.markdown.called
            assert mock_st.sidebar.subheader.called
            assert mock_st.sidebar.toggle.called
