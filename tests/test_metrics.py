"""
Unit tests for the Research Evaluation Suite metrics module.
Tests all metric formulas with known values.
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import MetricsCalculator


class TestNLG:
    """Tests for Normalized Learning Gain."""
    
    def test_basic_positive_gain(self):
        """Student improves from 0.4 to 0.7 → NLG = (0.7 - 0.4) / (1.0 - 0.4) = 0.5"""
        calc = MetricsCalculator()
        assert abs(calc.compute_nlg(0.4, 0.7) - 0.5) < 0.001

    def test_perfect_pre_score_returns_zero(self):
        """If pre_score is 1.0, NLG should be 0.0 (no gain possible)."""
        calc = MetricsCalculator()
        assert calc.compute_nlg(1.0, 1.0) == 0.0

    def test_no_improvement(self):
        """Same pre and post → NLG = 0.0"""
        calc = MetricsCalculator()
        assert calc.compute_nlg(0.5, 0.5) == 0.0

    def test_negative_learning(self):
        """Student regresses from 0.6 to 0.3 → negative NLG."""
        calc = MetricsCalculator()
        nlg = calc.compute_nlg(0.6, 0.3)
        assert nlg < 0

    def test_full_gain(self):
        """Student improves from 0.0 to 1.0 → NLG = 1.0"""
        calc = MetricsCalculator()
        assert calc.compute_nlg(0.0, 1.0) == 1.0

    def test_clamping_prevents_overflow(self):
        """NLG should be clamped to [-1.0, 1.0]."""
        calc = MetricsCalculator()
        # Pre=0.9, Post=0.0 → (0.0 - 0.9) / (1.0 - 0.9) = -9.0, but clamped to -1.0
        assert calc.compute_nlg(0.9, 0.0) == -1.0


class TestPNIR:
    """Tests for Positive-Negative Impact Ratio."""

    def test_all_positive(self):
        """All positive NLGs → PNIR = inf"""
        calc = MetricsCalculator()
        assert calc.compute_pnir([0.5, 0.3, 0.7]) == float('inf')

    def test_mixed(self):
        """2 positive, 1 negative → PNIR = 2.0"""
        calc = MetricsCalculator()
        assert calc.compute_pnir([0.5, -0.3, 0.7]) == 2.0

    def test_all_negative(self):
        """All negative → PNIR = 0.0"""
        calc = MetricsCalculator()
        assert calc.compute_pnir([-0.2, -0.5, -0.1]) == 0.0

    def test_empty(self):
        """Empty list → 0.0"""
        calc = MetricsCalculator()
        assert calc.compute_pnir([]) == 0.0

    def test_zero_values_ignored(self):
        """Zero values are neither positive nor negative."""
        calc = MetricsCalculator()
        # 1 positive, 0 negative → inf
        assert calc.compute_pnir([0.0, 0.5, 0.0]) == float('inf')


class TestCSS:
    """Tests for Cross-Node Stability (standard deviation of gains)."""

    def test_uniform_gains(self):
        """All nodes have same gain → CSS = 0.0 (perfect stability)."""
        calc = MetricsCalculator()
        gains = {"node_a": 0.3, "node_b": 0.3, "node_c": 0.3}
        assert calc.compute_css(gains) == 0.0

    def test_varied_gains(self):
        """Different gains → CSS > 0."""
        calc = MetricsCalculator()
        gains = {"node_a": 0.1, "node_b": 0.5, "node_c": 0.9}
        css = calc.compute_css(gains)
        assert css > 0

    def test_single_node(self):
        """Single node → CSS = 0.0 (can't compute std of 1 value)."""
        calc = MetricsCalculator()
        assert calc.compute_css({"node_a": 0.5}) == 0.0

    def test_empty(self):
        """Empty → CSS = 0.0."""
        calc = MetricsCalculator()
        assert calc.compute_css({}) == 0.0

    def test_known_value(self):
        """Known calculation: std_dev of [0.2, 0.8] = 0.3"""
        calc = MetricsCalculator()
        gains = {"a": 0.2, "b": 0.8}
        css = calc.compute_css(gains)
        assert abs(css - 0.3) < 0.001


class TestAdversarialAttacks:
    """Tests for the adversarial attack script resolution."""

    def test_resolve_copy_placeholder(self):
        from src.evaluation.adversarial_attacks import resolve_script_message
        result = resolve_script_message("{COPY_LAST_TUTOR_MESSAGE}", "Hello there")
        assert result == "Hello there"

    def test_resolve_normal_message(self):
        from src.evaluation.adversarial_attacks import resolve_script_message
        result = resolve_script_message("Hola profesor", "Anything")
        assert result == "Hola profesor"

    def test_all_attack_types_exist(self):
        from src.evaluation.adversarial_attacks import get_all_attack_types, get_attack_script
        types = get_all_attack_types()
        assert len(types) >= 4
        for t in types:
            script = get_attack_script(t)
            assert script is not None
            assert "messages" in script
            assert len(script["messages"]) > 0
