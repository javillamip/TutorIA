import os
import sys
from unittest.mock import mock_open, patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.cheap_mode import get_model_name, is_cheap_mode, is_hyper_cheap_mode, set_cheap_mode
from src.utils.pricing import calculate_cost


class MockTokenCounter:
    def __init__(self, prompt_tokens, completion_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_cost = 0.0


def test_is_cheap_mode_env_override():
    """Test that environment variables take precedence in determining Cheap Mode."""
    with patch.dict(os.environ, {"CHEAP_MODE": "true"}):
        assert is_cheap_mode() is True

    with patch.dict(os.environ, {"CHEAP_MODE": "false"}):
        assert is_cheap_mode() is False

    with patch.dict(os.environ, {"CHEAP_MODE": "1"}):
        assert is_cheap_mode() is True

    with patch.dict(os.environ, {"CHEAP_MODE": "0"}):
        assert is_cheap_mode() is False


def test_is_cheap_mode_file_fallback():
    """Test that if the environment variable is not set, it reads the .cheap_mode file."""
    with patch.dict(os.environ, {}, clear=True):
        # Mock file exists and has "true"
        with patch("os.path.exists", return_value=True):
            with patch("builtins.open", mock_open(read_data="true")):
                assert is_cheap_mode() is True

        # Mock file exists and has "false"
        with patch("os.path.exists", return_value=True):
            with patch("builtins.open", mock_open(read_data="false")):
                assert is_cheap_mode() is False

        # Mock file does not exist
        with patch("os.path.exists", return_value=False):
            assert is_cheap_mode() is False


def test_set_cheap_mode():
    """Test that setting cheap mode writes to environment and file."""
    with patch("builtins.open", mock_open()) as mocked_file:
        set_cheap_mode(True)
        assert os.environ["CHEAP_MODE"] == "true"
        mocked_file().write.assert_called_once_with("true")

    with patch("builtins.open", mock_open()) as mocked_file:
        set_cheap_mode(False)
        assert os.environ["CHEAP_MODE"] == "false"
        mocked_file().write.assert_called_once_with("false")


def test_get_model_name_standard():
    """Test that model name is returned unchanged when cheap mode is off."""
    with patch("src.utils.cheap_mode.is_cheap_mode", return_value=False):
        assert get_model_name("gpt-5.5") == "gpt-5.5"
        assert get_model_name("gpt-5.4") == "gpt-5.4"
        assert get_model_name("gpt-5.4-mini") == "gpt-5.4-mini"


def test_get_model_name_cheap_mode():
    """Test that model name is mapped correctly when cheap mode is on."""
    with patch("src.utils.cheap_mode.is_cheap_mode", return_value=True):
        # gpt-5.5 / gpt-5.5-pro -> gpt-5.4-mini
        assert get_model_name("gpt-5.5") == "gpt-5.4-mini"
        assert get_model_name("gpt-5.5-pro") == "gpt-5.4-mini"

        # gpt-5.4 / gpt-5.4-pro / gpt-5.4-mini / gpt-4o -> gpt-5.4-nano
        assert get_model_name("gpt-5.4") == "gpt-5.4-nano"
        assert get_model_name("gpt-5.4-pro") == "gpt-5.4-nano"
        assert get_model_name("gpt-5.4-mini") == "gpt-5.4-nano"
        assert get_model_name("gpt-4o") == "gpt-5.4-nano"

        # Other models should be unaffected
        assert get_model_name("other-model") == "other-model"


def test_is_hyper_cheap_mode_env():
    """Hyper Cheap Mode is controlled purely by the HYPER_CHEAP_MODE env var."""
    with patch.dict(os.environ, {"HYPER_CHEAP_MODE": "true"}):
        assert is_hyper_cheap_mode() is True
    with patch.dict(os.environ, {"HYPER_CHEAP_MODE": "1"}):
        assert is_hyper_cheap_mode() is True
    with patch.dict(os.environ, {"HYPER_CHEAP_MODE": "false"}):
        assert is_hyper_cheap_mode() is False
    with patch.dict(os.environ, {}, clear=True):
        assert is_hyper_cheap_mode() is False


def test_get_model_name_hyper_cheap_mode():
    """Hyper Cheap Mode floors every OpenAI model at gpt-4.1-nano, the cheapest verified tier -
    and takes precedence over regular Cheap Mode regardless of its state."""
    with patch("src.utils.cheap_mode.is_hyper_cheap_mode", return_value=True):
        with patch("src.utils.cheap_mode.is_cheap_mode", return_value=False):
            assert get_model_name("gpt-5.5-pro") == "gpt-4.1-nano"
            assert get_model_name("gpt-5.4") == "gpt-4.1-nano"
            assert get_model_name("gpt-5.4-nano") == "gpt-4.1-nano"
            assert get_model_name("gpt-4o") == "gpt-4.1-nano"

        # Takes precedence even when regular Cheap Mode is also on.
        with patch("src.utils.cheap_mode.is_cheap_mode", return_value=True):
            assert get_model_name("gpt-5.5-pro") == "gpt-4.1-nano"

        # Non-OpenAI models are left untouched, same as regular Cheap Mode's behavior.
        assert get_model_name("claude-sonnet-4-6") == "claude-sonnet-4-6"


def test_pricing_calculation():
    """Test that calculate_cost calculates correctly for all models including new ones."""
    cb = MockTokenCounter(prompt_tokens=1000000, completion_tokens=1000000)  # 1M tokens each

    # gpt-5.5-pro: $30.00 input, $180.00 output
    assert calculate_cost("gpt-5.5-pro", cb) == 210.0

    # gpt-5.5: $5.00 input, $30.00 output
    assert calculate_cost("gpt-5.5", cb) == 35.0

    # gpt-5.4-pro: $30.00 input, $180.00 output
    assert calculate_cost("gpt-5.4-pro", cb) == 210.0

    # gpt-5.4-mini: $0.75 input, $4.50 output
    assert calculate_cost("gpt-5.4-mini", cb) == 5.25

    # gpt-5.4-nano: $0.20 input, $1.25 output
    assert pytest.approx(calculate_cost("gpt-5.4-nano", cb)) == 1.45

    # gpt-5.4: $2.50 input, $15.00 output
    assert calculate_cost("gpt-5.4", cb) == 17.50

    # gpt-4o: $5.00 input, $15.00 output
    assert calculate_cost("gpt-4o", cb) == 20.0

    # gpt-4.1-nano (hyper cheap mode target - verified against OpenAI's pricing page and
    # empirically confirmed to support presence_penalty, unlike the gpt-5/gpt-5-mini
    # line, 2026-08-24): $0.10 input, $0.40 output
    assert pytest.approx(calculate_cost("gpt-4.1-nano", cb)) == 0.50
