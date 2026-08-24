import os

# State file stored in the root of the project
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHEAP_MODE_FILE = os.path.join(PROJECT_ROOT, ".cheap_mode")


def is_cheap_mode() -> bool:
    """
    Check if Cheap Mode is enabled, checking:
    1. Environment variable 'CHEAP_MODE'
    2. File '.cheap_mode' in the project root
    """
    # Environment variable check takes precedence
    env_val = os.environ.get("CHEAP_MODE")
    if env_val is not None:
        return env_val.lower() in ("true", "1")

    # Persistence file check
    if os.path.exists(CHEAP_MODE_FILE):
        try:
            with open(CHEAP_MODE_FILE, encoding="utf-8") as f:
                return f.read().strip().lower() in ("true", "1")
        except Exception:
            pass

    return False


def set_cheap_mode(enabled: bool) -> None:
    """
    Enable or disable Cheap Mode globally by saving to environment
    and writing to the state file in the project root.
    """
    val = "true" if enabled else "false"
    os.environ["CHEAP_MODE"] = val
    try:
        with open(CHEAP_MODE_FILE, "w", encoding="utf-8") as f:
            f.write(val)
    except Exception:
        pass


HYPER_CHEAP_MODEL = "gpt-4.1-nano"


def is_hyper_cheap_mode() -> bool:
    """
    Check if Hyper Cheap Mode is enabled via the 'HYPER_CHEAP_MODE' environment variable.

    Intended for tests/test_conversation_smoke.py: floors every OpenAI model at gpt-4.1-nano
    ($0.10/$0.40 per 1M input/output tokens, verified against OpenAI's pricing page - cheaper
    than regular Cheap Mode's gpt-5.4-nano floor at $0.20/$1.25). Not gpt-5-nano/gpt-5-mini,
    despite being even cheaper on paper: empirically confirmed those reject the
    'presence_penalty' parameter this codebase's generator calls pass, with a 400 error.
    """
    return os.environ.get("HYPER_CHEAP_MODE", "").lower() in ("true", "1")


def get_model_name(original_model: str) -> str:
    """
    Map high-cost models to cheaper versions if Cheap Mode or Hyper Cheap Mode is enabled.
    Hyper Cheap Mode takes precedence over Cheap Mode and floors any OpenAI gpt-* model at
    gpt-5-nano. Otherwise, return the original model.
    """
    if is_hyper_cheap_mode() and "gpt" in original_model.lower():
        return HYPER_CHEAP_MODEL

    if not is_cheap_mode():
        return original_model

    model_name_lower = original_model.lower()

    # 1. High-tier models wind down to gpt-5.4-mini
    if "gpt-5.5-pro" in model_name_lower:
        return "gpt-5.4-mini"
    elif "gpt-5.5" in model_name_lower:
        return "gpt-5.4-mini"

    # 2. Medium/Low-tier models wind down to gpt-5.4-nano
    elif "gpt-5.4-pro" in model_name_lower:
        return "gpt-5.4-nano"
    elif "gpt-5.4-mini" in model_name_lower:
        return "gpt-5.4-nano"
    elif "gpt-5.4" in model_name_lower:
        return "gpt-5.4-nano"
    elif "gpt-4o" in model_name_lower:
        return "gpt-5.4-nano"

    return original_model
