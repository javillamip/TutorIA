def calculate_cost(model_name: str, cb) -> float:
    """
    Calculates the exact cost based on the token usage and the pricing table.
    """
    prompt_tokens = cb.prompt_tokens
    completion_tokens = cb.completion_tokens

    model_name_lower = model_name.lower()

    # 1. GPT-5.5 models
    if "gpt-5.5-pro" in model_name_lower:
        # Input: $30.00 / 1M, Output: $180.00 / 1M
        return (prompt_tokens * 30.0 / 1000000) + (completion_tokens * 180.0 / 1000000)
    elif "gpt-5.5" in model_name_lower:
        # Input: $5.00 / 1M, Output: $30.00 / 1M
        return (prompt_tokens * 5.0 / 1000000) + (completion_tokens * 30.0 / 1000000)

    # 2. GPT-5.4 models
    elif "gpt-5.4-pro" in model_name_lower:
        # Input: $30.00 / 1M, Output: $180.00 / 1M
        return (prompt_tokens * 30.0 / 1000000) + (completion_tokens * 180.0 / 1000000)
    elif "gpt-5.4-mini" in model_name_lower:
        # Input: $0.75 / 1M, Output: $4.50 / 1M
        return (prompt_tokens * 0.75 / 1000000) + (completion_tokens * 4.50 / 1000000)
    elif "gpt-5.4-nano" in model_name_lower:
        # Input: $0.20 / 1M, Output: $1.25 / 1M
        return (prompt_tokens * 0.20 / 1000000) + (completion_tokens * 1.25 / 1000000)
    elif "gpt-5.4" in model_name_lower:
        # Input: $2.50 / 1M, Output: $15.00 / 1M
        return (prompt_tokens * 2.50 / 1000000) + (completion_tokens * 15.0 / 1000000)

    # 2b. GPT-4.1 nano (Hyper Cheap Mode target - verified against OpenAI's pricing page;
    # cheaper gpt-5-nano/gpt-5-mini were ruled out for not supporting presence_penalty)
    elif "gpt-4.1-nano" in model_name_lower:
        # Input: $0.10 / 1M, Output: $0.40 / 1M
        return (prompt_tokens * 0.10 / 1000000) + (completion_tokens * 0.40 / 1000000)

    # 3. Standard GPT-4o
    elif "gpt-4o" in model_name_lower:
        return (prompt_tokens * 5.0 / 1000000) + (completion_tokens * 15.0 / 1000000)

    # Fallback to langchain's internal calculation
    if cb.total_cost > 0.0:
        return cb.total_cost

    return 0.0
