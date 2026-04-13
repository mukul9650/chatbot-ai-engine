"""Model pricing lookup for computing USD cost per API call.

Prices are per 1M tokens (USD).
Source: https://platform.openai.com/docs/pricing
"""

COST_PER_1M_TOKENS: dict[str, dict[str, float]] = {
    # GPT-4.1 family — https://platform.openai.com/docs/models/gpt-4.1
    "gpt-4.1":                {"input": 2.00,  "output": 8.00},
    "gpt-4.1-mini":           {"input": 0.40,  "output": 1.60},
    "gpt-4.1-nano":           {"input": 0.10,  "output": 0.40},
    # GPT-4o family — https://platform.openai.com/docs/models/gpt-4o
    "gpt-4o":                 {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":            {"input": 0.15,  "output": 0.60},
    # Embedding models
    "text-embedding-3-small": {"input": 0.02,  "output": 0.0},
    "text-embedding-3-large": {"input": 0.13,  "output": 0.0},
}

_DEFAULT_RATES = {"input": 2.50, "output": 10.00}


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = COST_PER_1M_TOKENS.get(model, _DEFAULT_RATES)
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000
