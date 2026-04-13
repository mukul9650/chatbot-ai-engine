"""Provider detection from model name."""

_ANTHROPIC_PREFIXES = ("claude",)


def get_provider(model: str) -> str:
    """Return 'anthropic' or 'openai' based on the model name."""
    lower = model.lower()
    if any(lower.startswith(p) for p in _ANTHROPIC_PREFIXES):
        return "anthropic"
    return "openai"


def is_anthropic(model: str) -> bool:
    return get_provider(model) == "anthropic"
