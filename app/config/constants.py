"""App-wide constants (non-env)."""

# Retrieval
DEFAULT_TOP_K = 5
MAX_TOP_K = 50

# Rate limiting (defaults; can be overridden by config later)
RATE_LIMIT_WINDOW_SEC = 60
RATE_LIMIT_MAX_PER_WINDOW = 100
