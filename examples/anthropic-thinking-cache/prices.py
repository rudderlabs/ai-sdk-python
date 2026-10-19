"""USD per 1M tokens for Claude Haiku 4.5, cache writes per TTL; registered in main.py and reused by its test.

https://docs.anthropic.com/en/docs/about-claude/pricing
"""

MODEL = "claude-haiku-4-5"
PRICE = {
    "input_per_mtok": 1,
    "output_per_mtok": 5,
    "cached_input_per_mtok": 0.1,
    "cache_write_per_mtok": 1.25,
    "cache_write_1h_per_mtok": 2,
}
