"""USD per 1M tokens for Claude Haiku 4.5 on each cloud; registered in main.py and reused by its test.

Check your cloud's price list: Bedrock and Vertex AI bill Anthropic models themselves.
"""

MODEL = "claude-haiku-4-5"
PRICE = {
    "input_per_mtok": 1,
    "output_per_mtok": 5,
    "cached_input_per_mtok": 0.1,
    "cache_write_per_mtok": 1.25,
}
