import os
from typing import Any

from openai import OpenAI
from rudderstack.analytics.client import Client

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai.openai import wrap_openai

key = os.getenv("OPENROUTER_API_KEY") or os.environ["OPENAI_API_KEY"]
analytics = Client(
    os.environ["RUDDERSTACK_WRITE_KEY"], host=os.environ["RUDDERSTACK_DATA_PLANE_URL"], sync_mode=True
)
rudderstack.ai.configure(
    analytics=analytics,
    capture_content=True,
    prices={
        os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct:free"): {
            "input_per_mtok": 999,
            "output_per_mtok": 999,
        }
    },
)
client = wrap_openai(
    OpenAI(
        api_key=key,
        base_url=os.getenv(
            "OPENROUTER_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
        ),
    ),
    provider="openrouter",
)
with ai_interaction(
    user_id="example_user",
    anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
    feature="openrouter",
    prompt_text="Say hi",
) as interaction:
    params: dict[str, Any] = {
        "model": os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct:free"),
        "messages": [{"role": "user", "content": "Say hi"}],
    }
    if os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").startswith("https://openrouter.ai"):
        params["usage"] = {"include": True}
    response = client.chat.completions.create(**params)
    interaction.end(response_text=response.choices[0].message.content)
assert interaction.end() is None
rudderstack.ai.flush()
