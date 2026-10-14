import os

import litellm
from rudderstack.analytics.client import Client

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai.litellm import instrument_litellm

analytics = Client(
    os.environ["RUDDERSTACK_WRITE_KEY"], host=os.environ["RUDDERSTACK_DATA_PLANE_URL"], sync_mode=True
)
rudderstack.ai.configure(analytics=analytics, capture_content=True)
instrument_litellm()
with ai_interaction(
    user_id="example_user",
    anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
    feature="litellm",
    prompt_text="Say hi",
) as interaction:
    response = litellm.completion(
        model=os.getenv("LITELLM_MODEL", "openai/mock-overloaded"),
        api_base=os.getenv("LITELLM_PROXY_URL", os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:4000/v1")),
        api_key=os.getenv("LITELLM_API_KEY", os.getenv("OPENAI_API_KEY", "local")),
        messages=[{"role": "user", "content": "Say hi"}],
        fallbacks=[os.getenv("LITELLM_FALLBACK_MODEL", "openai/gpt-4o-mini")],
        num_retries=0,
    )
    interaction.end(response_text=response.choices[0].message.content)
rudderstack.ai.flush()
