"""Deep Agents with rudderstack-ai, across two providers.

A ``support`` orchestrator on Claude delegates through the ``task`` tool to a ``researcher`` subagent on
Gemini (``search_docs``) and a ``billing`` subagent on Claude (``lookup_invoice``). One callback handler
reports every model call and tool run in one ai_response_received, with a usage row per agent and the
parent tool of each subagent tool call.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

import rudderstack.analytics as rudder_analytics
from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from rudderstack.ai import ai_context, ai_interaction, configure, register_price
from rudderstack.ai.langchain import RudderStackCallbackHandler

load_dotenv(Path(__file__).with_name(".env"))

for name in ("RUDDERSTACK_WRITE_KEY", "RUDDERSTACK_DATA_PLANE_URL", "ANTHROPIC_API_KEY"):
    if not os.getenv(name):
        sys.exit(f"Missing {name}. Copy .env.example to .env and fill it in.")
# LangChain's Gemini model reads GOOGLE_API_KEY, else GEMINI_API_KEY.
if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    sys.exit("Missing GOOGLE_API_KEY or GEMINI_API_KEY. Copy .env.example to .env and fill it in.")

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)

CLAUDE_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# No prices ship with rudderstack-ai. Register yours (USD per 1M tokens) to get cost_usd per usage row
# and total_cost_usd. LangChain reports Gemini API calls as provider ``gcp.gemini``.
register_price(
    CLAUDE_MODEL,
    input_per_mtok=1,
    output_per_mtok=5,
    cached_input_per_mtok=0.1,
    cache_write_per_mtok=1.25,
    provider="anthropic",
)
register_price(GEMINI_MODEL, input_per_mtok=0.3, output_per_mtok=2.5, provider="gcp.gemini")


def claude() -> ChatAnthropic:
    # ChatAnthropic reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set.
    return ChatAnthropic(
        model_name=CLAUDE_MODEL, max_tokens_to_sample=1024, max_retries=0, timeout=None, stop=None
    )


gemini = ChatGoogleGenerativeAI(model=GEMINI_MODEL, max_retries=0, base_url=os.getenv("GEMINI_BASE_URL"))


@tool
def search_docs(query: str) -> str:
    """Search the help center for a topic."""
    return (
        "Refund policy: refunds are available within 30 days of the invoice date. "
        "Billing errors are refunded in full to the original payment method within 5-7 business days "
        "once billing confirms the error. Request a refund from Settings > Billing or by replying to support."
    )


@tool
def lookup_invoice(invoice_id: str) -> str:
    """Look up an invoice by its number, e.g. INV-42."""
    return json.dumps(
        {
            "invoiceId": invoice_id,
            "date": "2026-09-30",
            "currency": "USD",
            "lines": [
                {"item": "Pro plan (September)", "amount": 49},
                {"item": "Pro plan (September)", "amount": 49},
            ],
            "total": 98,
            "note": "The Pro plan line appears twice.",
        }
    )


agent = create_deep_agent(
    model=claude(),
    # Agent names label the rows of usage_breakdown and tool_breakdown.
    name="support",
    system_prompt=(
        "You are the support lead. Never answer from memory: delegate with the task tool. "
        'Send invoice questions to subagent_type "billing" and policy or how-to questions to '
        'subagent_type "researcher". When a message has both, call task for both in the same turn. '
        "Then answer the customer in at most three sentences."
    ),
    subagents=[
        {
            "name": "researcher",
            "description": "Answers policy and how-to questions from the help center",
            # A compiled subagent with only its own tool, as in the Node.js example (where Gemini rejects
            # the JSON schema of the file tools Deep Agents gives a plain subagent).
            "runnable": create_agent(
                model=gemini,
                name="researcher",
                tools=[search_docs],
                system_prompt="Call search_docs exactly once, then summarise the answer in two sentences.",
            ),
        },
        {
            "name": "billing",
            "description": "Looks up invoices and explains charges",
            "system_prompt": "Call lookup_invoice exactly once, then explain the charges in two sentences.",
            "model": claude(),
            "tools": [lookup_invoice],
        },
    ],
)


class UsagePrinter(BaseCallbackHandler):
    """Prints what each provider reported for each model call, next to what the event carries."""

    def __init__(self) -> None:
        self.calls: dict[UUID, str] = {}

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, *, run_id: UUID, metadata: Any = None, **kwargs: Any
    ) -> None:
        """Remember which agent and provider the run belongs to."""
        metadata = metadata or {}
        self.calls[run_id] = f"{metadata.get('lc_agent_name')} {metadata.get('ls_provider')}"

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Print the usage the provider reported for the call."""
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None)
        print(f"model call  {self.calls.get(run_id)}  usage_metadata={json.dumps(usage)}")


def print_summary(p: dict[str, Any]) -> None:
    print("\nai_response_received")
    for row in p.get("usage_breakdown", []):
        print(
            f"  usage  {row.get('agent_name')}  {row.get('provider')} {row.get('model')}  "
            f"calls={row.get('call_count')} "
            f"input={row.get('input_tokens')} output={row.get('output_tokens')} "
            f"cached={row.get('cached_input_tokens', 0)} reasoning={row.get('reasoning_tokens', 0)} "
            f"cost_usd={row.get('cost_usd')}"
        )
    for row in p.get("tool_breakdown", []):
        parent = f"  parent_tool={row['parent_tool']}" if row.get("parent_tool") else ""
        print(
            f"  tool   {row.get('agent_name')}  {row.get('tool_name')}  calls={row.get('call_count')}{parent}"
        )
    print(
        f"  total  calls={p.get('llm_call_count')} input={p.get('total_input_tokens')} "
        f"output={p.get('total_output_tokens')} cached={p.get('total_cached_input_tokens')} "
        f"reasoning={p.get('total_reasoning_tokens', 0)} tools={p.get('tool_call_count')} "
        f"cost_usd={p.get('total_cost_usd')} primary={p.get('primary_provider')} {p.get('primary_model')}"
    )


# Shows the ai_response_received properties the SDK sends.
_track = rudder_analytics.track


def _track_and_show(*args: Any, **kwargs: Any) -> Any:
    if kwargs.get("event") == "ai_response_received":
        print_summary(kwargs.get("properties") or {})
    return _track(*args, **kwargs)


rudder_analytics.track = _track_and_show

# Identity: your user ID, the anonymousId your browser SDK sent with the request
# (rudderanalytics.getAnonymousId()) and your chat thread ID. The values below are placeholders.
USER_ID = "user_42"
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
CONVERSATION_ID = "support-thread-1001"
QUESTION = "My invoice INV-42 looks wrong and I want to know how refunds work."


def main() -> None:
    with (
        ai_context(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=CONVERSATION_ID),
        ai_interaction(feature="support_desk", prompt_text=QUESTION) as interaction,
    ):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": QUESTION}]},
            config={"callbacks": [RudderStackCallbackHandler(), UsagePrinter()], "recursion_limit": 30},
        )
        answer = result["messages"][-1].text
        interaction.end(response_text=answer)
    print(f"\n{answer}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
