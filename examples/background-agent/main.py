"""Background agent: a scheduled job that triages alerts with Claude, one sub-task per alert.

No user is waiting on an answer: the run is ``system``-triggered, its ``userId`` stays unset, and the
human it works for goes in ``on_behalf_of``. Each sub-task is chained to the run by
``parent_interaction_id`` and shares its ``conversation_id``.
"""

import os
import sys
from pathlib import Path

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic
from dotenv import load_dotenv

from rudderstack.ai import ai_task, configure, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
register_price(
    "claude-haiku-4-5",
    input_per_mtok=1,
    output_per_mtok=5,
    cached_input_per_mtok=0.1,
    cache_write_per_mtok=1.25,
    provider="anthropic",
)

client = wrap_anthropic(Anthropic())  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
ACCOUNT_ID = "acme-workspace"  # the customer the job runs for
OWNER = "user_42"  # the human who set up the job

ALERTS = ["Checkout error rate rose from 0.2% to 4% after the 14:00 deploy."]


def ask(prompt: str) -> str:
    message = client.messages.create(
        model=MODEL, max_tokens=256, messages=[{"role": "user", "content": prompt}]
    )
    return "".join(block.text for block in message.content if block.type == "text")


def triage(alert: str) -> str:
    # Nested: parent_interaction_id, conversation_id, account and owner come from the run.
    with ai_task("alert-summary", flush=False) as task:
        summary = ask(f"Summarise this alert in one sentence and rate its severity: {alert}")
        task.end(response_text=summary)
    return summary


def main() -> None:
    # On exit the task flushes the client, so the events leave before the process does.
    with ai_task("alert-triage", account_id=ACCOUNT_ID, on_behalf_of=OWNER, trigger_source="schedule") as run:
        summaries = [triage(alert) for alert in ALERTS]
        digest = ask("Write a two-line on-call digest of these alerts:\n" + "\n".join(summaries))
        run.set_outcome("resolved")
        run.end(response_text=digest)
    print(digest)


if __name__ == "__main__":
    try:
        main()
    except anthropic.AnthropicError as exc:
        # The tasks already recorded and flushed the failure (response_status "error"); just report it.
        print(f"Anthropic request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
