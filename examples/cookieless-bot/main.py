"""A Slack bot handler and a nightly cron job: no browser, so no cookies and no anonymous ID to forward.

Each sets its identity and conversation explicitly; without them every event would fall back to the
shared ``anonymousId`` ``ai_system`` and all bot traffic would look like one user.
"""

import os
import sys
from pathlib import Path

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic
from dotenv import load_dotenv
from sample import DIGEST, SLACK_MENTION, digest_identity, slack_identity

from rudderstack.ai import ai_interaction, ai_task, configure, flush, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics, capture_content=True)

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
register_price(MODEL, input_per_mtok=1, output_per_mtok=5, provider="anthropic")
client = wrap_anthropic(Anthropic())


def ask(system: str, text: str) -> str:
    message = client.messages.create(
        model=MODEL, max_tokens=300, system=system, messages=[{"role": "user", "content": text}]
    )
    return "".join(block.text for block in message.content if block.type == "text")


def handle_slack_mention(event: dict[str, str]) -> str:
    """Slack ``app_mention`` handler: the person who mentioned the bot is the user."""
    with ai_interaction(
        **slack_identity(event), feature="support_bot", trigger_source="slack", prompt_text=event["text"]
    ) as interaction:
        answer = ask("You are a support bot in Slack. Answer in two sentences.", event["text"])
        interaction.end(response_text=answer)
    return answer


def run_daily_digest(workspace: str, date: str) -> str:
    """Nightly digest per workspace: the system is the actor, scoped to the workspace."""
    # A top-level ai_task flushes the RudderStack client when it ends, so the cron process can exit.
    with ai_task("daily-digest", **digest_identity(workspace, date), trigger_source="schedule") as task:
        answer = ask(
            "You write a three-line digest of support activity.",
            f"Write the support digest for {date}: 14 tickets, 12 resolved, 2 waiting on shipping.",
        )
        task.end(response_text=answer)
    return answer


if __name__ == "__main__":
    try:
        print(handle_slack_mention(SLACK_MENTION))
        print(run_daily_digest(DIGEST["workspace"], DIGEST["date"]))
    except anthropic.AnthropicError as exc:
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        flush()
