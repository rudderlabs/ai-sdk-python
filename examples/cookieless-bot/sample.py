"""The inputs the demo run feeds its handlers, shared with the tests that derive the expected identity."""

from typing import Any

# A Slack Events API ``app_mention`` event (the fields the bot reads).
SLACK_MENTION: dict[str, str] = {
    "team": "T024BE7LD",
    "user": "U024BE7LH",
    "channel": "C024BE91L",
    "ts": "1760432400.000200",
    "thread_ts": "1760432400.000100",
    "text": "Where is order 1234? It was due yesterday.",
}

DIGEST = {"workspace": "T024BE7LD", "date": "2026-10-14"}


def slack_identity(event: dict[str, str]) -> dict[str, Any]:
    """Identity and conversation of the Slack interaction: the person who mentioned the bot."""
    thread = event.get("thread_ts") or event["ts"]
    return {
        "user_id": event["user"],
        "account_id": event["team"],
        "conversation_id": f"slack:{event['team']}:{event['channel']}:{thread}",
    }


def digest_identity(workspace: str, date: str) -> dict[str, Any]:
    """Identity and conversation of the digest task: the workspace's own system actor, not ``ai_system``."""
    return {
        "anonymous_id": f"workspace:{workspace}",
        "account_id": workspace,
        "conversation_id": f"digest:{workspace}:{date}",
    }
