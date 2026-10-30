"""Three worker invocations, each resumed from JSON after a separate approval."""

import json
import os
import sys

import anthropic
from anthropic import Anthropic
from dotenv import load_dotenv

from rudderstack import analytics as rudder_analytics
from rudderstack.ai import ai_task, configure
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv()

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics, emit_task_started=True)
client = wrap_anthropic(Anthropic())
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
# A database row in production: save this alongside the job's own state.
store: dict[str, str] = {}


def worker(prompt: str, *, final: bool) -> None:
    saved = store.get("refund-1042")
    with ai_task(
        "refund-approval",
        trigger_source="queue",
        account_id="acct_acme",
        on_behalf_of="user_42",
        feature="refunds",
        resume=json.loads(saved) if saved else None,
    ) as task:
        response = client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": prompt}],
        )
        print("".join(b.text for b in response.content if b.type == "text"))
        if final:
            store.pop("refund-1042", None)
        else:
            store["refund-1042"] = json.dumps(task.pause(reason="approval"))


def main() -> None:
    worker("Draft a refund of $120 for order 1042 for manager approval.", final=False)
    # The queue invokes this worker only after the manager approves; simulated here.
    worker("The manager approved. Summarize the refund for finance.", final=False)
    # Finance's approval starts the final worker; also simulated for this demo.
    worker("Finance approved. Confirm the refund to the customer.", final=True)


if __name__ == "__main__":
    try:
        main()
    except anthropic.AnthropicError as exc:
        print(f"Anthropic request failed: {exc}", file=sys.stderr)
        sys.exit(1)
