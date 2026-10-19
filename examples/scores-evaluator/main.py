"""Evaluation scores: an evaluator scores every successful answer, and track_score sends a later one.

The evaluator (a code check and an LLM judge) runs in the background after each answer; track_score
sends a score given later, here a support agent's review. Each score is one ai_interaction_scored event.
"""

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

import rudderstack.ai
from rudderstack.ai import EvaluationTurn, ai_interaction, configure, track_score
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]

client = wrap_openai(OpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


def evaluator(turn: EvaluationTurn) -> list[dict[str, Any]]:
    """Runs after each successful answer is out; nothing waits for it. The judge's call is never tracked."""
    answer = turn.answer or ""
    concise = {
        "evaluation_name": "concise",
        "score_label": "pass" if len(answer) <= 300 else "fail",
        "score_value": len(answer),
        "evaluator": "code",
    }
    verdict = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "Is this answer to a shop customer helpful? Reply with exactly one of: "
                f"unhelpful, helpful.\nMessage: {answer}",
            }
        ],
    )
    text = (verdict.choices[0].message.content or "").lower()
    helpful = {
        "evaluation_name": "helpfulness",
        "score_label": "unhelpful" if "unhelpful" in text else "helpful",
        "evaluator": "model",
    }
    return [concise, helpful]


# Content capture is opt-in (off by default): with it on, a score's `explanation` is sent too.
# Review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, evaluator=evaluator)


def main() -> None:
    conversation_id = str(uuid.uuid4())
    question = "How long does standard shipping usually take?"
    with ai_interaction(
        user_id=USER_ID,
        anonymous_id=ANONYMOUS_ID,
        conversation_id=conversation_id,
        feature="scores_example",
        prompt_text=question,
    ) as interaction:
        reply = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": question}])
        answer = reply.choices[0].message.content or ""
        interaction.end(response_text=answer)
    print(answer)

    # Later, from your review tool: a support agent rates the answer 4 of 5.
    track_score(
        interaction_id=interaction.id,
        conversation_id=conversation_id,
        user_id=USER_ID,
        anonymous_id=ANONYMOUS_ID,
        feature="scores_example",
        evaluation_name="agent_review",
        score_value=4,
        evaluator="human",
        explanation="Correct, but could link the shipping policy.",
    )


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"OpenAI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        # Waits for the evaluator, then flushes the RudderStack client, so the scores leave before exit.
        rudderstack.ai.flush()
