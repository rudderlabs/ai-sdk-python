"""LangGraph report graph with human approval, tracked by rudderstack-ai.

plan -> Send fan-out to a section subgraph (one model call per section) -> interrupt() for approval
-> finish. ``python main.py`` stops at the interrupt (the answer is ``paused``); ``python main.py resume``
continues it from the SQLite checkpoint in a new process (the same answer, ``success``).
"""

import operator
import os
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Any, TypedDict

import anthropic
import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from rudderstack.ai import ai_interaction, configure
from rudderstack.ai.langchain import RudderStackCallbackHandler

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)

# LLM_PROVIDER picks the model provider; it defaults to Anthropic when ANTHROPIC_API_KEY is set.
# The chat models read <PROVIDER>_API_KEY, and <PROVIDER>_BASE_URL when set.
PROVIDER = os.getenv("LLM_PROVIDER") or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai")
if PROVIDER not in ("anthropic", "openai"):
    sys.exit(f"LLM_PROVIDER must be anthropic or openai, got {PROVIDER}")
model: BaseChatModel = (
    ChatAnthropic(
        model_name=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"), max_tokens=200, timeout=None, stop=None
    )
    if PROVIDER == "anthropic"
    else ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), max_completion_tokens=200)
)


class Section(TypedDict):
    """Subgraph state: only ``sections`` is shared with the parent, so parallel branches merge."""

    name: str
    brief: str
    sections: Annotated[list[str], operator.add]


class Report(TypedDict, total=False):
    question: str
    outline: str
    sections: Annotated[list[str], operator.add]
    approved: bool
    report: str


def draft(state: Section) -> dict[str, Any]:
    reply = model.invoke(
        f'Write one short sentence for the "{state["name"]}" section of this report outline: {state["brief"]}'
    )
    return {"sections": [f"{state['name']}: {reply.text}"]}


section_graph = StateGraph(Section)
section_graph.add_node("draft", draft)
section_graph.add_edge(START, "draft")
section_graph.add_edge("draft", END)


def plan(state: Report) -> dict[str, Any]:
    reply = model.invoke(
        [
            SystemMessage("You outline short internal reports. Answer in one sentence."),
            HumanMessage(state["question"]),
        ]
    )
    return {"outline": reply.text}


def fan_out(state: Report) -> list[Send]:
    return [Send("section", {"name": name, "brief": state["outline"]}) for name in ("summary", "risks")]


def approve(state: Report) -> dict[str, Any]:
    # Stops the run until a human answers; the resume returns the answer here.
    return {
        "approved": interrupt({"question": "Publish this report?", "sections": state["sections"]}) is True
    }


def finish(state: Report) -> dict[str, Any]:
    marker = "" if state.get("approved") else " marked DRAFT"
    sections = "\n".join(state["sections"])
    reply = model.invoke(f"Combine these sections into a two-sentence report{marker}:\n{sections}")
    return {"report": reply.text}


def build(checkpointer: SqliteSaver) -> Any:
    graph = StateGraph(Report)
    graph.add_node("plan", plan)
    graph.add_node("section", section_graph.compile())
    graph.add_node("approve", approve)
    graph.add_node("finish", finish)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", fan_out, ["section"])
    graph.add_edge("section", "approve")
    graph.add_edge("approve", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"
QUESTION = "Prepare a short report on last week's checkout outage."


def main() -> None:
    thread_id = os.getenv("LANGGRAPH_THREAD_ID", "thread-42")
    # One report per thread, so the thread names the answer: the resume reports into the same
    # interaction from another process. A chat thread would keep a per-turn ID in graph state.
    interaction_id = f"report-{thread_id}"
    resuming = sys.argv[1:] == ["resume"]
    config: Any = {
        "callbacks": [RudderStackCallbackHandler(agent_name="report_graph")],
        "configurable": {"thread_id": thread_id},
    }
    with sqlite3.connect(
        os.getenv("LANGGRAPH_DB", "langgraph-checkpoint.sqlite"), check_same_thread=False
    ) as db:
        app = build(SqliteSaver(db))
        with ai_interaction(
            user_id=USER_ID,
            anonymous_id=ANONYMOUS_ID,
            conversation_id=thread_id,
            interaction_id=interaction_id,
            feature="langgraph_report",
            prompt_text=None if resuming else QUESTION,
            # The resume continues the same answer: the user sent no new prompt.
            emit_prompt=not resuming,
        ) as interaction:
            # durability="sync": each checkpoint is written before the process can exit.
            result = app.invoke(
                Command(resume=True) if resuming else {"question": QUESTION}, config, durability="sync"
            )
            # A run stopped at interrupt() ends as paused by itself; a finished one has the report.
            if result.get("report"):
                interaction.end(response_text=result["report"])
    print(result.get("report") or f"paused for approval (thread {thread_id}); run: python main.py resume")


if __name__ == "__main__":
    try:
        main()
    except (anthropic.AnthropicError, openai.OpenAIError) as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"{PROVIDER} request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
