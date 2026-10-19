# LangGraph: Send fan-out, subgraph, interrupt() and resume in a new process

A report graph whose nodes call a real chat model (`ChatAnthropic`, or `ChatOpenAI` with `LLM_PROVIDER=openai`): `plan` outlines the report, `Send` fans out to a compiled `section` subgraph once per section (one model call each), `approve` stops at `interrupt()` for a human, and `finish` writes the report. The checkpoint lives in SQLite (`SqliteSaver`), so the resume runs in a new process and reports into the same answer.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, ANTHROPIC_API_KEY (or LLM_PROVIDER=openai and OPENAI_API_KEY)
uv run python main.py          # stops at interrupt(): paused for approval
uv run python main.py resume   # a new process continues the same thread
```

Optional: `ANTHROPIC_MODEL` / `OPENAI_MODEL`, `OPENAI_BASE_URL` (e.g. Ollama), `LANGGRAPH_DB` (SQLite file, default `langgraph-checkpoint.sqlite`) and `LANGGRAPH_THREAD_ID` (default `thread-42`).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_agents.py -m e2e -k langgraph
```

From the repository root: replays `spec/fixtures/cassettes/examples/python-langgraph-checkpoint.json` (a real Anthropic recording) through the mock LLM server across both processes and checks every event field against it; a second test runs the graph with an OpenAI-compatible model on the mock server and checks the paused and resumed statuses.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | First process, before the plan call | `interaction_id: report-<thread_id>`, `conversation_id: <thread_id>`, `feature: langgraph_report`, `prompt_text` |
| `ai_response_received` | First process, at `interrupt()` | `response_status: paused`; `llm_call_count: 3` (plan and both `Send` branches of the subgraph); same `interaction_id` / `conversation_id` |
| `ai_response_received` | Resume process, after `finish` | `response_status: success`; `llm_call_count: 1` (the finish call); `response_text` (the report); same `interaction_id` / `conversation_id`; no new prompt event |

Every event carries `context.wrapperLibrary.integration: langchain`. Nothing stays open while the graph waits: the first process ends its answer as `paused`, so the warehouse sees one answer that waited for approval.

Against the real Anthropic API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_agents.py -m live -k langgraph
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
