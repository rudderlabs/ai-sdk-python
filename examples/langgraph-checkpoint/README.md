# LangGraph: Send fan-out, subgraph, interrupt() and resume in a new process

A report graph whose nodes call a real chat model (`ChatAnthropic`, or `ChatOpenAI` with `LLM_PROVIDER=openai`): `plan` outlines the report, `Send` fans out to a compiled `section` subgraph once per section (one model call each), `approve` stops at `interrupt()` for a human, and `finish` writes the report. The checkpoint lives in SQLite (`SqliteSaver`), so the resume runs in a new process.

```bash
cp .env.example .env   # then fill in the real values
uv run main.py          # stops at interrupt(): paused for approval
uv run main.py resume   # a new process continues the same thread
```

## Events sent

| Process | Event | Notes |
| --- | --- | --- |
| first | `ai_user_prompt_created` | the question |
| first | `ai_response_received` | `response_status: paused`; `llm_call_count` 3 (plan and both `Send` branches of the subgraph) |
| resume | `ai_response_received` | `response_status: success`; the finish call; no new prompt event |

Every event carries the same `interaction_id` (`report-<thread_id>`, set by the app in both processes) and `conversation_id` (the `thread_id`), so the warehouse sees one answer that waited for approval. Nothing stays open while the graph waits: the first process ends its answer as `paused`.
