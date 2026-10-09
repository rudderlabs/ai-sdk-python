# LangChain agent

A LangChain `create_agent` agent with a tool, tracked by `RudderStackCallbackHandler`. The handler opens one interaction per agent run, using identity from the run's `metadata`, and reports every model and tool call into it. The same handler works for LangGraph graphs and Deep Agents.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | `intent` from the run metadata |
| `ai_response_received` | 1 | all model calls of the run; `usage_breakdown` entries carry `agent_name: support` |
