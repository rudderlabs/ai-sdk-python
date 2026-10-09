# LangChain agent

A LangChain `create_agent` agent with a tool, on Anthropic (`ChatAnthropic`) or OpenAI (`ChatOpenAI`), tracked by `RudderStackCallbackHandler`. Set `LLM_PROVIDER=anthropic|openai`; it defaults to Anthropic when `ANTHROPIC_API_KEY` is set. The app wraps the run in `ai_interaction` to attach the prompt and answer text; without one, the handler opens an interaction per run from the run's `metadata`. The same handler works for LangGraph graphs and Deep Agents.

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
