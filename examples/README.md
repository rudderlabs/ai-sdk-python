# Examples

Each folder is a small, runnable app that uses `rudderstack-ai` from this checkout (a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) member).

| Example | Integration | Shows |
| --- | --- | --- |
| [`openai-quickstart`](openai-quickstart) | `wrap_openai` | plain and streamed answers, feedback |
| [`anthropic-quickstart`](anthropic-quickstart) | `wrap_anthropic` | a tool loop as one answer, `messages.stream()` |
| [`langchain-agent`](langchain-agent) | `RudderStackCallbackHandler` | a LangChain agent run as one answer |
| [`claude-agent-sdk-quickstart`](claude-agent-sdk-quickstart) | `tracked_query` | SDK-reported cost, MCP tool |
| [`support-api`](support-api) | `wrap_openai` + FastAPI | request-scoped identity, streaming with `bind()`, feedback endpoint |

## Configure

Copy `.env.example` to `.env` in the example folder and fill in real values. `.env` is gitignored.

| Variable | Used by |
| --- | --- |
| `RUDDERSTACK_WRITE_KEY` | all |
| `RUDDERSTACK_DATA_PLANE_URL` | all |
| `OPENAI_API_KEY` | OpenAI, LangChain, support API |
| `ANTHROPIC_API_KEY` | Anthropic, Claude Agent SDK |
| `OPENAI_MODEL`, `ANTHROPIC_MODEL` | optional model override |
| `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` | optional; point at the local mock to run without keys |

## Run without API keys

The test suite's mock server speaks the OpenAI, Anthropic and RudderStack data plane APIs. From the repository root:

```bash
uv sync --all-packages --all-extras
uv run python tests/mock_server.py --port 8787   # leave running
```

In another shell, point an example at it (any non-empty key works):

```bash
cd examples/openai-quickstart
OPENAI_API_KEY=sk-mock OPENAI_BASE_URL=http://127.0.0.1:8787/v1 \
RUDDERSTACK_WRITE_KEY=local RUDDERSTACK_DATA_PLANE_URL=http://127.0.0.1:8787 \
uv run main.py
curl -s http://127.0.0.1:8787/_mock/events   # what reached the "data plane"
```

CI runs every example this way and validates each event against [`spec/ai-events-v0.2.schema.json`](../spec/ai-events-v0.2.schema.json): `uv run pytest -m e2e`. With real keys exported, `uv run pytest -m live` runs them against the real APIs (events still go to the mock data plane so they can be checked).
