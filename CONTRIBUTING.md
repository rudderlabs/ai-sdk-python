# Contributing

Thanks for helping improve `rudderstack-ai`. This guide covers the local setup, the checks CI runs, and the conventions the code follows.

## Setup

You need [uv](https://docs.astral.sh/uv/) 0.12.24 exactly: `pyproject.toml` pins it (`[tool.uv] required-version`), and an older uv refuses to run (`uv run` fails). Check with `uv --version`; Homebrew users run `brew upgrade uv`, or use `uvx uv@0.12.24 <command>` without upgrading. uv installs the right Python for you.

```bash
uv sync --all-packages --all-extras --no-extra litellm --no-extra all   # package, every extra but LiteLLM, dev tools and all examples
```

LiteLLM 1.83.1 and later require `openai<3`, and the workspace uses openai 3, so the LiteLLM SDK has its own dependency group (with openai 2) and environment; the default suite skips its tests. Run them as the `litellm` CI job does:

```bash
UV_PROJECT_ENVIRONMENT=.venv-litellm uv sync --no-default-groups --group litellm
UV_PROJECT_ENVIRONMENT=.venv-litellm uv run --no-sync pytest tests/test_litellm.py \
  'tests/e2e/test_examples.py::test_example_script[litellm-quickstart-litellm]' -m 'not live' --cov=rudderstack.ai.litellm
```

## Checks

CI runs all of these; run them before you push.

| Check | Command |
| --- | --- |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format --check .` (fix with `uv run ruff format .`) |
| Types | `uv run mypy` |
| Unit tests + coverage | `uv run pytest --cov` (fails under 90%) |
| Cross-SDK conformance fixtures | `uv run pytest tests/test_conformance.py tests/tracing/test_tracing_conformance.py` |
| Examples end to end (incl. their 429 paths) | `uv run pytest -m e2e` |
| Tracing OTLP payloads against a real OpenTelemetry Collector | see [below](#how-the-tests-work) (`-m otlp_receiver`) |
| Examples against real APIs | `OPENAI_API_KEY=... ANTHROPIC_API_KEY=... uv run pytest -m live` |
| Build and check distributions | `uv build --no-sources --package rudderstack-ai && ./scripts/check-dist.sh` |
| Lockfile up to date | `uv lock --check` |
| Workflows | `actionlint` |

CI also runs the unit tests on Python 3.12, 3.13 and 3.14, and with the lowest and the highest versions the extras' ranges allow (`uv pip install --resolution lowest-direct` / `highest`). Reproduce the lowest run with:

```bash
uv venv .venv-lowest
uv pip install --python .venv-lowest --resolution lowest-direct -e '.[all,tracing]' --group test
.venv-lowest/bin/python -m pytest
```

CI also runs the suite in an environment without the `tracing` extra (`-e '.[openai,anthropic,langchain,claude-agent-sdk]'`): `tests/tracing` is not collected there, and [`tests/test_no_extra_baggage.py`](tests/test_no_extra_baggage.py) checks that `rudderstack.ai` and every integration import without OpenTelemetry and that `rudderstack.ai.tracing` raises an `ImportError` naming the extra.

## How the tests work

Nothing above the network is mocked. [`tests/mock_server.py`](tests/mock_server.py) is a small HTTP server that speaks the OpenAI (Chat Completions, Responses), Anthropic (Messages) and RudderStack data plane (`/v1/batch`) APIs. Tests point the real provider SDK clients and a real `rudderstack.analytics` client at it, and every event that reaches the data plane is validated against [`spec/ai-events-v0.3.schema.json`](spec/ai-events-v0.3.schema.json). A test fails if any spec event is invalid.

- Queue exact provider replies with `server.script("chat" | "responses" | "messages", {"json": ...} | {"sse": ...} | {"hang": True})`; otherwise the server answers like a tiny model that calls the first offered tool once.
- The Claude Agent SDK unit tests drive the real `query()` with a scripted CLI transport; the example's e2e test runs the bundled Claude Code CLI against the mock server.
- The e2e tests run each example as a subprocess with `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` / `RUDDERSTACK_DATA_PLANE_URL` pointing at the mock, once normally and once with a mock model that answers 429 (`mock-rate-limited`, `mock-insufficient-quota`).
- [`spec/fixtures/conformance-v0.3.json`](spec/fixtures/conformance-v0.3.json) is shared byte for byte with the Node.js SDK; [`tests/test_conformance.py`](tests/test_conformance.py) runs every scenario and compares the normalised events with `expected` (format: [`spec/fixtures/FIXTURE-FORMAT.md`](spec/fixtures/FIXTURE-FORMAT.md)). Change the fixture in both repositories together.
- Tracing tests live in [`tests/tracing`](tests/tracing) and run real tracer providers through the exporter and a real RudderStack client into the mock data plane (`make_harness`, `rudder_client` in `tests/conftest.py`). [`tests/tracing_support.py`](tests/tracing_support.py) validates every `ai_otel_span` event against [`spec/ai-otel-span-v0.1.schema.json`](spec/ai-otel-span-v0.1.schema.json) and parses its `otlp` with the official OTLP protobuf definitions. The tracing examples' e2e tests are in [`tests/e2e/test_tracing_examples.py`](tests/e2e/test_tracing_examples.py).
- [`spec/fixtures/tracing-conformance-v0.1.json`](spec/fixtures/tracing-conformance-v0.1.json) is generated by the Node.js SDK (`test/tracing/conformance.test.ts` in ai-sdk-node) and copied here byte for byte, like the span schema; [`tests/tracing/test_tracing_conformance.py`](tests/tracing/test_tracing_conformance.py) runs every case. Change both in the Node.js repository first.
- With `OTLP_RECEIVER_URL` set, `uv run pytest -m "e2e or otlp_receiver"` also posts every `otlp` payload to that OTLP/HTTP receiver. Locally: `docker run --rm -p 4318:4318 -v $PWD/tests/otelcol.yaml:/etc/otelcol/config.yaml otel/opentelemetry-collector:0.162.0`, then `OTLP_RECEIVER_URL=http://127.0.0.1:4318`.

## Conventions

- **Commits and PR titles** follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `ci:`, `chore:`, `test:`...). release-please builds the changelog and the version from them, and the PR title check enforces them.
- **Parity with Node.js.** Event names, property names and values, `wrapperLibrary` tags, error categories and option semantics must match [`@rudderstack/ai`](https://github.com/rudderlabs/ai-sdk-node) (snake_case here, camelCase there). Change both together, and keep `spec/` (schema and fixture) byte-identical in both repositories.
- **Never break the caller.** Tracking code runs inside `safe_call` or a catch-all; provider exceptions are re-raised unchanged; wrapped clients are proxies, never monkeypatched.
- **No runtime dependencies.** Provider libraries and OpenTelemetry are optional extras with tested ranges; import them only in their integration module (OpenTelemetry only under `rudderstack.ai.tracing`).
- **Docstrings** on every public API, Google style; full type hints (mypy strict). Comments explain why, not what.
- **Pinning.** Everything we install ourselves is pinned exactly: dev tools and example dependencies with `==` in `pyproject.toml`, everything else through `uv.lock`, GitHub Actions by commit SHA with a version comment. Only the extras use ranges, because they constrain our users. Dependabot updates all of them.

### Adding an integration

1. `src/rudderstack/ai/<name>.py`, reporting into `resolve_interaction_for_call()` / `Interaction.record_call()`, with `input_tokens` normalised to include cached and cache-write tokens and the provider response ID passed for de-duplication.
2. An extra with a tested range in `pyproject.toml`, and the integration tag value agreed with the Node.js package.
3. Tests against the real library (extend the mock server if needed), an example under `examples/`, and README sections (quick start, compatibility).

## Tooling choices

| Tool | Why |
| --- | --- |
| [uv](https://docs.astral.sh/uv/) + `uv.lock` | One fast tool for Python installs, the lockfile, the examples workspace, lowest/highest resolution testing and builds. Replaces `setup.py` + `requirements.txt` + pip. |
| [uv_build](https://docs.astral.sh/uv/concepts/build-backend/) | PEP 517 backend from the same tool, with first-class support for a module inside an implicit namespace (`module-name = "rudderstack.ai"`), which is how this package shares `rudderstack` with `rudder-sdk-python`. |
| [Ruff](https://docs.astral.sh/ruff/) | Lint and format in one fast tool (replaces flake8, isort, black, pydocstyle). |
| [mypy](https://mypy-lang.org/) (strict) | The package ships `py.typed`; strict mode keeps its public types honest. |
| pytest, pytest-asyncio, pytest-cov | Standard; async tests for the async clients and the Claude Agent SDK. |
| jsonschema | Validates every emitted event against the spec in tests. |
| twine, check-wheel-contents | Metadata and wheel layout checks before publishing. |
| release-please | Same release flow as the other RudderStack SDKs. |

## Repository layout

```
src/rudderstack/ai/      the package (no rudderstack/__init__.py: implicit namespace)
  _core.py               configuration, context, Interaction accumulator, track_action
  _pricing.py            customer price registry
  _proxy.py, _intercept.py  client and stream proxies shared by the provider wrappers
  openai.py, anthropic.py, langchain.py, claude_agent_sdk.py  integrations
  tracing/               OpenTelemetry span exporter and processor (the `tracing` extra)
spec/                    AI events v0.3 and ai_otel_span v0.1 JSON Schemas and their conformance fixtures (shared with the Node.js SDK)
tests/                   unit tests, mock server, tracing tests (tests/tracing), e2e tests for the examples (tests/e2e)
examples/                runnable apps (uv workspace members)
scripts/check-dist.sh    distribution checks used by CI and the publish workflow
```
