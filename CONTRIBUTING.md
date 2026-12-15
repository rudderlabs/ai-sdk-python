# Contributing

Thanks for helping improve the SDK. By contributing you agree to the [RudderStack Contributor Agreement](https://forms.gle/845JRGVZaC6kPZy68).

This guide covers the local setup, the checks CI runs, and the conventions the code follows.

## Setup

Use [uv](https://docs.astral.sh/uv/) 0.12.24 or later. Check your version with `uv --version`. To use the same version as CI, run `uvx uv@0.12.24 <command>`. uv installs the right Python for you.

```bash
uv sync --locked --all-packages --all-extras --no-extra litellm --no-extra all --no-extra crewai   # package, every extra but LiteLLM, dev tools and all examples
```

Three integrations need versions the workspace cannot lock next to the rest, so each has its own dependency group and environment, and the default suite skips their tests. Run them as their CI jobs do:

- **LiteLLM** (`litellm` job): LiteLLM 1.83.1 and later require `openai<3`, and the workspace uses openai 3.

  ```bash
  UV_PROJECT_ENVIRONMENT=.venv-litellm uv sync --no-default-groups --group litellm
  UV_PROJECT_ENVIRONMENT=.venv-litellm uv run --no-sync pytest tests/test_litellm.py \
    'tests/e2e/test_examples.py::test_example_script[litellm-quickstart-litellm]' -m 'not live' --cov=rudderstack.ai.litellm
  ```

- **CrewAI** (`crewai` job): CrewAI 1.15.39 requires `openai<3`, `mcp<2` and `pydantic<2.13`.

  ```bash
  UV_PROJECT_ENVIRONMENT=.venv-crewai uv sync --no-default-groups --group crewai --group lint
  CREWAI_STORAGE_DIR=/tmp/rudderstack-crewai-tests UV_PROJECT_ENVIRONMENT=.venv-crewai \
    uv run --no-sync pytest tests/test_crewai.py --cov=rudderstack.ai.crewai
  ```

- **`mcp` 1.x** (`mcp-v1` job): the workspace locks `mcp` 2.x; the `mcp1` group pins `mcp==1.30.0` for `FastMCP` and the 1.x adapter.

  ```bash
  UV_PROJECT_ENVIRONMENT=.venv-mcp1 uv sync --no-default-groups --group mcp1
  UV_PROJECT_ENVIRONMENT=.venv-mcp1 uv run --no-sync pytest tests/test_mcp_v1.py \
    tests/test_mcp_client_user_agent.py \
    tests/test_mcp_caller_model.py \
    tests/test_mcp_error_message.py \
    tests/test_serializer_mcp_v1.py \
    tests/test_serializer_mcp_delivery.py \
    tests/e2e/test_examples_mcp.py::test_mcp_server_fastmcp_v1_example -m 'not live' --cov=rudderstack.ai._mcp_v1
  ```

## Checks

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs these on every pull request; run them before you push.

| Check | Command |
| --- | --- |
| Lockfile up to date | `uv lock --check` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format --check .` (fix with `uv run ruff format .`) |
| Types | `uv run mypy` |
| Unit tests + coverage | `uv run pytest --cov` (fails under 90%) |
| Cross-SDK conformance fixtures | `uv run pytest tests/test_conformance.py tests/tracing/test_tracing_conformance.py tests/tracing/test_tracing_product_events_conformance.py tests/test_check.py tests/test_audit_normalisation_conformance.py` |
| Examples end to end (incl. their 429 paths), OTLP payloads posted to a real Collector | `uv run pytest -m "e2e or otlp_receiver"` (see [below](#how-the-tests-work) for `OTLP_RECEIVER_URL`) |
| Overhead benchmarks: per interaction, per stream chunk and per MCP call, with and without the SDK ([docs/performance.md](docs/performance.md)) | `uv run pytest -m bench tests/bench` |
| Load test: sustained interactions and MCP calls through the real RudderStack client to a local data plane (`LOAD_SECONDS`, `LOAD_RATE`) | `uv run pytest -m load tests/load` |
| Build and check distributions | `uv build --no-sources --package rudderstack-ai`, then `./scripts/check-dist.sh` |
| LiteLLM SDK, `mcp` 1.x | see [Setup](#setup) |

CI also runs:

- The unit tests on Python 3.14. Pushes to main and release PRs also run them on 3.12 and 3.13, and with the lowest and the highest versions the extras' ranges allow (`uv pip install --resolution lowest-direct` / `highest`). Reproduce the lowest run with:

  ```bash
  uv venv .venv-lowest
  uv pip install --python .venv-lowest --resolution lowest-direct -e '.[all,tracing]' --group test
  .venv-lowest/bin/python -m pytest
  ```

- A dependency audit, [`scripts/check_security.py`](scripts/check_security.py): [osv-scanner](https://github.com/google/osv-scanner) checks every lockfile, including the full workspace `uv.lock` with all extras, dev and test groups, and workspace examples. The script fails on high, critical or unrated advisories. Skips for advisories the lock can't avoid yet live in its `SKIPS` list, each with the exact advisory group, package, version, known fixes and a removal note. With osv-scanner on `PATH`: `uv run --no-project scripts/check_security.py`.
- The suite without the `tracing` extra (`-e '.[openai,anthropic,bedrock,google-genai,langchain,claude-agent-sdk,openai-agents,litellm]'`): `tests/tracing` is not collected there, and [`tests/test_no_extra_baggage.py`](tests/test_no_extra_baggage.py) checks that `rudderstack.ai` and every integration import without OpenTelemetry and that `rudderstack.ai.tracing` raises an `ImportError` naming the extra.
- Examples against a local model (`-m ollama`, `-m litellm`, [`tests/e2e/test_local_models.py`](tests/e2e/test_local_models.py)): Ollama with `qwen3:1.7b` on 127.0.0.1:11434 and, for `litellm`, a LiteLLM proxy on 127.0.0.1:4000 ([`tests/litellm/config.yaml`](tests/litellm/config.yaml)).

[`examples-live.yml`](.github/workflows/examples-live.yml) runs the examples against the real APIs nightly (and on demand): `uv run pytest -m live` with the provider keys exported, skipping examples whose keys are missing.

## How the tests work

Nothing above the network is mocked. [`tests/mock_server.py`](tests/mock_server.py) is a small HTTP server that speaks the OpenAI (Chat Completions, Responses), Anthropic Messages (direct, Bedrock InvokeModel and Vertex AI rawPredict), Bedrock Converse, Google Gen AI and RudderStack data plane (`/v1/batch`) APIs. Tests point the real provider SDK clients and a real `rudderstack.analytics` client at it, and every event that reaches the data plane is validated against [`spec/ai-events-v0.4.schema.json`](spec/ai-events-v0.4.schema.json). A test fails if any spec event is invalid.

- Queue exact provider replies with `server.script(route, ...)` (routes `chat`, `responses`, `messages`, `google.generate`, `google.stream`; items `{"json": ...}`, `{"sse": ...}`, `{"eventstream": ...}` or `{"hang": True}`); otherwise the server answers like a tiny model that calls the first offered tool once.
- The Claude Agent SDK unit tests drive the real `query()` with a scripted CLI transport; the examples' e2e tests run the bundled Claude Code CLI against the mock server.
- The e2e tests run each example as a subprocess with `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` / `RUDDERSTACK_DATA_PLANE_URL` pointing at the mock, once normally and once with a mock model that answers 429 (`mock-rate-limited`, `mock-insufficient-quota`). Which test covers which example: [examples/README.md](examples/README.md#tests).
- Tracing tests live in [`tests/tracing`](tests/tracing) and run real tracer providers through the exporter and a real RudderStack client into the mock data plane (`make_harness`, `rudder_client` in `tests/conftest.py`). [`tests/tracing_support.py`](tests/tracing_support.py) validates every `ai_otel_span` event against [`spec/ai-otel-span-v0.1.schema.json`](spec/ai-otel-span-v0.1.schema.json) and parses its `otlp` with the official OTLP protobuf definitions. The tracing examples' e2e tests are in [`tests/e2e/test_tracing_examples.py`](tests/e2e/test_tracing_examples.py).
- With `OTLP_RECEIVER_URL` set, `uv run pytest -m "e2e or otlp_receiver"` also posts every `otlp` payload to that OTLP/HTTP receiver. Locally: `docker run --rm -p 4318:4318 -v $PWD/tests/otelcol.yaml:/etc/otelcol/config.yaml otel/opentelemetry-collector:0.162.0`, then `OTLP_RECEIVER_URL=http://127.0.0.1:4318`.

Regression matrices in the [pause tests](tests/test_pause_resume.py) exercise Pause, End and RecordCall in each callable
family above that runs on an existing interaction, including separate call/tool cap notices.
Python uses a second thread to detect an RLock held by the callback's caller. Background hooks verify the ended interaction stays ended,
rejects new calls, retains prior usage and emits one classification or evaluation.

The [shared integration fixture](spec/fixtures/integration-spans-v0.1.json) is run by Python for all supported
frameworks; [Python executor cases](tests/test_integration_spans.py) live alongside it without changing the shared
language-neutral fixture.


### The shared spec

`spec/` is copied byte for byte from [ai-sdk-node](https://github.com/rudderlabs/ai-sdk-node): the event schemas, the RudderStack catalog and the fixtures both SDKs run. Change them in the Node.js repository first, then copy them here; never edit them only here.

| Fixture | Run by |
| --- | --- |
| [`conformance-v0.4.json`](spec/fixtures/conformance-v0.4.json) (format: [`FIXTURE-FORMAT.md`](spec/fixtures/FIXTURE-FORMAT.md)) | [`tests/test_conformance.py`](tests/test_conformance.py): every scenario, normalised events compared with `expected` |
| [`tracing-conformance-v0.1.json`](spec/fixtures/tracing-conformance-v0.1.json), [`tracing-product-events-v0.1.json`](spec/fixtures/tracing-product-events-v0.1.json) | [`tests/tracing/test_tracing_conformance.py`](tests/tracing/test_tracing_conformance.py), [`tests/tracing/test_tracing_product_events_conformance.py`](tests/tracing/test_tracing_product_events_conformance.py) |
| [`cassette-conformance-v0.1.json`](spec/fixtures/cassette-conformance-v0.1.json), [`cassettes/`](spec/fixtures/cassettes) (format: [`CASSETTE-FORMAT.md`](spec/fixtures/CASSETTE-FORMAT.md)) | [`tests/test_cassette_conformance.py`](tests/test_cassette_conformance.py) and the examples' e2e tests |
| [`migration-check-v0.1.json`](spec/fixtures/migration-check-v0.1.json), [`migration-check/`](spec/fixtures/migration-check) (format: [`MIGRATION-CHECK-FORMAT.md`](spec/fixtures/MIGRATION-CHECK-FORMAT.md)), shared with the Go SDK too | [`tests/test_check.py`](tests/test_check.py): every case through `python -m rudderstack.ai.check`, exit code and stdout compared |
| [`cookies-v3.json`](spec/fixtures/cookies-v3.json), [`providers-v0.1.json`](spec/fixtures/providers-v0.1.json), [`redaction-v0.1.json`](spec/fixtures/redaction-v0.1.json), [`sampling-v0.1.json`](spec/fixtures/sampling-v0.1.json) | [`tests/test_cookies.py`](tests/test_cookies.py), [`tests/test_providers.py`](tests/test_providers.py), [`tests/test_redaction.py`](tests/test_redaction.py), [`tests/test_sampling.py`](tests/test_sampling.py) |

## Conventions

- **Commits and PR titles** follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `ci:`, `chore:`, `test:`...). release-please builds the changelog and the version from them, and the PR title check enforces them.
- **Parity with Node.js.** Event names, property names and values, `wrapperLibrary` tags, error categories and option semantics must match [`@rudderstack/ai`](https://github.com/rudderlabs/ai-sdk-node) (snake_case here, camelCase there). Change both together; `spec/` comes from the Node.js repository ([above](#the-shared-spec)).
- **Never break the caller.** Tracking code runs inside `safe_call` or a catch-all; provider exceptions are re-raised unchanged; wrapped clients are proxies, never monkeypatched.
- **No runtime dependencies.** Provider libraries, `mcp`, OpenTelemetry and `jsonschema` are optional extras with tested ranges; import them only in their integration module (OpenTelemetry only under `rudderstack.ai.tracing`, `jsonschema` only when `python -m rudderstack.ai.check` runs). `src/rudderstack/ai/check/*.schema.json` are copies of `spec/` shipped in the wheel; `tests/test_check.py` keeps them identical.
- **Docstrings** on every public API, Google style; full type hints (mypy strict). Comments explain why, not what.
- **Pinning.** Everything we install ourselves is pinned exactly: dev tools and example dependencies with `==` in `pyproject.toml`, everything else through `uv.lock`, GitHub Actions by commit SHA with a version comment. Only the extras use ranges, because they constrain our users. Dependabot opens security updates only, one PR for each fix; we review routine updates monthly.

### Adding an integration

1. `src/rudderstack/ai/<name>.py`, reporting into `resolve_interaction_for_call()` / `Interaction.record_call()`, with `input_tokens` normalised to include cached and cache-write tokens and the provider response ID passed for de-duplication.
2. An extra with a tested range in `pyproject.toml`, and the integration tag value agreed with the Node.js package.
3. Tests against the real library (extend the mock server if needed), an example under `examples/` with its e2e test, and a [README integration-table entry](README.md#integrations) and [integration documentation](docs/integrations.md).

## Releasing

release-please cuts releases from `main` and the `Publish to PyPI` workflow publishes them with Trusted Publishing: see [RELEASING.md](RELEASING.md).

## Tooling choices

| Tool | Why |
| --- | --- |
| [uv](https://docs.astral.sh/uv/) + `uv.lock` | One fast tool for Python installs, the lockfile, the examples workspace, lowest/highest resolution testing and builds. Replaces `setup.py` + `requirements.txt` + pip. |
| [uv_build](https://docs.astral.sh/uv/concepts/build-backend/) | PEP 517 backend from the same tool, with first-class support for a module inside an implicit namespace (`module-name = "rudderstack.ai"`), which is how this package shares `rudderstack` with `rudder-sdk-python`. |
| [Ruff](https://docs.astral.sh/ruff/) | Lint and format in one fast tool (replaces flake8, isort, black, pydocstyle). |
| [mypy](https://mypy-lang.org/) (strict) | The package ships `py.typed`; strict mode keeps its public types honest. |
| pytest, pytest-asyncio, pytest-cov | Standard; async tests for the async clients and the Claude Agent SDK. |
| jsonschema | Validates every emitted event against the spec in tests. |
| twine, check-wheel-contents | Metadata and wheel layout checks before publishing (`scripts/check-dist.sh`, the `release` group). |
| release-please | Same release flow as the other RudderStack SDKs. |

## Repository layout

```
src/rudderstack/ai/      the package (no rudderstack/__init__.py: implicit namespace)
  _core.py               configuration, context, Interaction accumulator, track_action
  _pricing.py            customer price registry
  _proxy.py, _intercept.py  client and stream proxies shared by the provider wrappers
  openai.py, anthropic.py, bedrock.py, google_genai.py, litellm.py  provider wrappers
  langchain.py, openai_agents.py, claude_agent_sdk.py  agent framework integrations
  middleware.py          web framework middleware (identity from the browser SDK's cookies)
  mcp.py, _mcp_v1.py     MCP server integration (mcp 2.x, and the 1.x adapter)
  tracing/               OpenTelemetry span exporter and processor (the `tracing` extra)
  check/, testing.py     migration check (`python -m rudderstack.ai.check`, the `check` extra) and its recording client
spec/                    event schemas, RudderStack catalog and conformance fixtures, copied from ai-sdk-node
tests/                   unit tests, mock server, tracing tests (tests/tracing), e2e tests for the examples (tests/e2e)
examples/                runnable apps (uv workspace members, but litellm-quickstart and mcp-server-fastmcp-v1)
scripts/check-dist.sh    distribution checks used by CI and the publish workflow
```
