# Performance and limits

What `rudderstack-ai` costs your app, and the limits that keep it bounded. The SDK does its work in your process, next to each model call and MCP request. A model call takes hundreds of milliseconds to seconds, while the SDK adds tenths of a millisecond: well under 1% of the call. Content capture costs more, a few milliseconds per interaction (see below).

- [Overhead](#overhead)
- [How it is measured](#how-it-is-measured)
- [Load](#load)
- [Limits](#limits)
- [Property tests](#property-tests)

## Overhead

The overhead is the median (p50) of the same call with and without the SDK. "CI" is a GitHub-hosted `ubuntu-latest` runner (AMD EPYC 9V74, 2 cores, CPython 3.12.15); "laptop" is an Apple M4 Pro (CPython 3.12.13). Shared runners vary from run to run, so the budget is about twice the CI measurement.

| Work | Budget (CI) | CI | Laptop |
| --- | --- | --- | --- |
| Interaction with one wrapped model call | ≤ 1 ms | 396 µs | 149 µs |
| Interaction with one `record_call`, no wrapper | | 110 µs | 80 µs |
| MCP `tools/call` through `wrap_mcp_server` | ≤ 500 µs | 173 µs | 118 µs |
| Each streamed chunk | ≤ 35 µs | 15 µs | 10 µs |
| `emit_spans`, added per model call | ≤ +550 µs | +212 µs | +105 µs |
| `emit_spans`, added per streamed chunk | ≤ +7 µs | +2.8 µs | +2.2 µs |
| `capture_content` with `emit_llm_calls`, 8 KB of prompt and answer | ≤ 10 ms | 3.7 ms | 2.5 ms |

Masking captured text is the slowest step: each of 19 built-in rules is a regular-expression pass over the whole string.

These figures include CPython's own cost of running the SDK; the provider and MCP SDKs' cost is in both sides and cancels out. The budget is a published target, not a CI gate. One figure is gated: each scenario's extra peak memory per call, which repeats exactly from run to run (11.5 KB for an interaction with one wrapped call, 2.2 KB for an MCP call, 31 KB with content capture), must stay within `tests/bench/memory_budget.json`, set at the measurement plus 25%.

## How it is measured

`uv run pytest -m bench tests/bench` runs each scenario against an OpenAI endpoint behind httpx's `MockTransport` and an MCP server reached in memory, so no network time is counted, with a RudderStack client that drops every event, so the numbers are the SDK's own work. Batches with and without the SDK alternate, each after a full collection, so drift on a shared machine hits both.

| Scenario | What runs |
| --- | --- |
| `interaction/manual` | `ai_interaction` with one `record_call`: all of it is SDK work, so it has no baseline |
| `interaction/openai` | `ai_interaction` with one wrapped chat completion |
| `interaction/openai-stream` | The same, streamed: 100 content chunks |
| `interaction/openai+content` | A 4 KB prompt and a 4 KB answer, `capture_content` and `emit_llm_calls` on, all masked |
| `interaction/openai+spans` | `interaction/openai` with `emit_spans` |
| `interaction/openai-stream+spans` | `interaction/openai-stream` with `emit_spans` |
| `mcp/tools-call` | One `tools/call` through `wrap_mcp_server`, over in-memory transports |

Each run reports p50 and p99 per call, CPU time (`time.process_time_ns`), extra garbage collections per 10,000 calls and, from a separate pass under `tracemalloc`, the extra peak memory one call needs and the memory still held per call afterwards.  `BENCH_OPS`, `BENCH_BATCHES` and `BENCH_MEMORY_OPS` scale a run; `-k` picks scenarios; `BENCH_GATE=1` checks the memory budget; results go to `tests/bench/results/python.json`.

## Load

`uv run pytest -m load tests/load` runs 200 asyncio workers at a target of 500 interactions per second. Nine in ten interactions make two wrapped `AsyncOpenAI` calls with a tool call between them, and every tenth makes one streamed call instead; every fiftieth provider request fails with HTTP 429. Each interaction is followed by an MCP `tools/call` carrying the interaction's ID. Events go through `rudder-sdk-python` to a local data plane. In the first phase, workers wait while the client's queue is half full, so a fast machine cannot overflow it (see [Delivery](#delivery)). A second phase repeats the workload while the data plane answers HTTP 500, and lets the queue fill.

The run fails if any prompt, answer or tool-call event goes missing while the data plane is healthy, a second-phase event is neither delivered, refused by the full queue, nor lost after the client's retries, an interaction stays open, an MCP map grows past its cap (lowered to 2,000 so a short run evicts), the SDK reports an `internal` error, live memory blocks after a full collection grow more than 25% (plus 50,000 blocks) from the end of warm-up, the data plane rejected nothing in the second phase, or the flush after it recovers does not finish. On CI (a self-hosted `arc-amd64` runner, CPython 3.12.15), one process reached 229 interactions per second over 5 minutes, and all 206,232 prompts, answers and tool calls it sent arrived. In the second phase the full queue refused 88,671 events, and live memory blocks went from 780,000 after warm-up to 772,000 at the end. Pull requests run 30 seconds; `main` and a nightly job run 5 minutes. `LOAD_SECONDS`, `LOAD_RATE` and `LOAD_WORKERS` change the run.

### Delivery

Events leave through the `rudder-sdk-python` client you pass to `configure(analytics=...)`. It holds them in an in-memory queue (`max_queue_size`, 10,000) and uploads batches of up to `upload_size` events (100) from `thread` upload threads (1). Each thread waits for one batch's round trip before it sends the next, so delivery tops out near `thread × upload_size ÷ round trip`: with a 100 ms round trip, 920 events per second with one thread and 3,660 with four. In the load test's workload an interaction and its MCP call send three events. In its CPU-bound process the upload thread competes with the workers for the interpreter: on 2-core GitHub-hosted runners it fell below 500 events per second, fewer than the workers produced, which is why the first phase waits on the queue.

Past that rate the queue fills, and the client refuses each further event: it logs `analytics-python queue is full` for each one, and the SDK reports `limit_reached` (to `on_error` at most once a minute, otherwise one warning). The `ai_otel_span` events from `emit_spans` and the events `rudderstack.ai.tracing` exports don't report it. Your code is unaffected. While the data plane is down, the client retries each batch up to `max_retries` times (10 by default, with exponential backoff), then drops it and passes it to the client's own `on_error`; meanwhile the queue fills and refuses new events. The SDK's memory stays flat either way.

To deliver more, raise `thread` or `upload_size` (a batch stops growing once it reaches 4 MB), or spread the work over more processes. With more than one thread, rudder-sdk-python 2.2.1 stops only one of them on `shutdown()`; the rest keep running until the process exits, so create the client once per process. A larger `max_queue_size` absorbs bursts, at the cost of memory, but not a sustained excess.

## Limits

| Limit | Default | Set with |
| --- | --- | --- |
| Open interactions | 10,000 | `limits={"max_open_interactions": ...}` ([details](api.md)) |
| Interaction lifetime | 1 hour | `interaction_ttl_ms` |
| Model and tool calls kept one by one per interaction | 1,000 each; tool calls still awaiting an outcome may keep up to that many more records, identity only (name, ID, agent, MCP server, parent tool) | `max_calls_per_interaction` |
| Entries per in-memory map (MCP and integrations) | 10,000 | `max_map_entries` |
| Event properties | 30,000 serialized bytes | fixed ([details](events.md)) |
| RudderStack client queue | 10,000 events | the client's `max_queue_size` |

What happens at each cap is in [`Limits`](api.md); an event over the size budget drops outputs that overflow without the input before trimming input and remaining captured text ([events](events.md)). Nothing is raised into your code. An interaction leaves nothing behind once it ends; MCP keeps a few entries per session or interaction (call positions and argument hashes for `retry_count`), up to `max_map_entries` per map.

## Property tests

`tests/property/` runs [Hypothesis](https://hypothesis.readthedocs.io) properties with the unit tests:

- **MCP `_meta`:** any `_meta` leaves the tool result unchanged and yields one conforming `mcp_tool_called`; the join reads only bounded IDs. A `traceparent` gives a trace ID exactly when it is valid W3C.
- **Usage:** whatever an OpenAI, Anthropic or Gemini response carries as usage, the app gets the provider SDK's result (or its error) unchanged, and every event validates with non-negative integer token totals.
- **Streams:** recorded OpenAI Chat, OpenAI Responses and Anthropic streams give the same chunks and events however their bytes are split; a cut or corrupted stream reaches the app exactly as the provider SDK alone delivers it, and still ends in one conforming answer.

CI runs a fixed, derandomized set of examples; locally each run draws new ones and prints any failing example. `HYPOTHESIS_PROFILE` and `HYPOTHESIS_MAX_EXAMPLES` change both.
