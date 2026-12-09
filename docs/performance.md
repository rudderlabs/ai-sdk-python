# Performance and limits

The SDK runs in your process alongside model calls and MCP requests. It adds tenths of a
millisecond to a model call lasting hundreds of milliseconds to seconds, well under 1%.
Content capture adds a few milliseconds per interaction.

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
| `capture_content` with `emit_llm_calls`, 8 KB of prompt and answer | ≤ 3 ms | 1.3 ms¹ | 551 µs |

¹ Measured on the `arc-amd64` runner (AMD EPYC 7R13) that the benchmark workflow now uses.

Masking captured text is the slowest step.

These figures include CPython's own cost of running the SDK; the provider and MCP SDKs' cost is in both sides and cancels out. The budget is a published target, not a CI gate. One figure is gated: each scenario's extra peak memory per call, which repeats exactly from run to run (11.5 KB for an interaction with one wrapped call, 2.2 KB for an MCP call, 31 KB with content capture), must stay within `tests/bench/memory_budget.json`, set at the measurement plus 25%.

## How it is measured

Install the benchmark and load dependencies: `uv sync --locked --all-extras --no-extra litellm --no-extra all --no-extra crewai`.

`uv run --no-sync pytest -m bench tests/bench` uses a mocked OpenAI endpoint, an in-memory
MCP server and a RudderStack client that drops events. Measurements exclude network time.
Batches with and without the SDK alternate after full garbage collections to reduce drift.

| Scenario | What runs |
| --- | --- |
| `interaction/manual` | `ai_interaction` with one `record_call`: all of it is SDK work, so it has no baseline |
| `interaction/app-context` | `interaction/manual` with a 50-key nested context: each value is `{"a": i, "b": "value-i", "c": [1, 2, 3], "d": {"e": True}}` |
| `interaction/openai` | `ai_interaction` with one wrapped chat completion |
| `interaction/openai-stream` | The same, streamed: 100 content chunks |
| `interaction/openai+content` | A 4 KB prompt and a 4 KB answer, `capture_content` and `emit_llm_calls` on, all masked |
| `interaction/openai+content-cjk` | The same with CJK text with fullwidth punctuation as prompt and answer |
| `interaction/openai+content-emoji` | The same with emoji with ZWJ sequences as prompt and answer |
| `interaction/openai+spans` | `interaction/openai` with `emit_spans` |
| `interaction/openai-stream+spans` | `interaction/openai-stream` with `emit_spans` |
| `mcp/tools-call` | One `tools/call` through `wrap_mcp_server`, over in-memory transports |

Each run reports p50 and p99 per call, CPU time (`time.process_time_ns`), extra garbage collections per 10,000 calls and, from a separate pass under `tracemalloc`, the extra peak memory one call needs and the memory still held per call afterwards.  `BENCH_OPS`, `BENCH_BATCHES` and `BENCH_MEMORY_OPS` scale a run; `-k` picks scenarios; `BENCH_GATE=1` checks the memory budget; results go to `tests/bench/results/python.json`.

## Load

`uv run --no-sync pytest -m load tests/load` runs 200 asyncio workers at a target of 500 interactions per second. Nine in ten interactions make two wrapped `AsyncOpenAI` calls with a tool call between them, and every tenth makes one streamed call instead; every fiftieth provider request fails with HTTP 429. Each interaction is followed by an MCP `tools/call` carrying the interaction's ID. Events go through `rudder-sdk-python` to a local data plane. In the first phase, workers wait while the client's queue is half full, so a fast machine cannot overflow it (see [Delivery](#delivery)). A second phase repeats the workload while the data plane answers HTTP 500, and lets the queue fill.

The run fails if any prompt, answer or tool-call event goes missing while the data plane is healthy, a second-phase event is neither delivered, refused by the full queue, nor lost after the client's retries, an interaction stays open, an MCP map grows past its cap (lowered to 2,000 so a short run evicts), the SDK reports an `internal` error, live memory blocks after a full collection grow more than 25% (plus 50,000 blocks) from the end of warm-up, the data plane rejected nothing in the second phase, or the flush after it recovers does not finish. On CI (a self-hosted `arc-amd64` runner, CPython 3.12.15), one process reached 229 interactions per second over 5 minutes, and all 206,232 prompts, answers and tool calls it sent arrived. In the second phase the full queue refused 88,671 events, and live memory blocks went from 780,000 after warm-up to 772,000 at the end. Pull requests run 30 seconds; `main` and a nightly job run 5 minutes. `LOAD_SECONDS`, `LOAD_RATE` and `LOAD_WORKERS` change the run.

### Delivery

Events leave through the `rudder-sdk-python` client you pass to `configure(analytics=...)`. It holds them in an in-memory queue (`max_queue_size`, 10,000) and uploads batches of up to `upload_size` events (100) from `thread` upload threads (1). Each thread waits for one batch's round trip before it sends the next, so delivery tops out near `thread × upload_size ÷ round trip`: with a 100 ms round trip, 920 events per second with one thread and 3,660 with four. In the load test's workload an interaction and its MCP call send three events. In its CPU-bound process the upload thread competes with the workers for the interpreter: on 2-core GitHub-hosted runners it fell below 500 events per second, fewer than the workers produced, which is why the first phase waits on the queue.

Past that rate the queue fills, and the client refuses each further event: it logs `analytics-python queue is full` for each one, and the SDK reports `limit_reached` (to `on_error` at most once a minute, otherwise one warning). Your code is unaffected. While the data plane is down, the client retries each batch up to `max_retries` times (10 by default, with exponential backoff), then drops it and passes it to the client's own `on_error`; meanwhile the queue fills and refuses new events. The SDK's memory stays flat either way.

To deliver more, raise `thread` or `upload_size` (a batch stops growing once it reaches 4 MB), or spread the work over more processes. With more than one thread, rudder-sdk-python 2.2.1 stops only one of them on `shutdown()`; the rest keep running until the process exits, so create the client once per process. A larger `max_queue_size` absorbs bursts, at the cost of memory, but not a sustained excess.

## Limits

See [interaction limits](api.md#functions-and-types), [event size](events.md) and [delivery](#delivery).

Captured content keeps 64 levels of nesting and at most 100,000 values of each captured value (a context, a content field, a tool argument or result), counting a shared object at each place it appears; later values are left out. Input messages over that budget lose their newest messages, which the event size trim would otherwise keep. Only captured content is budgeted: `result_size_bytes`, MCP status and signals, and rule inputs are computed from the whole value exactly as before. They are exact up to 6.4 million values (64 times the budget); past that the work stops, which bounds a generated or endless value. Modules, frames and other runtime objects are left out like functions.

Nothing is raised into your code. An interaction leaves nothing behind once it ends but its ID's last end, kept for spans that get their ID late (up to `max_map_entries` IDs). A span that gets its interaction ID late is dropped if interactions with more than this many different IDs end while it is open. MCP keeps a few entries per session or interaction (call positions and argument hashes for `retry_count`), up to `max_map_entries` per map.

## Property tests

`tests/property/` runs [Hypothesis](https://hypothesis.readthedocs.io) properties with the unit tests:

- **MCP `_meta`:** any `_meta` leaves the tool result unchanged and yields one conforming `mcp_tool_called`; the join reads only bounded IDs. A `traceparent` gives a trace ID exactly when it is valid W3C.
- **Usage:** whatever an OpenAI, Anthropic or Gemini response carries as usage, the app gets the provider SDK's result (or its error) unchanged, and every event validates with non-negative integer token totals.
- **Streams:** recorded OpenAI Chat, OpenAI Responses and Anthropic streams give the same chunks and events however their bytes are split; a cut or corrupted stream reaches the app exactly as the provider SDK alone delivers it, and still ends in one conforming answer.

CI runs a fixed, derandomized set of examples; locally each run draws new ones and prints any failing example. `HYPOTHESIS_PROFILE` and `HYPOTHESIS_MAX_EXAMPLES` change both.
