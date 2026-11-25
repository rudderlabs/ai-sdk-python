# Integrations

What each integration tracks, and its edge cases. Setup snippets are in the [README](api.md#interaction-lifecycle).

## Structured output

When a model request forces exactly one named tool, matching response calls without a tool result returned before the final End count as structured output, not tool calls: they are excluded from `tool_call_count`, `tool_breakdown` and unknown-outcome declared tool events; model calls and tokens still count. This covers OpenAI Chat and Responses named function choices, Anthropic named tool choices, Bedrock Converse named tool choices, Gemini `ANY` with one allowed function name, and provider wrappers used by LangChain `with_structured_output` and Instructor, without library markers. A tool result or an already emitted tool event keeps the call real. Pause does not exclude candidates: their pending state survives JSON snapshots, and a result after resume keeps them real. Native OpenAI `response_format` / `json_schema` has no tool calls and is unchanged. Model spans apply the same rule when `gen_ai.request.tool_choice`, `gen_ai.request.toolChoice`, `ai.prompt.toolChoice` or JSON `llm.invocation_parameters` exposes the choice and message attributes expose tool identities; later input tool results or execution spans keep the tool real. Spans without that request choice retain existing accounting. Each exclusion logs the name, call ID and `structured output: forced tool with no result` through `RUDDERSTACK_AI_DEBUG`; the recording-based check command has no exclusion-reason field, so the debug log is the inspection path.

## OpenAI

```python
from openai import AsyncOpenAI
from rudderstack.ai.openai import wrap_openai

# AzureOpenAI or a compatible endpoint: provider="azure.ai.openai", "openrouter"...
client = wrap_openai(AsyncOpenAI())
```

- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on every host, including compatible endpoints (Azure, Groq, OpenRouter, Ollama, vLLM), and hides the extra chunk unless you asked for it. A request the host rejects (HTTP 400 or 422 naming the parameter, or with no error code) is sent once more as you wrote it, so a working call never breaks; once a host names the parameter, that client and its `with_options()` copies stop adding it there. Other rejections (a content filter, a prompt too long) are not resent. `stream_usage=True` always adds it (no resend), `False` never does.
- `finish_reason` uses Chat Completions' terms on both APIs: a Responses output with only tool calls is `tool_calls`, `incomplete` at `max_output_tokens` is `length`, a refusal (`message.refusal`, a Responses `refusal` part) is `refusal`; a streamed Chat Completions refusal keeps the wire's `stop`. When the answer's last call finished at `length` the answer is `response_status: incomplete` with `error_type: length`, and at `content_filter` it is `error` with `error_type: content_filter`, streamed or not, `chat.completions.parse()` raising or not; the call keeps its tokens and cost. A refusal is visible through `finish_reason` only and stays `success`. `responses.parse()` raising on truncated structured output is a failed call ([Known limitations](integrations.md#known-limitations)).
- The wrapper is a proxy: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` to code that checks the class.

`wrap_openai(client, *, analytics=None, provider="openai", stream_usage=None)`. Tracked: `chat.completions.create` / `parse` / `stream` (also under `beta.chat`), `responses.create` / `parse` / `stream`, `beta.responses.create`; sync and async, streaming or not, and copies made with `with_options()` / `copy()`. Raw-response methods and `with_streaming_response` managers emit only wrapper spans with `emit_spans=True`, without parsing the body or recording product calls. Not tracked: a non-streamed `responses.create(background=True)` (only queued; polling is not intercepted). Extra: `openai>=2.0.0,<4`.

- `provider` is the label as you pass it: an `AzureOpenAI` client is not detected, so pass `provider="azure.ai.openai"`; likewise `"openrouter"`, `"litellm"`, `"vllm"`...
- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on every host, including Azure, Groq, OpenRouter, Ollama and vLLM, and hides the extra chunk unless you asked for it. A request the host rejects with HTTP 400 or 422 that names the option or carries no error code is sent once more without it; only a rejection naming it stops the wrapper adding it for that base URL, shared with `with_options()` / `copy()` copies. Coded rejections (a content filter, a prompt too long) are never resent. `stream_usage=True` always adds the option without fallback; `False` never adds it. Without usage, a streamed call has no tokens and no cost.
- `finish_reason` uses Chat Completions' terms on both APIs: a Responses output with only tool calls is `tool_calls`, `incomplete` at `max_output_tokens` is `length`, a refusal (`message.refusal`, a Responses `refusal` part) is `refusal`; a streamed Chat Completions refusal keeps the wire's `stop`. A last answer cut off at `length` (also when `chat.completions.parse()` raises on it) is `response_status: incomplete`, a filtered one (`content_filter`) is `error`; both keep their billed usage and cost. A refusal stays `success`. A `failed` Responses object is a failed call; `cancelled` is a cancelled call, unpriced. A Responses stream that ends without its terminal event is a failed call (`api_error`) with the tokens seen so far, unpriced.
- Tokens: `cached_tokens` is `cached_input_tokens`; `reasoning_tokens` (Chat `completion_tokens_details`, Responses `output_tokens_details`) is `reasoning_tokens`.
- `service_tier` from the response (`default`, `auto` and `standard_only` are `standard`, `priority` is `fast`, `batch` and `flex` as sent, anything else `other`), and Responses hosted tools billed per call (`web_search_call`, `file_search_call`, `code_interpreter_call`, `image_generation_call`) as `server_tool_call_count`.
- Tools: function, custom and hosted calls count (with `n > 1`, from every choice). OpenAI tool results carry no error flag; top-level `successful: false` counts as a failed call (`api_error`), while other outputs retain an unknown outcome; see [Tool output failures](#tool-output-failures). Responses `mcp` tool calls carry their `server_label` as `mcp_server`, but get no RudderStack `_meta`: OpenAI's servers make them.
- The wrapper is a proxy and never modifies the client: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` (or `client.unwrapped`) to code that checks the class.
- Gateways: a gateway's own cost wins over a registered price: `usage.cost` (OpenRouter, a LiteLLM proxy's streamed usage), then the LiteLLM proxy's `x-litellm-response-cost` header (`str(float)`, scientific notation too). A blank or invalid value falls back to the registered price. A LiteLLM proxy rewrites the body's `model` to the alias you asked for: the `x-litellm-model-name` header names the deployment that served it, and becomes `model`. With `provider="openrouter"` or `"litellm"`, a call with a vendor-prefixed model (`openai/gpt-4o`) is reported under that vendor (`openai`), with the full name in `model`; `requested_model` is added when a router or fallback served another model (not for a dated version of the same one). OpenRouter's final streamed chunk (usage plus one empty choice repeating `finish_reason`) is counted once.

## CrewAI

```python
from rudderstack.ai.crewai import instrument_crewai

instrument_crewai()
crew.kickoff()  # one answer with native model calls, tools and agent attribution
```

Tracks CrewAI's default native providers and its LiteLLM path. Kickoffs flush their events automatically; direct Agent/Flow runs need `flush()` from `rudderstack.ai.crewai` inside `ai_interaction`. See [scoping, content, deduplication and dependency compatibility](integrations.md#crewai).

```python
from rudderstack.ai.crewai import instrument_crewai

instrument_crewai()  # once, before kickoff; uses the configured analytics client
crew.kickoff()
```

`instrument_crewai(*, analytics=None)` observes CrewAI's process-global event bus at emission, including its default native providers. The `is_litellm=True` workaround is no longer needed. Importing `rudderstack.ai` or `rudderstack.ai.crewai` does not import CrewAI; installing the `crewai` extra enables instrumentation.

- **Scope:** every event belongs only to the interaction copied from its emit site. `Crew.kickoff` and native `Crew.akickoff` establish an interaction when none is active, and wait only for SDK recording before ending it; `kickoff_async` delegates to the patched kickoff. Within an explicit interaction the caller owns the answer boundary. No global "current crew" fallback is used. Crew streaming workers own their kickoff boundary; finish consuming the stream inside your explicit interaction.
- **Model calls:** one record per provider request; local function-result completions are excluded. Native requests using `available_functions` are recorded from response metadata before execution when CrewAI omits their provider completion event. Provider comes from the emitting LLM's provider/class, or the LiteLLM model prefix, through the shared provider aliases. Model comes from the event. Usage is per request, not the crew's cumulative usage; Anthropic input already includes cache reads and writes. OpenAI cached/reasoning tokens, Gemini prompt/thinking tokens and Bedrock Converse cache usage are mapped too. Response IDs deduplicate native-client wrappers and `instrument_litellm()`, in either recording order. Failures are left to the wrapper only when the client serving that sync or async request is wrapped (or LiteLLM is instrumented), so a wrapped sync client does not hide an unwrapped async failure. Calls carry `agent_role` as `agent_name`, normalised finish reasons and start/end timing paired by `call_id`.
- **Cost:** register prices for your models. CrewAI events have token usage, but no billed cost. Cache reads and writes receive their registered rates. Anthropic's event does not retain cache-write TTL, so this integration uses the default cache-write rate; one-hour cache writes cannot be priced separately from these events.
- **Errors:** LLM failures carry only a string, with no exception/status attribute on the source. Explicit HTTP codes and exception names in it feed the shared classifier: a 401 is `auth_error`, a 429 `rate_limit`; a missing model's 404 and unstructured text become `api_error`. Tool error events retain exceptions and use the full classifier. Error strings are never stored as content.
- **Tools:** requested tools in native responses count even with content capture off or when execution never follows. Provider request IDs and tool names join them with usage events so each execution counts once. Usage events record the name, agent, outcome and measured duration. `ToolUsageErrorEvent`, `ToolUsageFinishedEvent.failure` and `ToolFailureDetectedEvent` mark failures; cache hits count as successful logical uses with zero execution duration. Started/error/finished events of the same execution are counted once, including provider-wrapper tool calls matched through the core. Failure-detected events join the execution by agent identity and tool name even though CrewAI emits them from the agent rather than the tool. Args/results reach declared tool-event rules only with `capture_content=True`; emitted content uses the shared masking pipeline. With content capture off, no prompt, answer, tool args or result text is retained by this integration.
- **Lifecycle:** instrumentation is idempotent. `uninstrument_crewai()` flushes, restores emit and kickoff methods it still owns. The tested floor is CrewAI 1.15.39 (`>=1.15.39,<2`). Its dependency constraints require OpenAI 2, MCP 1 and Pydantic below 2.13; the repository tests it in a separate pinned `crewai` group.

For `Agent.kickoff`, `LiteAgent` or `Flow.kickoff` without a crew, flush explicitly **before leaving the interaction**, even on failures. RudderStack's general `flush()` does not wait for CrewAI event recording:

```python
from rudderstack.ai import ai_interaction
from rudderstack.ai.crewai import flush

with ai_interaction(user_id="user_42"):
    try:
        result = agent.kickoff("Explain the result")  # or flow.kickoff()
    finally:
        flush()  # waits only for SDK recording; preserves the run's outcome
```

`flush()` waits up to one second for SDK event recording in the current interaction (or all SDK recording when called outside an interaction). It never waits for application handlers. Events are recorded synchronously at emission, so completed direct runs normally have no pending SDK work. Concurrent emitters are tracked with a per-interaction counter. The return value reports whether SDK recording completed; a timeout never changes the run's outcome, and tracking errors never raise into the caller. Only timing and pairing metadata is bounded by the SDK's configured map limit.

CrewAI 1.15.39 already drains its bus before emitting `CrewKickoffCompletedEvent`. The kickoff wrappers add no bus-wide wait: they wait only for SDK recording, using a worker thread for async kickoffs. An application completion handler may keep running after kickoff returns. A successful kickoff records success and, with capture enabled, takes the final answer text from the kickoff return value (including after-kickoff callbacks). A raised kickoff retains the exception's outcome mapping. SDK wait timeouts never mark a successful kickoff cancelled.

## LiteLLM

```python
import litellm
from rudderstack.ai.litellm import instrument_litellm

instrument_litellm()  # once at startup
reply = litellm.completion(
    model="anthropic/claude-haiku-4-5", messages=messages, fallbacks=["gemini/gemini-3.5-flash-lite"]
)
```

Tracks `litellm.completion` / `acompletion` and `responses` / `aresponses` (sync, async, streamed), and so the frameworks built on LiteLLM: smolagents and [DSPy](integrations.md#dspy) (set to use LiteLLM); CrewAI has [its own integration](integrations.md#crewai). A call with `fallbacks=` is one call, from the model that answered. Cost is LiteLLM's `response_cost`, then a registered price. LiteLLM 1.83.1 to 1.106.x require `openai<3`; 1.108.0 and later allow `openai` 3. See [docs/integrations.md](integrations.md#litellm) and the [fallback example](../examples/litellm-quickstart).

`instrument_litellm(module=None, *, analytics=None)` replaces `completion`, `acompletion`, `responses` and `aresponses` on the `litellm` module (a monkeypatch, unlike the other integrations' proxies); sync and async, streamed or not. Frameworks that call `litellm.completion` / `acompletion` are covered too: smolagents, [DSPy](#dspy) once set to use LiteLLM, and CrewAI with `is_litellm=True` (use [`instrument_crewai()`](#crewai) instead, which also covers CrewAI's native providers); a `from litellm import completion` bound before `instrument_litellm()` is not. Other functions (`text_completion`, `embedding`) pass through untracked.

- One call per public completion or Responses request: with `fallbacks=`, LiteLLM calls `litellm.acompletion` again for each attempt, and those attempts are not reported on their own. The internal completion bridge for non-OpenAI Responses providers is also excluded, including during stream iteration. The call is reported from the model that answered, with `requested_model` naming the one asked for.
- Provider: LiteLLM's `custom_llm_provider` through the shared alias table (`gemini` -> `gcp.gemini`, `vertex_ai` -> `gcp.vertex_ai`, `bedrock` -> `aws.bedrock`), else the vendor prefix of the routed model (`anthropic/...` -> `anthropic`).
- Cost: `_hidden_params["response_cost"]` (LiteLLM's price, or the provider's own cost, e.g. OpenRouter's), then `usage.cost`, then a registered price. Completion streams use `usage.cost` when the provider sends one, else a registered price. Responses streams use the terminal response's cost and usage, including cached and reasoning tokens.
- Tokens: `prompt_tokens` includes cache reads (`prompt_tokens_details.cached_tokens`, also `cached_input_tokens`) and writes (`cache_creation_input_tokens`, also `cache_write_tokens`), as the spec wants; `completion_tokens_details.reasoning_tokens` is `reasoning_tokens`. Completion streams report usage only with `stream_options.include_usage`: it is added when you pass no `stream_options`, and the extra usage-only chunk is hidden from you. Responses use `input_tokens` / `output_tokens`, `input_tokens_details.cached_tokens` / `cache_write_tokens` and `output_tokens_details.reasoning_tokens`; terminal stream events carry usage without an injected option.
- Behind a LiteLLM proxy, the proxy's model-name header (`_hidden_params["additional_headers"]["llm_provider-x-litellm-model-name"]`) names the served deployment.
- Tool calls as in the OpenAI integration: the response's (or streamed) `tool_calls` with names and arguments (for `tool_breakdown` and declared tool events), and their results from the `tool` messages or Responses `function_call_output` input items of the next request (top-level `successful: false` counts as `api_error`; other outputs retain an unknown outcome; see [Tool output failures](#tool-output-failures)). Responses also record `service_tier`, hosted tool counts and incomplete/failed/cancelled status. Response IDs deduplicate usage and tool calls.
- `instrument_litellm()` is idempotent; `uninstrument_litellm()` restores the original functions unless your code replaced them since. The `litellm` extra allows `>=1.88.6,<2` (1.88.6 is the first release without the open LiteLLM security advisories); tested with 1.103.1, 1.109.1 and 1.88.6.
- LiteLLM 1.83.1 to 1.106.x require `openai<3`; 1.108.0 and later allow `openai` 3. With an older LiteLLM, install `openai` 2, or track a LiteLLM proxy through `wrap_openai` instead.

### CrewAI through LiteLLM

Use [`instrument_crewai()`](#crewai) instead: it tracks CrewAI's native providers too, so the `is_litellm=True` workaround is no longer needed. With both on, each call is counted once.

### DSPy

Verified with `dspy` 3.4.1 and `litellm` 1.109.1 on Anthropic: native tool calls, `dspy.streamify`, prompt caching, provider errors, and retries and structured-output repairs (forced in the test). Each `completion` is one call, and each retry or repair another; capture off kept prompts, answers and tool arguments out of the events.

```sh
pip install "dspy==3.4.1" "litellm==1.109.1" "rudderstack-ai[dspy,litellm]==0.13.0"
```

```python
import dspy
from rudderstack.ai import ai_interaction
from rudderstack.ai.dspy import instrument_dspy
from rudderstack.ai.litellm import instrument_litellm

instrument_litellm()
instrument_dspy()  # once at startup, on the dspy.configure owner thread/task
dspy.configure(
    lm=dspy.LM("anthropic/claude-haiku-4-5", engine="litellm"),
)
with ai_interaction(user_id=user_id, conversation_id=chat_id):
    prediction = program(question=question)
```

- Set `engine="litellm"`: DSPy's default engine can pick its native client and bypass LiteLLM.
- A hit in DSPy's response cache (on by default) sends no request and records no call. That cache keeps full responses on disk whatever `capture_content` says; pass `cache=False` to `dspy.LM` (or set it with `dspy.configure_cache`) to keep them off disk.
- Prompt caching was verified with `cache_control` blocks passed through `dspy.LM(messages=...)`, which DSPy plans to remove in 3.5; `prompt_cache=` applies to DSPy's native engine, not LiteLLM.
Tool callbacks were also verified on Anthropic `claude-haiku-4-5`: ReAct recorded one success and one timeout with four model calls, native function calling joined one request/execution, and concurrent interactions, `acall`, `asyncify`, and content-off runs passed.

- `instrument_dspy()` records `dspy.Tool` executions, including text-selected `dspy.ReAct` tools and failures. Native function calling is optional. ReAct's internal `finish` sentinel is excluded; application tools named `finish` still count. Model calls stay with `instrument_litellm()`.
- Native function requests already counted by LiteLLM join to a uniquely identified pending request of the same tool in that interaction (argument matching and ambiguous cases are described below). Callback IDs are execution IDs, independent of `ToolCalls.ToolCall.id`. Execute native calls with a mapping of names to `dspy.Tool` objects (`call.execute({tool.name: tool})`); DSPy's list form unwraps the function and bypasses tool callbacks, as do bare Python functions.
- Tool arguments and results reach declared tool event rules only with `capture_content=True`, through the shared masking pipeline. Set `tool_breakdown=True` for counts, outcomes and measured duration without content.
- Run programs inside `ai_interaction`; tool callbacks outside an interaction record nothing and never open one. Sync calls, `acall` and `dspy.asyncify` use the execution context (`asyncify` copies context variables through AnyIO). DSPy's `ParallelExecutor` copies DSPy settings and callback ancestry, but does not copy the SDK interaction context: open/activate an interaction in each worker, or explicitly propagate a separate `contextvars.copy_context()` per submission. Callback ancestry is never used to borrow another thread's interaction.
- Repeated instrumentation is a no-op; `uninstrument_dspy()` removes only this integration's callback and disables copies in worker settings. Call both from the DSPy settings owner thread/task. Global registration reads DSPy's main config. DSPy 3.4.1 and 3.5.0 replace callbacks inside `dspy.context(callbacks=...)`; instrumentation appends its callback at the `Settings.get` dispatch boundary, preserving the application's override. Uninstrumentation restores that method and removes only our global callback.

`dspy.Tool.from_langchain()` executions are owned by the LangChain integration when `RudderStackCallbackHandler` is installed on the underlying tool (a list or callback manager) or inherited through Runnable config. DSPy records them when that handler is absent. This preserves LangChain's original exception category and counts each execution once.

Native executions with repeated names join a pending provider request only when its arguments equal the execution inputs and identify exactly one request. Comparison uses the request arguments already retained for tool rules, before masking execution content. Identical or missing arguments remain ambiguous: we record a separate execution with no provider ID and leave the requested records unresolved. Totals can therefore include both unresolved requests and unattributed executions; no outcome or arguments are assigned to a guessed provider ID. Tool callbacks are tested on 3.5.0 without LiteLLM; model-backed tests cover DSPy 3.4.1 and 3.5.0 with LiteLLM 1.109.1, including the default model type.

## Anthropic

```python
from anthropic import Anthropic
from rudderstack.ai.anthropic import wrap_anthropic

# AnthropicBedrock: provider="aws.bedrock"; AnthropicVertex: "gcp.vertex_ai"
client = wrap_anthropic(Anthropic())
```

`wrap_anthropic(client, *, analytics=None, provider="anthropic")`. Tracked: `messages.create` (including `stream=True`), `messages.parse`, the `messages.stream()` helper, the same under `beta.messages`, and every model call of `beta.messages.tool_runner()`; sync and async, and `with_options()` / `copy()` copies. `with_raw_response` emits only wrapper spans with `emit_spans=True`, without parsing the body or recording product calls. `AnthropicBedrock` and `AnthropicVertex` are not detected: pass `provider="aws.bedrock"` or `"gcp.vertex_ai"`. Extra: `anthropic>=1.0.0,<2`.

- `finish_reason` is Anthropic's `stop_reason` as sent (`end_turn`, `tool_use`, `max_tokens`, `refusal`...). A last answer at `max_tokens` is `incomplete` with `error_type: length`; `refusal` stays `success`. A stream that ends without `message_stop` is a failed call (`api_error`) with the tokens seen so far, unpriced.
- `input_tokens` includes cache reads and writes, so totals mean the same for every provider; cache reads are also `cached_input_tokens`, writes `cache_write_tokens`, and one-hour writes (`cache_creation.ephemeral_1h_input_tokens`) `cache_write_1h_tokens`. `usage.output_tokens_details.thinking_tokens`, when reported, is `reasoning_tokens`.
- `usage.service_tier` is `service_tier` (Priority Tier is `other` for provider `anthropic`, `fast` for others; fast mode, `usage.speed: fast`, is `fast`), and `usage.server_tool_use` counts (`web_search_requests` is `web_search`) are `server_tool_call_count`.
- Tool calls are the `tool_use`, `server_tool_use` and `mcp_tool_use` blocks; `mcp_tool_use` carries its `server_name` as `mcp_server`. A tool's error comes from the `tool_result` block (`is_error`) a later request in the same interaction sends back: run the whole tool loop inside one `ai_interaction`.

## Google Gen AI (Gemini and Vertex AI)

```python
from google import genai
from rudderstack.ai.google_genai import wrap_google_genai

client = wrap_google_genai(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
vertex = wrap_google_genai(genai.Client(vertexai=True, project="my-project", location="us-central1"))
```

Provider `gcp.gemini` for the Gemini API, `gcp.vertex_ai` for a Vertex AI client (`provider=` overrides it); the two are [priced separately](events.md#cloud-model-ids-and-pricing). Thinking tokens (`thoughts_token_count`) are output tokens and `reasoning_tokens`. `embed_content` and other methods pass through untracked ([details](integrations.md#google-gen-ai-gemini-and-vertex-ai)).

`wrap_google_genai(client, *, analytics=None, provider=None)`. Tracks `models.generate_content`, `models.generate_content_stream` and the `send_message` / `send_message_stream` of chats from `chats.create`, sync and async (`client.aio`), including parallel function calls and automatic function calling. Provider is `gcp.gemini` for the Gemini API and `gcp.vertex_ai` for a Vertex AI client (`vertexai=True`), as in every other integration; `provider=` overrides it, used as given. The two are priced separately: register a price for each provider you call. A price registered for `google` still prices `gcp.gemini`, and one for `google.vertex` `gcp.vertex_ai` (a price for the exact provider wins). `model` is the response's `model_version`, else the requested model. Extra: `google-genai>=2.0.0,<3`.

- Tokens: input is `prompt_token_count` (which already includes `cached_content_token_count`) plus `tool_use_prompt_token_count`; output is `candidates_token_count` plus `thoughts_token_count`, and `thoughts_token_count` is also `reasoning_tokens`. So input + output equals Google's `total_token_count`, and thinking tokens are priced once, at the output rate. `cached_content_token_count` is `cached_input_tokens`. Without `thoughts_token_count` there is no `reasoning_tokens`.
- Streamed `usage_metadata` is a running total: the last value wins, never a sum.
- Tool calls come from the response's `function_call` parts: Gemini reports `finish_reason` `STOP` for them too. `finish_reason` uses the shared values: `STOP` is `stop`, or `tool_calls` when the response calls a function; `MAX_TOKENS` is `length`; `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII` and the image safety reasons are `content_filter`, and so is a blocked prompt (`prompt_feedback.block_reason`, a successful call with no candidates). Other values pass through as Google sends them.
- Automatic function calling (Python functions in `config.tools`) makes one request per round. Each counts in `llm_call_count` and its function calls in `tool_call_count`. Without streaming, Google returns only the last request's usage, so the call is reported with that usage and left unpriced. A stream reports every request's usage, except on google-genai versions that do not stream the function-calling rounds: those are recovered from the history without usage, and the call is left unpriced.
- Each `executable_code` part (Gemini's hosted code execution) is a `code_execution` tool call. Vertex AI's streamed function-call arguments (`partial_args`) are joined into one call.
- A function response tells its outcome by Google's convention: an `error` key is a failed tool call (an `output` key is its result). The Gemini API sends no function call `id`, so a response can only be tied to its call (for `tool_breakdown` errors) when the model sent one.
- Errors map by HTTP status: 429 `RESOURCE_EXHAUSTED` is `rate_limit`, 400 `INVALID_ARGUMENT` and 422 are `invalid_request`, 401 and 403 `PERMISSION_DENIED` are `auth_error`, 408 and 504 are `timeout`.
- `embed_content` and every other method pass through untracked: AI events v0.4 has no embedding event.

## Amazon Bedrock (Converse)

```python
import boto3
from rudderstack.ai.bedrock import wrap_bedrock

client = wrap_bedrock(boto3.client("bedrock-runtime", region_name="us-east-1"))
```

`wrap_bedrock(client, *, analytics=None)`; the provider is always `aws.bedrock`. Tracked: `converse` and `converse_stream` of a boto3 `bedrock-runtime` client, for every model Converse supports. Other methods pass through. For Anthropic's own `AnthropicBedrock` client, use `wrap_anthropic(..., provider="aws.bedrock")` instead. Extra: `boto3` / `botocore` `>=1.37.24,<2`.

- Events carry the request's `modelId` as the model (Claude IDs use the canonical family name; other inference profile IDs stay as sent; see [Cloud model IDs and pricing](events.md#cloud-model-ids-and-pricing)), and the AWS request ID (`ResponseMetadata.RequestId`) as `response_id`.
- Usage: Bedrock's `inputTokens` excludes the prompt cache, so `input_tokens` is `inputTokens + cacheReadInputTokens + cacheWriteInputTokens`, with cache reads also in `cached_input_tokens` and writes in `cache_write_tokens`. Streams take usage from the `metadata` event.
- `stopReason` becomes `finish_reason`: `end_turn` and `stop_sequence` are `stop`, `tool_use` is `tool_calls`, `max_tokens` is `length`, `guardrail_intervened` and `content_filtered` are `content_filter`; other values pass through. As for every integration, a last answer with `length` is `incomplete` and one with `content_filter` is `error`.
- Tools: every `toolUse` block counts as a tool call (streamed input is assembled per content block); `toolResult` blocks you send back feed `tool_breakdown` and declared tool events (`status: "error"` counts as an error).
- Errors: botocore's `ClientError` maps by its error code and HTTP status (`ThrottlingException` is `rate_limit`, `ValidationException` is `invalid_request`, `AccessDeniedException` is `auth_error`, `ModelTimeoutException` is `timeout`). A `converse_stream` that fails while you read it (botocore raises `EventStreamError`) or that ends without `messageStop` records a failed call. An interaction the wrapper opened for the call ends with it; your own `ai_interaction` stays open, so you can retry inside the same answer.
- Breaking out of the stream loop or calling `response["stream"].close()` records the call as `cancelled`, with its partial tokens left unpriced.
- The wrapper is a proxy over the boto3 client; `client.unwrapped` (or `rudderstack.ai.unwrap(client)`) returns the original.

## LangChain and LangGraph

One callback handler covers LangChain, LangGraph and Deep Agents. Pass it in the run's `config`, not to a model's constructor (a handler that sees only model runs makes each model call its own answer, and logs a warning).

```python
from rudderstack.ai.langchain import RudderStackCallbackHandler

handler = RudderStackCallbackHandler()

result = graph.invoke(
    {"messages": [("user", question)]},
    config={
        "callbacks": [handler],
        "configurable": {"thread_id": chat_id},
        "metadata": {"user_id": user_id, "feature": "support_agent"},
    },
)
```

- Outside `ai_interaction`, the handler opens one interaction per root run (`invoke` / `stream`) with identity from `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Without `conversation_id`, LangGraph's `thread_id` is the conversation.
- With a checkpointer, each `invoke` is one turn; resuming an interrupted graph (`Command(resume=...)`) opens a new interaction without a prompt event.
- A graph that stops at `interrupt()` ends its answer with `response_status: paused` and `pause_reason: human_input` (inside `ai_interaction` too, unless a later call answers it), so nothing is left open while it waits, even across processes. To report the resume as the same turn, pass the same `interaction_id` in the metadata of both runs, for example one derived from the `thread_id`; `Send` branches and subgraphs stay in that interaction. See [examples/langgraph-checkpoint](../examples/langgraph-checkpoint).
- A wrapped OpenAI or Anthropic client called directly from a graph node cannot see the handler's interaction. Wrap the run in `ai_interaction` to join them (that also turns on classification, which handler-opened interactions skip).
- `usage_breakdown[].agent_name` comes from the `agent_name` / `lc_agent_name` metadata (LangChain agents and Deep Agents subagents set it) or an `agent:<name>` tag. Providers are reported with their OpenTelemetry names (`aws.bedrock`, `gcp.vertex_ai`, `azure.ai.openai`...). See [Deep Agents across Claude and Gemini](../examples/deep-agents).
- A model run's usage is summed over its prompts. A stream the consumer stops or a cancelled run is a cancelled call that keeps the tokens streamed so far (summed over chunks, as LangChain merges them), unpriced.

`RudderStackCallbackHandler(*, analytics=None, emit_prompt=True, trigger="user", agent_name=None)`: `emit_prompt` sends `ai_user_prompt_created` for interactions the handler opens, `trigger` is theirs (`"system"` for background agents), `agent_name` is the default `agent_name`. Pass it in the run's `config`, not to a model's constructor: a handler that sees only model runs makes each model call its own answer, and logs a warning once. Extra: `langchain-core>=1.2.0,<2`.

- Outside `ai_interaction`, the handler opens one interaction per root run (`invoke` / `stream`) with identity from `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Without `conversation_id`, LangGraph's `thread_id` is the conversation.
- With a checkpointer, each `invoke` is one turn; resuming an interrupted graph (`Command(resume=...)`) opens a new interaction without a prompt event.
- A graph that stops at `interrupt()` ends its answer with `response_status: paused` and `pause_reason: human_input` (inside `ai_interaction` too, unless a later call answers it), so nothing is left open while it waits, even across processes. To report the resume as the same turn, pass the same `interaction_id` in the metadata of both runs, for example one derived from the `thread_id`; `Send` branches and subgraphs stay in that interaction. See [examples/langgraph-checkpoint](../examples/langgraph-checkpoint).
- With `emit_spans=True`, direct wrapped provider calls and manual spans inherit the handler's run context. With spans off, wrap the run in `ai_interaction` to join direct provider calls; that also allows classification when configured. Handler-opened interactions are never classified.
- `usage_breakdown[].agent_name` comes from the `agent_name` / `lc_agent_name` metadata (LangChain agents and Deep Agents subagents set it), an `agent:<name>` tag, the parent run's agent, the handler's `agent_name`, or the root graph/agent run name as a fallback ([multi-agent](events.md#multi-agent)). Providers (`ls_provider`) are reported with their OpenTelemetry names (`aws.bedrock`, `gcp.vertex_ai`, `gcp.gemini`, `azure.ai.openai`...).
- Batched generations are aggregated into one model call. A stream the consumer stops or a cancelled run is a cancelled call that keeps the usage LangChain emitted so far (summed over its merged chunks), unpriced; an interaction the handler opened that no callback touches for 10 minutes is ended as `cancelled`. Retriever child model runs stay attached to their root interaction.
- Tools: a `ToolMessage` with `status="error"` is a failed tool call; `parent_tool` comes from `parent_tool` / `parent_tool_name` metadata or the enclosing tool run (a Deep Agents `task`). A failure a wrapped client already recorded is not counted twice.
- Gemini models whose output tokens leave out thinking get the gap to `total_tokens` added back as output and `reasoning_tokens`. A streamed `ChatOpenAI` call has no `response_id` (langchain-openai replaces it with a run ID).
- `finish_reason` is the provider's as LangChain passes it (`finish_reason` or `stop_reason` in the response metadata, else the generation info's `finish_reason` / `finishReason`). A Gemini model's (`gcp.gemini`, `gcp.vertex_ai`) reasons are mapped as for [Google Gen AI](#google-gen-ai-gemini-and-vertex-ai): `STOP` `stop`, `MAX_TOKENS` `length` (an `incomplete` answer), the safety and other blocked reasons `content_filter` (an `error`).
- Outbound MCP calls (`langchain-mcp-adapters`) get no `_meta`: the handler sees callbacks, not the MCP client's requests.

## Claude Agent SDK

`tracked_query` is a drop-in for `claude_agent_sdk.query()`. Cost, tokens and per-model usage come from the SDK's `ResultMessage`.

**Without an outer `ai_interaction`, each run opens its own interaction** (one per turn for streaming input). Use `require_interaction=True` on `tracked_query` or `tracked_messages` to require a current interaction: otherwise it warns once and passes the stream through untracked.

Pass `agent_name` to `tracked_query` or `tracked_messages` to label a run, for example `tracked_messages(query(prompt=question), agent_name='router')`. Runs named `router`, `main` and `summarizer` inside one interaction produce separate `usage_breakdown` entries with `agent_name`, tokens and cost. Claude subagent names take precedence; calls and tools without a derived subagent name use the run's name. Omitting the option preserves unnamed main-loop groups. An untracked stream with `require_interaction=True` ignores it.

Pass `primary=True` to `tracked_query` or `tracked_messages` to use that run's main model (the served model of its main-loop calls) for `primary_model` and `primary_provider`. For router (haiku) → main (sonnet, primary) → summarizer (haiku), the primary model stays sonnet. The option works with `agent_name`; if several runs are marked, the last started marked run with a successful result wins, regardless of result or cleanup order. It defaults to `False`, preserving the last-successful-call rule. A marked run that records no successful call leaves that rule in place; a successful result stays primary even if a later consumer or stream error occurs. An untracked stream ignores it.

Claude model names in events use the family name: `us.anthropic.claude-haiku-4-5-20251001-v1:0` and `claude-haiku-4-5@20251001` both become `claude-haiku-4-5`. Each deployed raw ID is priced and credited once with its own usage, including when one usage alias covers multiple deployed IDs. Provider hints and providers observed in the run win over environment fallback. Without either, short Claude model names use `CLAUDE_CODE_USE_BEDROCK=1` or `CLAUDE_CODE_USE_VERTEX=1` from the query options environment, falling back to `os.environ` when no environment is supplied. An explicit `env={}` keeps the environment empty.

This changes exact model values in `primary_model`, per-call `model` and `usage_breakdown[].model` across integrations. Claude IDs are lowercased and repeatedly stripped of cloud profile and Anthropic vendor prefixes, Bedrock versions, Vertex `@` suffixes and eight-digit date stamps. `-latest` and other aliases remain distinct. Update exact-value filters and dashboard joins to the canonical family name (for example, `us.anthropic.claude-opus-5` → `claude-opus-5`), and combine historical deployment-specific groups when comparing totals. Other providers' IDs remain unchanged; pricing and credit hooks receive the raw ID.

```python
from claude_agent_sdk import ClaudeAgentOptions
from rudderstack.ai.claude_agent_sdk import tracked_query


def save_usage(snapshot):
    if snapshot is None:
        session.delete_usage()  # delete the persisted baseline after an unfinished run
    else:
        session.save_usage(snapshot)  # JSON-serialisable; save with the session ID


async for message in tracked_query(
    prompt=question,
    options=ClaudeAgentOptions(resume=session.id),  # resume=None on the first turn
    usage_baseline=session.usage,  # None on the first turn
    on_usage_snapshot=save_usage,
    user_id=user_id,
):
    ...  # fully consume the stream before ending an outer interaction
```

`on_usage_snapshot` is called exactly once at stream close, after unfinished-turn cleanup, with the latest fresh result snapshot (the same value `usage_snapshot(result)` returns), or `None` when the run ends without a result, or its last result is cancelled or empty; an error result that reports usage is still a valid baseline. A run that throws or has an unfinished later turn also delivers `None`. Each accepted streaming-input prompt needs a result: the snapshot stays stale until no accepted prompts remain unanswered, even before any user message or assistant output. Save on a value and delete your persisted baseline on `None`. It also runs for an untracked stream with `require_interaction`. Sync and async callbacks are accepted; async callbacks run without delaying stream close. Callback failures are reported through `configure(on_error=...)` as `user_callback`, without breaking the stream. `usage_snapshot(result)` still works independently. Use `contextlib.aclosing` when you may stop consuming an async stream early, so cleanup and the callback run promptly:

```python
from contextlib import aclosing

async with aclosing(tracked_query(prompt=question, on_usage_snapshot=save_usage, user_id=user_id)) as stream:
    async for message in stream:
        if should_stop(message):
            break
# Cleanup and save_usage have run before ending an outer interaction.
```

End an interaction **after the tracked stream is fully consumed**, or pass an explicit status to `interaction.end(status=...)`. Ending while a provider stream is still unread records an empty `cancelled` answer. To return a stream from a handler, use `interaction.bind(stream)` to keep the interaction alive during consumption.

**Resumed and continued sessions.** On `resume` / `continue_conversation`, on later turns of a `ClaudeSDKClient` and on later results of a streaming-input `query()`, the SDK reports usage and cost for the whole session so far. The SDK subtracts the previous result it saw in this process; across processes, store `usage_snapshot()` and pass it as the next turn's `usage_baseline`. For `tracked_messages` of a known resumed session, pass `resumed=True`. Unknown restored history is detected when the main model’s excess input plus cache tokens, after subtracting all same-model calls this turn, exceeds the first main call’s input plus cache tokens; this allows one small title call ([shared threshold cases](../spec/fixtures/claude-restored-usage-v0.1.json)). Without a baseline, a resumed turn counts its own tokens and prices them with your registered prices (no cost when none is registered). Turns it opens are classified only with `classify=True`.

**Statuses.** A turn stopped at `max_turns` or `max_budget_usd`, or cut off at `max_tokens`, is `response_status: incomplete`; a tool deferred by a `PreToolUse` hook ends it `paused` (`pause_reason: deferred_tool`). `modelUsage.thinkingTokens` is `reasoning_tokens` when the CLI records it.

Exports: `tracked_query(*, prompt, options=None, transport=None, analytics=None, usage_baseline=None, on_usage_snapshot=None, require_interaction=False, agent_name=None, primary=False, **interaction)` (a drop-in for `query()`), `tracked_messages(messages, *, analytics=None, prompt_text=None, usage_baseline=None, resumed=False, on_usage_snapshot=None, require_interaction=False, agent_name=None, primary=False, **interaction)` for your own message stream, `record_claude_result(result, interaction=None, *, calls_by_model=None, primary_model=None, usage_baseline=None, agent_name=None, end=True, **interaction)` for a single `ResultMessage` (`calls_by_model`: API calls per `model_usage` key; default `num_turns` for the main model's row, 1 for the others), and `usage_snapshot(result)`. The interaction fields (`user_id`, `conversation_id`, `feature`, `classify`...) go in as keyword arguments. Extra: `claude-agent-sdk>=0.2.82,<0.3`.

Pass `agent_name` to `tracked_query` or `tracked_messages` to label a run, for example `tracked_messages(query(prompt=question), agent_name='router')`. Runs named `router`, `main` and `summarizer` inside one interaction produce separate `usage_breakdown` entries with `agent_name`, tokens and cost. Claude subagent names take precedence; calls and tools without a derived subagent name use the run's name. Omitting the option preserves unnamed main-loop groups. An untracked stream with `require_interaction=True` ignores it.

Pass `primary=True` to `tracked_query` or `tracked_messages` to use that run's main model (the served model of its main-loop calls) for `primary_model` and `primary_provider`. For router (haiku) → main (sonnet, primary) → summarizer (haiku), the primary model stays sonnet. The option works with `agent_name`; if several runs are marked, the last started marked run that records a successful call wins, regardless of result or cleanup order. It defaults to `False`, preserving the last-successful-call rule. A marked run that records no successful call leaves that rule in place; a successful result stays primary even if a later consumer or stream error occurs. An untracked stream ignores it.

Event model names use the Claude family name across direct Anthropic, Bedrock and Vertex calls, with cloud prefixes, deployment versions and dates removed. Provider hints and usage observed in the run take precedence; without them the adapter reads `CLAUDE_CODE_USE_BEDROCK=1` or `CLAUDE_CODE_USE_VERTEX=1` from the query's `options.env`, or `os.environ` when no environment is supplied.

With `emit_llm_calls` and `capture_content`, the adapter records each model group as one call per assistant message so every call event can carry `input_messages`, `output_text` and `output_tool_calls`: the event count and per-event tokens differ from `capture_content` off (one event per group), while totals, `llm_call_count` and `ai_response_received` stay the same. The CLI's default system prompt, CLAUDE.md, tool definitions and history from before the stream are not visible, so they are not in `input_messages`. See [docs/events.md](events.md#ai_llm_response_received).

- **Interaction ownership. Without an outer interaction, each run opens its own** (one per turn for streaming input). Both entry points accept `require_interaction=False`; set it to `True` to warn once and pass through untracked when no interaction is current.
- **Persisting usage.** `on_usage_snapshot` is called exactly once at stream close after the first read, after unfinished-turn cleanup, with the latest fresh result snapshot (the same value `usage_snapshot(result)` returns), or `None` when the run ends without a result, or its last result is cancelled or empty; an error result that reports usage is still a valid baseline. A run that throws or has an unfinished later turn also delivers `None`. Each accepted streaming-input prompt needs a result: the snapshot stays stale until no accepted prompts remain unanswered, even before any user message or assistant output. Save on a value and delete your persisted baseline on `None`. It also runs for an untracked stream with `require_interaction`. Sync and async callbacks are accepted; async callbacks run without delaying stream close. Callback failures are reported through `configure(on_error=...)` as `user_callback`, without breaking the stream. `usage_snapshot(result)` still works independently. An early `break` needs `contextlib.aclosing` (see the [README example](integrations.md#claude-agent-sdk)) or `await stream.aclose()` for the callback to run promptly.
- **Stream lifetime.** End an outer interaction only after fully consuming the tracked stream, or pass an explicit status to `end(status=...)`. Ending while a provider stream is unread records an empty `cancelled` answer. `interaction.bind(stream)` keeps an interaction alive when a handler returns a stream.
Python starts the run only on the first read, so a stream closed before its first read or never iterated records nothing and calls no `on_usage_snapshot` callback. Always consume or close it.

- **Resumed and continued sessions.** On `resume` / `continue_conversation`, on later turns of a `ClaudeSDKClient` and on later results of a streaming-input `query()`, the Claude Agent SDK reports usage and cost for the whole session so far. This package subtracts the previous result it saw for that session in this process; across processes, store `usage_snapshot()` and pass it as the next turn's `usage_baseline`. For `tracked_messages` of a known resumed session, pass `resumed=True`. Unknown restored history is detected when the main model’s excess input plus cache tokens, after subtracting all same-model calls this turn, exceeds the first main call’s input plus cache tokens; this allows one small title call ([shared threshold cases](../spec/fixtures/claude-restored-usage-v0.1.json)). Without a baseline, a resumed turn counts its own tokens (the main loop's from the result's per-turn usage, subagents' from their messages) and prices them with your registered prices (no SDK cost).
- **One interaction per turn.** Outside `ai_interaction`, each result is its own answer, and the turns of one stream share a conversation. `tracked_query` with `options.resume` uses `conversation_id`, else the context's, else the conversation this process already used for that session, else the session ID. With streaming input, every yielded user message starts its turn with its timestamp (and its text when the content is a string). With `tracked_query`, a turn no user message started (a background task notification) is `trigger: system` with no prompt event; `tracked_messages` keeps such turns `user`. These turns are classified only with `classify=True`.
- **`ClaudeSDKClient`**: `async for message in tracked_messages(client.receive_response()): ...`.
- **Models and tokens.** Each `model_usage` row is one model's call, adding up to the SDK's totals. Internal Claude CLI bookkeeping calls that appear only in `model_usage` are excluded when the tracked message stream proves no assistant response and no subagent used that model; a standalone `record_claude_result()` has no stream to tell them apart, so it maps every row. `thinkingTokens` in `model_usage`, when the CLI reports it, is `reasoning_tokens` (not on the resumed-without-baseline path).
- **Subagents.** A subagent's calls and tools are attributed to the `subagent_type` of the `Task` / `Agent` call that launched it (else the message's own `subagent_type`), and its tools carry that call's name as `parent_tool`. MCP tool names (`mcp__<server>__<tool>`) give `mcp_server`.
- **Statuses.** `error_max_turns` and `error_max_budget_usd` are `response_status: incomplete` with `error_type` `max_turns` / `max_budget_usd`; `stop_reason: max_tokens` is `incomplete` with `length`. Other `error_<x>` subtypes are `error` with `error_type` `<x>` (`during_execution`, `max_structured_output_retries`); a stream that ends without a result is `no_result`; an aborted run (`terminal_reason: aborted...`) or a consumer that stops reading is `cancelled`. A deferred tool (a `PreToolUse` hook returned `defer`: `deferred_tool_use`, or `terminal_reason: tool_deferred`) is `paused` with `pause_reason: deferred_tool`. claude-agent-sdk before 0.2.126 drops `terminal_reason`, so an aborted run is a success there. Consumer-injected cancellation (`CancelledError`) through `athrow` reports `cancelled`; other injected exceptions report `app_error`. Provider iteration failures retain provider classification, and the original exception is re-raised unchanged.
- The main loop's `result.usage` adds `service_tier` (`speed: fast` is `fast`), one-hour cache writes and `server_tool_use` counts to the main model's calls, shared across every deployed ID they ran under; subagent calls do not get them.
- Outbound MCP calls get no `_meta`: the CLI process makes them and the SDK has no hook to add it.

## OpenAI Agents SDK

```python
from agents import SQLiteSession
from rudderstack.ai.openai_agents import tracked_run, tracked_run_streamed

result = await tracked_run(
    triage_agent,
    question,
    tracking={"user_id": user_id, "feature": "support_agent"},
    session=SQLiteSession(chat_id),
)

stream = tracked_run_streamed(triage_agent, question, tracking={"user_id": user_id})
async for event in stream.stream_events():
    render(event)
```

`tracked_run(agent, input, *, tracking=None, **run_kwargs)` runs `Runner.run` (`tracked_run_sync`: `Runner.run_sync`) and reports the whole run, across handoffs, as one interaction; inside `ai_interaction` (or with `tracking["interaction"]`) it reports into that one instead. `run_kwargs` go to the Runner unchanged, and your `hooks` still run. `tracking` takes the interaction options plus `analytics` and `provider` (the label for every call, default `openai`, for OpenAI-compatible endpoints).

- **Model calls:** each model response is one call, attributed to the agent that made it (`agent_name` in `usage_breakdown`), with the agent's configured model name, input, output, reasoning (when the provider reports them) and cached tokens, and `finish_reason: stop` for a completed response. A response that `wrap_openai` already recorded (the same provider response ID) is counted once and gains the agent name.
- **Tools:** every tool the model requested is a tool call: function tools, hosted tools (`web_search`) and handoffs (`transfer_to_<agent>`). A local function tool also reports its duration and outcome; the Agents SDK's default failure output ("An error occurred while running the tool.") counts as a failure. Hosted tools and handoffs have no known outcome.
- **Agents used as tools:** the nested run's model calls are recorded from Agents SDK trace spans and attributed to the nested agent, with the model name the provider reported. This needs Agents SDK tracing (on by default; `RunConfig(tracing_disabled=True)` or `OPENAI_AGENTS_DISABLE_TRACING` turn it off, and then only the top-level calls are counted). The nested run's own tools are not tracked. The helpers register a process-wide trace processor once and leave exporters alone; if you replace processors with `set_trace_processors`, include `register_openai_agents_tracing()`'s processor.
- **Statuses:** a guardrail tripwire ends the run with `response_status: error` and `error_type: guardrail_trip`. A run stopped at `max_turns`, or a Responses API run cut off at the output-token limit, is `incomplete` (`error_type` `max_turns` / `length`; the last call keeps its usage). A run waiting on tool approvals (`interruptions`) is `paused` with `pause_reason: approval`. A provider error fails the call in flight (attributed to the running agent) and the run; calls before it keep their usage.
- **MCP servers:** `tool_meta_resolver=rudderstack_mcp_tool_meta()` on an `MCPServerStdio` / `MCPServerStreamableHttp` / `MCPServerSse` sends the interaction's IDs in each `tools/call` `_meta`, so a server tracked with `wrap_mcp_server` joins its calls to this answer ([MCP servers](mcp.md#setup)).
- **Conversation:** tracking `conversation_id`, then the Runner's `conversation_id`, then the session's ID, then a generated ID.
- **Streaming:** the interaction ends when `stream_events()` finishes or fails, or when you stop consuming it or call `cancel()` (`cancelled`).
- **Classification:** interactions these helpers open are not classified unless you pass `classify=True` in `tracking`.

`tracked_run(agent, input, *, tracking=None, **run_kwargs)` runs `Runner.run` (`tracked_run_sync`: `Runner.run_sync`; `tracked_run_streamed`: `Runner.run_streamed`) and reports the whole run, across handoffs, as one interaction; inside `ai_interaction` (or with `tracking["interaction"]`) it reports into that one instead. `run_kwargs` go to the Runner unchanged and your `hooks` still run. `tracking` takes the interaction fields plus `analytics` and `provider` (label for every call, default `openai`); `prompt_text` defaults to a string `input`, `classify` to `False`. If tracking cannot start, the run goes untracked with a warning. Also exported: `register_openai_agents_tracing()` (idempotent; returns the process-wide `RudderStackAgentsTraceProcessor`), `RudderStackRunHooks`, `rudderstack_mcp_tool_meta`. Extra: `openai-agents>=0.8.4,<0.25`.

- **Per-call content:** with `emit_llm_calls` and `capture_content`, a call's `input_messages` come from the `on_llm_start` hook, so they are also sent with Agents SDK sensitive trace data off.
- **Model calls:** each model response is one call, attributed to the agent that made it, with the agent's configured model name, input, output, reasoning and cached tokens and the response ID; a response `wrap_openai` already recorded is counted once and gains the agent name. `finish_reason` follows the Responses status: `stop` when completed, `length` for an `incomplete` item (unless it names another reason, such as `content_filter`); a `failed` response is a failed call (`api_error`).
- **Token limit:** a Responses run cut off at the output-token limit (the Agents SDK raises `ModelBehaviorError`) is `incomplete` with `error_type: length`, and its last call keeps its usage with `finish_reason: length`. The response is read from the raising frame, best effort, when one model call is in flight.
- **Failed responses before 0.22.0:** in a non-streamed run, openai-agents before 0.22.0 returns a failed or incomplete Responses response without raising and without its status, so the call is reported as a success, unpriced, though it keeps its usage. Streamed runs and later versions raise, and the call fails with its usage.
- **Chat Completions limit:** the Python Agents SDK drops a Chat Completions `finish_reason` (a completion cut off at the token limit is a `success` with `finish_reason: stop`) and reports a missing reasoning count as `0`.
- **Tools:** function tools, hosted tools (`web_search`) and handoffs (`transfer_to_<agent>`) are tool calls. A local function tool also reports its duration and outcome; the default failure output ("An error occurred while running the tool.") counts as a failure. A tool from an agent's `mcp_servers` carries that server's name, as the Agents SDK reports it on the tool's function span (`mcp_data.server`), as `mcp_server` in `tool_breakdown`; with Agents SDK tracing off it has none. Hosted tools billed per call (web search, file search...) are `server_tool_call_count`.
- **Agents used as tools:** the nested run's model calls are recorded from Agents SDK trace spans (on by default; `RunConfig(tracing_disabled=True)` or `OPENAI_AGENTS_DISABLE_TRACING` leave only the top-level calls). The nested run's own tools are not tracked. If you replace processors with `set_trace_processors`, include `register_openai_agents_tracing()`'s.
- **Statuses:** a run that stops for tool approval (`RunResult.interruptions`) ends as `paused` with `pause_reason: approval`; resume it with the same `interaction_id`. `MaxTurnsExceeded` is `incomplete` with `error_type: max_turns`; a guardrail tripwire (input, output or tool) is `error` with `guardrail_trip`. A provider error fails the call in flight and the run; calls before it keep their usage.
- **Conversation:** `tracking["conversation_id"]`, then the Runner's `conversation_id`, then the session's ID, then a generated ID.
- **Streaming:** the interaction ends when `stream_events()` finishes or fails, or when you stop consuming it or call `cancel()` (`cancelled`).
- **MCP `_meta`.** Pass `tool_meta_resolver=rudderstack_mcp_tool_meta()` to an `MCPServerStdio` / `MCPServerStreamableHttp` / `MCPServerSse`: each `tools/call` made inside a tracked run carries `com.rudderstack/interaction_id`, the run's `trace_id` as `com.rudderstack/trace_id` when it has one (set by you or linked from spans), and the active span's W3C `traceparent` only when a `link_trace_id=True` span processor linked that `trace_id` and the span is in that trace (without a `trace_id`, neither is sent; [details](mcp.md#joining-the-calling-agent)), so an MCP server instrumented with the spec joins its `mcp_tool_called` events to this answer. Your own resolver (sync or async) goes in as its argument; its keys win. The server uses the two IDs only when each is a UUID or 32 hex digits: the SDK's own interaction IDs are UUIDs, so an `interaction_id=` or `trace_id=` you set yourself needs one of those shapes to keep the join. Hosted MCP tools get no `_meta`: OpenAI's servers make those calls.

## Outbound MCP calls elsewhere

Only the OpenAI Agents SDK integration adds `_meta`. Elsewhere the MCP call is made by the provider (Anthropic `mcp_servers`, OpenAI Responses `mcp` tools), the Claude CLI or an MCP client the integration cannot see; those calls are still counted, with `mcp_server` in `tool_breakdown`. If your code calls an MCP client directly, add `{"com.rudderstack/interaction_id": current_interaction().id}` to the request's `_meta`.

## Tool output failures

The one vendor output convention the wrappers read is top-level boolean `successful: False`. A function tool returning a dict or mapping such as `{"successful": False, "error": "backend down"}`, or a string containing that JSON object (`{"successful": false, "error": "backend down"}`), counts as a failed call with `error_type: "api_error"` on its declared tool event and in `tool_breakdown`. This applies to OpenAI, Anthropic, Bedrock, Gemini, OpenAI Agents, LiteLLM, LangChain and Claude Agent SDK tool results, including product events from tool spans.

String `"false"`, arrays, missing keys, true, nested `successful: false` and non-JSON strings retain their existing outcomes. Framework failure signals keep their existing categories and a call counts once. Returned content, duration and tool identity are preserved.

## Using Composio

[Composio](https://docs.composio.dev) tools are ordinary framework tools, so the OpenAI Agents SDK and LangChain integrations record them with no extra setup. How they appear in `tool_breakdown` (turn it on with `tool_breakdown=True`) depends on how the agent gets them:

| Composio setup | `tool_breakdown` entries |
| --- | --- |
| Session tools: `composio.create(user_id=...)`, then `session.tools()` | Composio's meta-tools (`COMPOSIO_SEARCH_TOOLS`, `COMPOSIO_MANAGE_CONNECTIONS`, `COMPOSIO_MULTI_EXECUTE_TOOL`). App tools run inside `COMPOSIO_MULTI_EXECUTE_TOOL` |
| Direct tools: `composio.tools.get(user_id, toolkits=[...])` | Each app tool under its own slug (`GITHUB_CREATE_ISSUE`) |
| The session's MCP URL through the OpenAI Agents SDK `MCPServerStreamableHttp` | The meta-tools, with `mcp_server` set to the name you gave the server |

- To see which app tools ran, and which of them failed, give the agent direct tools. Inside `COMPOSIO_MULTI_EXECUTE_TOOL`, each app tool's result, failure included, is part of the meta-tool's output, which `tool_breakdown` does not read.
- A direct tool that fails (no connected account, an API error) counts as a failed call (`api_error`) when the provider throws or returns top-level `successful: false`; see [Tool output failures](#tool-output-failures). Composio's Python OpenAI Agents provider catches tool exceptions and returns that failure object, which now counts as `api_error`.
- Composio's MCP server sends no RudderStack MCP events, so there is nothing to join on the server side.

## Vercel AI SDK

Python applications use the provider integrations above.

## Streaming from a route handler

```python
from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse


@app.post("/chat")
async def chat(body: ChatRequest) -> StreamingResponse:
    with ai_interaction(user_id=body.user_id, conversation_id=body.chat_id) as interaction:

        async def tokens() -> AsyncIterator[str]:
            stream = await client.chat.completions.create(
                model="gpt-4.1-mini", messages=body.messages, stream=True
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        body_stream = interaction.bind(tokens())
    return StreamingResponse(body_stream, headers={"x-interaction-id": interaction.id})
```

`bind()` works with sync and async generators, so Django's `StreamingHttpResponse` and Flask's `Response(stream_with_context(...))` take the bound generator the same way. The interaction ends when the stream ends; a client that disconnects ends it as `cancelled`. A bound stream that is never consumed never sends its answer.


Framework tracing is opt-in with `emit_spans`. LangChain follows `parent_run_id`
(including retrievers), OpenAI Agents follows `parent_id`, and Claude subagents
follow `parent_tool_use_id`, including background Tasks across query turns.
Wrapped model clients join integration model spans instead of emitting duplicates.
Manual spans inherit the active run and its interaction. Inputs, outputs, tool
payloads and documents require `capture_content`. See [tracing](tracing.md) for
parent context, deduplication and observation limits.

Python supports LangChain, OpenAI Agents SDK and Claude Agent SDK.
LangGraph and Deep Agents are covered through LangChain.

## Other frameworks

For a client without an integration, report each call:

```python
from rudderstack.ai import ai_interaction

with ai_interaction(user_id=user_id, conversation_id=chat_id) as interaction:
    result = my_llm.generate(prompt)
    interaction.record_call(
        provider="acme",
        model="acme-large",
        input_tokens=result.input_tokens,  # including cached tokens
        output_tokens=result.output_tokens,
        response_id=result.id,  # de-duplicates a call reported twice
    )
```

For frameworks with their own lifecycle hooks, `start_interaction()` creates an interaction without entering it: run the work in `with interaction.activate():` and call `interaction.end()`.

## Gateways and routers

- **OpenRouter**: `wrap_openai(OpenAI(base_url="https://openrouter.ai/api/v1"), provider="openrouter")`. Its `usage.cost` is the call's cost ([example](../examples/openrouter-quickstart)).
- **LiteLLM proxy**: `wrap_openai(OpenAI(base_url="http://localhost:4000/v1"), provider="litellm")`. The served deployment comes from the `x-litellm-model-name` header (the body's `model` is the alias you asked for), the cost from `usage.cost` or `x-litellm-response-cost` ([example](../examples/litellm-proxy)).

A gateway's call is reported under the served model's vendor (`openai/gpt-4o` → `openai`, full name in `model`). When a router or fallback served another model than the one asked for, `requested_model` (on `usage_breakdown` entries and `ai_llm_response_received`) holds the requested one; a dated version of the same model is not another model. Cost: the gateway's reported cost, then your registered price ([Cloud model IDs and pricing](events.md#cloud-model-ids-and-pricing)), otherwise none. Details: [docs/integrations.md](integrations.md#openai).

## Compatibility

| | Supported | Tested in CI |
| --- | --- | --- |
| Python | 3.12+ | 3.12, 3.13, 3.14 |
| `openai` | `>=2.0.0,<4` | 2.0.0 and latest |
| `anthropic` | `>=1.0.0,<2` | 1.0.0 and latest |
| `google-genai` | `>=2.0.0,<3` | 2.0.0 and latest |
| `langchain-core` | `>=1.2.0,<2` | 1.2.0 and latest, with LangGraph 1.x and Deep Agents 0.7 |
| `claude-agent-sdk` | `>=0.2.82,<0.3` | 0.2.82 and latest |
| `openai-agents` | `>=0.8.4,<0.25` | 0.8.4 and latest |
| `boto3` / `botocore` (Bedrock) | `>=1.37.24,<2` | 1.37.24 and latest |
| `crewai` | `>=1.15.39,<2` | 1.15.39, native Anthropic and the real event bus |
| `litellm` | `>=1.88.6,<2` | 1.88.6 and latest |
| `mcp` (MCP servers) | `>=1.30.0,<3` | 1.30.0 and latest |
| `opentelemetry-api` / `-sdk` / `-exporter-otlp-proto-common` (tracing) | `>=1.30.0,<2` | 1.30.0 and latest |
| `rudder-sdk-python` | 2.x, or any object with its `track()` signature | 2.1.9 |
| Web frameworks (middleware) | Starlette/FastAPI, Django, Flask | Starlette 1.7, Django 6.1, Flask 3.1 |

## Known limitations

- OpenAI and Anthropic `with_streaming_response` and streamed `with_raw_response` emit spans with `emit_spans=True`, with HTTP status and without consuming the body or recording product usage. Non-streamed raw responses also finish only the span, without parsed usage or content. A non-streamed `responses.create(background=True)` is only queued; polling is not intercepted. Use `record_call` for its eventual usage.
- A structured `responses.parse()` call cut off at the token limit raises while parsing, before the SDK returns the response: it is recorded as a failed call without its tokens.
- A streamed LangChain `ChatOpenAI` call has no `response_id` (langchain-openai replaces it with a run ID).
- openai-agents before 0.22.0 returns a failed or incomplete Responses response in a non-streamed run without raising and without its status: the call is reported as a success, unpriced, though it keeps its usage.
- claude-agent-sdk before 0.2.126 drops `ResultMessage.terminal_reason`: an aborted run is reported as a success, and a deferred tool is detected from `deferred_tool_use` only.
- The `.stream()` helpers are observed through a private attribute of the SDK; if a future SDK renames it, calls still work but go untracked (CI's latest-versions job catches it).
- MCP: only servers are tracked (not MCP clients), on `mcp` 2.x and 1.x (2026-07-28 on 2.x only); windows and counters are in memory per server name, per process ([details](mcp.md#limits)).
- Python's own SDKs: the Claude Agent SDK's Python parser drops `mcp_tool_use` blocks before the SDK sees them; the OpenAI Agents SDK for Python drops a Chat Completions `finish_reason` (a completion cut off at the token limit is a `success` with `finish_reason: stop`) and reports a missing reasoning count as `0`.
- Python supports the LiteLLM SDK integration, Django and Flask middleware, and `aflush()` next to synchronous `flush()`.

## Installation extras

Python 3.12 or later. Install the extra for each library you use: `openai`, `anthropic`, `google-genai` (Gemini API or Vertex AI), `bedrock` (boto3 Bedrock Runtime), `langchain` (LangChain, LangGraph, Deep Agents), `openai-agents` (OpenAI Agents SDK), `claude-agent-sdk`, `litellm` (LiteLLM SDK), `crewai` (CrewAI native providers and tools), `dspy` (DSPy tool callbacks), `mcp` (MCP servers built on the official `mcp` package), and `tracing` for OpenTelemetry spans (`rudderstack.ai.tracing`); `check` is only for the [migration check](migration.md#checking-a-migration). `all` installs every integration extra except `crewai`, `tracing` and `check`. CrewAI needs its own compatible OpenAI/MCP/Pydantic versions.
