# Changelog

## Unreleased

- SDK-7218: MCP events send `mcp_session_id` as is only when the transport issued it (stateful Streamable HTTP); a client-supplied `Mcp-Session-Id` header (stateless HTTP, legacy SSE, stdio) is sent only when it is a UUID or 32 hex digits, so names or emails never reach MCP request events (the app-supplied `mcp_session_id` of `track_mcp_event_subscription` is sent as given). The header still groups calls in the process (`call_index`, `ms_since_previous_call`, `retry_count`). `mcp_session_id` on the 2026-07-28 protocol is absent unless the client sends such a header.

- SDK-6943: MCP events drop a client-supplied `_meta` `interaction_id` or `trace_id` that is not a UUID or 32 hex digits (the server mints its own `interaction_id`; send a UUID or 32-hex ID to join a client's interaction to the server's events), mask `client_name` and `client_title` with the built-in rules, send `caller_model` as `unknown` when the built-in rules would change it, withhold `client_name`, `client_title`, `error_message`, `call_reason`, `capability_detail` and `feedback_text` when their cut leaves a pattern, withhold `call_reason`, `capability_detail` and `feedback_text` that still match a built-in rule even with redaction off, and omit a `client_version` that does not match the version pattern or that the built-in masking would change (an IP, SSN, card number or phone). A declared-event rule can no longer set `client_name` or `client_version` in any spelling; only the request's own are sent.

- MCP events now replace unregistered tool, prompt, argument and capability names and non-date protocol versions with `unknown`, sort argument names, send `request_id` as a decimal string, a `sha256:` hash of any non-empty string or `unknown`, clean declared-event callback properties, keep title-only client labels, and key all per-caller state (counters, client-seen windows, remembered and session clients, pending continuations, subscription timers) by server, raw account, raw user and raw session or interaction ID.

- Release AI events spec v0.4.0 with the v0.4 server schema and conformance fixture; the migration checker accepts 0.3.0 and 0.4.0 captures. The client schema remains v0.2.
- SDK-5989: explicit one-shot interactions and web/mobile client events for prompts, suggestions, feedback, exports, conversation/agent controls, limits and declared tools.
- SDK-5990: server fields for blocked answers, denied tools, confidence, credits, per-call timing and purpose, versions, MCP results, compaction and context-limit errors.
- SDK-5992: per-event sampling with stable interaction draws and `sample_rate` on kept events; answers remain unsampled by default.
- SDK-5991: repeated pause/resume segments, JSON snapshot restoration and optional `ai_task_started` for new background runs.

## [0.24.1](https://github.com/rudderlabs/ai-sdk-python/compare/v0.24.0...v0.24.1) (2026-12-28)


### Miscellaneous

* **deps:** bump sqlparse from 0.6.0 to 0.6.1 ([#223](https://github.com/rudderlabs/ai-sdk-python/issues/223)) ([6aa8f46](https://github.com/rudderlabs/ai-sdk-python/commit/6aa8f46c02e32900d29faf7ab9ff3385c44ec158))

## [0.24.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.23.0...v0.24.0) (2026-12-28)


### Features

* **openai-agents:** support 0.29, drop run-span token totals [SDK-7875] ([#227](https://github.com/rudderlabs/ai-sdk-python/issues/227)) ([3307e94](https://github.com/rudderlabs/ai-sdk-python/commit/3307e94bc55bfc880e36c816767ba8af049fc44e))
* **openai-agents:** support 0.30 and its live input [SDK-7876] ([#228](https://github.com/rudderlabs/ai-sdk-python/issues/228)) ([5c78e9c](https://github.com/rudderlabs/ai-sdk-python/commit/5c78e9cf8d5c3b51fd8930359fc32471c8024122))

## [0.23.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.22.0...v0.23.0) (2026-12-24)


### Features

* **core:** read an open interaction's usage and cost [SDK-7854] ([#226](https://github.com/rudderlabs/ai-sdk-python/issues/226)) ([ae90113](https://github.com/rudderlabs/ai-sdk-python/commit/ae90113e2ee9d3dff05abf0825ff2d116e70acf8))


### Miscellaneous

* **deps:** bump docutils and match orjson audit skips to new IDs ([#224](https://github.com/rudderlabs/ai-sdk-python/issues/224)) ([5fb16eb](https://github.com/rudderlabs/ai-sdk-python/commit/5fb16eb91cacca38a6947a5ddc162b970c2d48ce))

## [0.22.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.21.1...v0.22.0) (2026-12-21)


### Features

* **mcp:** send the tool a run tool dispatched to [SDK-7787] ([#219](https://github.com/rudderlabs/ai-sdk-python/issues/219)) ([2d20224](https://github.com/rudderlabs/ai-sdk-python/commit/2d20224c08dcfbeb66fd9d62ab18d66cb968fd90))

## [0.21.1](https://github.com/rudderlabs/ai-sdk-python/compare/v0.21.0...v0.21.1) (2026-12-17)


### Documentation

* add private vulnerability reporting to SECURITY.md [SDK-7643] ([#216](https://github.com/rudderlabs/ai-sdk-python/issues/216)) ([0b4305f](https://github.com/rudderlabs/ai-sdk-python/commit/0b4305fbbb67ffd4ecfd9bff9d6c1b97bafa1bfe))

## [0.21.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.20.0...v0.21.0) (2026-12-15)


### Features

* **pricing:** let registered prices win over a reported cost [SDK-7695] ([#215](https://github.com/rudderlabs/ai-sdk-python/issues/215)) ([a2294b9](https://github.com/rudderlabs/ai-sdk-python/commit/a2294b9d64342cdb0069e24fd4244c333801766a))


### Miscellaneous

* align publish jobs and verify each release [SDK-7637, SDK-7638] ([#204](https://github.com/rudderlabs/ai-sdk-python/issues/204)) ([b9e738b](https://github.com/rudderlabs/ai-sdk-python/commit/b9e738bd57a766a5ad7ddbc36e5d77d2ce832edc))


### Documentation

* note that tool-rule properties send the report-time copy ([#214](https://github.com/rudderlabs/ai-sdk-python/issues/214)) ([e24410c](https://github.com/rudderlabs/ai-sdk-python/commit/e24410c74c1faffcaeac3f88c7daf77304e61e8d))

## [0.20.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.19.4...v0.20.0) (2026-12-15)


### Features

* **mcp:** derive mcp_session_id for requests with no session [SDK-7667] ([#201](https://github.com/rudderlabs/ai-sdk-python/issues/201)) ([943dce5](https://github.com/rudderlabs/ai-sdk-python/commit/943dce5162956c19df0bf92bba9c9d4271ff4da1))
* **mcp:** send requested field names on mcp_elicitation_completed [SDK-7662] ([#199](https://github.com/rudderlabs/ai-sdk-python/issues/199)) ([f9cd32c](https://github.com/rudderlabs/ai-sdk-python/commit/f9cd32cd7dc26270d59eacdd01fbd40726cf41cd))
* **pricing:** ship a default model price table [SDK-7666] ([#209](https://github.com/rudderlabs/ai-sdk-python/issues/209)) ([6c9b376](https://github.com/rudderlabs/ai-sdk-python/commit/6c9b376102f529e1b93f6b4cc5d2b0abd83c4316))
* **spec:** check mcp_session_id against its source [SDK-7668] ([#210](https://github.com/rudderlabs/ai-sdk-python/issues/210)) ([5e7e58b](https://github.com/rudderlabs/ai-sdk-python/commit/5e7e58bcc35f65de1ca03dbaabb7cd6e48dd1b1d))


### Bug Fixes

* **langchain:** don't deadlock on re-entry from a finalizer [SDK-7552] ([#205](https://github.com/rudderlabs/ai-sdk-python/issues/205)) ([937d68d](https://github.com/rudderlabs/ai-sdk-python/commit/937d68d5b41facc181c04157aafaf0d51f21d883))
* **mcp:** time inactivity sessions from request arrival [SDK-7669] ([#207](https://github.com/rudderlabs/ai-sdk-python/issues/207)) ([636610f](https://github.com/rudderlabs/ai-sdk-python/commit/636610fd9b7da9b67b875713466cf3e9fbeed8de))
* **tracing:** finish and gate anthropic 2.x spans [SDK-7558] ([#206](https://github.com/rudderlabs/ai-sdk-python/issues/206)) ([96c1a72](https://github.com/rudderlabs/ai-sdk-python/commit/96c1a721b172a7e260ee91040b6a4e5efd7cfcbd))


### Miscellaneous

* align security scans and repo docs [SDK-7635, SDK-7636, SDK-7642] ([#203](https://github.com/rudderlabs/ai-sdk-python/issues/203)) ([c189fe3](https://github.com/rudderlabs/ai-sdk-python/commit/c189fe39cff8b67ce168e513ef2076c833b472d8))
* **deps-dev:** bump django from 6.1.1 to 6.1.4 ([#196](https://github.com/rudderlabs/ai-sdk-python/issues/196)) ([3863a1e](https://github.com/rudderlabs/ai-sdk-python/commit/3863a1e003eb9e83b7b43ad650e4c5d66de6536f))
* **mcp:** pin a blank OAuth client ID as absent [SDK-7671] ([#208](https://github.com/rudderlabs/ai-sdk-python/issues/208)) ([4fa9f6c](https://github.com/rudderlabs/ai-sdk-python/commit/4fa9f6ce42f47e807957f9e4dd8d71d392e0c85c))
* **mcp:** pin the agent-text trim for separators and Unicode spaces [SDK-6936] ([#202](https://github.com/rudderlabs/ai-sdk-python/issues/202)) ([e524cf1](https://github.com/rudderlabs/ai-sdk-python/commit/e524cf1c1d107dc1e91fd726c681fa398cb2d04a))

## [0.19.4](https://github.com/rudderlabs/ai-sdk-python/compare/v0.19.3...v0.19.4) (2026-12-14)


### Bug Fixes

* **core:** mask bare Groq, xAI and Hugging Face API keys [SDK-7658] ([#197](https://github.com/rudderlabs/ai-sdk-python/issues/197)) ([d9f8575](https://github.com/rudderlabs/ai-sdk-python/commit/d9f8575dda740a08c38689e75b228a34d2dfb47c))

## [0.19.3](https://github.com/rudderlabs/ai-sdk-python/compare/v0.19.2...v0.19.3) (2026-12-11)


### Miscellaneous

* add a CI passed summary job [SDK-7587] ([#191](https://github.com/rudderlabs/ai-sdk-python/issues/191)) ([4bddd29](https://github.com/rudderlabs/ai-sdk-python/commit/4bddd29eb96a80875e247883bf97851a9b199d51))
* build the Slack payload with jq so the tag stays literal [SDK-7644] ([#193](https://github.com/rudderlabs/ai-sdk-python/issues/193)) ([861162a](https://github.com/rudderlabs/ai-sdk-python/commit/861162a6f2777170a5275e8a02989e3af08d9c87))
* scope CODEOWNERS to .github [SDK-7587] ([#190](https://github.com/rudderlabs/ai-sdk-python/issues/190)) ([20bceb6](https://github.com/rudderlabs/ai-sdk-python/commit/20bceb6471e2462e3a10b848e75e0c06b7a18451))

## [0.19.2](https://github.com/rudderlabs/ai-sdk-python/compare/v0.19.1...v0.19.2) (2026-12-11)


### Bug Fixes

* **mcp:** match resource templates in linear time [SDK-7587] ([#188](https://github.com/rudderlabs/ai-sdk-python/issues/188)) ([9429cdf](https://github.com/rudderlabs/ai-sdk-python/commit/9429cdfd85a058735a6bd9398a1adea00a89e0cc))

## [0.19.1](https://github.com/rudderlabs/ai-sdk-python/compare/v0.19.0...v0.19.1) (2026-12-10)


### Miscellaneous

* allowlist the synthetic masking fixture for gitleaks [SDK-7587] ([#186](https://github.com/rudderlabs/ai-sdk-python/issues/186)) ([1a789f2](https://github.com/rudderlabs/ai-sdk-python/commit/1a789f20ab0d081e101c4ea6f6482aec62f6484c))

## [0.19.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.18.0...v0.19.0) (2026-12-10)


### Features

* support anthropic 2 and google-genai 3, lower floors [SDK-7548] ([#177](https://github.com/rudderlabs/ai-sdk-python/issues/177)) ([5f22b92](https://github.com/rudderlabs/ai-sdk-python/commit/5f22b92d20611725f52e3adc502f5bce7ea4058d))


### Bug Fixes

* **capture:** trim input messages to the event size in linear time [SDK-7300] ([#175](https://github.com/rudderlabs/ai-sdk-python/issues/175)) ([b5c6425](https://github.com/rudderlabs/ai-sdk-python/commit/b5c6425aa56737661e5f00188fb74b807654d6d4))
* **core:** bound and speed up the app-map walk [SDK-7326, SDK-7314] ([#176](https://github.com/rudderlabs/ai-sdk-python/issues/176)) ([3e5a62a](https://github.com/rudderlabs/ai-sdk-python/commit/3e5a62a4cd8759bfc51b8caad33dc48c37b6879a))
* **core:** cut query strings from captured media URIs [SDK-7591] ([#183](https://github.com/rudderlabs/ai-sdk-python/issues/183)) ([117e96b](https://github.com/rudderlabs/ai-sdk-python/commit/117e96b543a2bbac1e1c36004d11961f15c55cc4))
* **core:** record a cancelled call with only its own details [SDK-7551] ([#182](https://github.com/rudderlabs/ai-sdk-python/issues/182)) ([544c4a9](https://github.com/rudderlabs/ai-sdk-python/commit/544c4a92d5d9cdcff5586f7ede81421bcda357fe))
* **deps:** drop chromadb and lift filelock and opentelemetry-api [SDK-7587] ([#179](https://github.com/rudderlabs/ai-sdk-python/issues/179)) ([9642a53](https://github.com/rudderlabs/ai-sdk-python/commit/9642a53f50fb7429e304dff962fb55c4ad4b0d74))
* **examples:** require the JS key and allowlist baggage [SDK-7587] ([#181](https://github.com/rudderlabs/ai-sdk-python/issues/181)) ([7c047c6](https://github.com/rudderlabs/ai-sdk-python/commit/7c047c61077640e3398272008428b719425e2158))
* keep reasoning tokens when the output total is unknown [SDK-7572] ([#184](https://github.com/rudderlabs/ai-sdk-python/issues/184)) ([211cd50](https://github.com/rudderlabs/ai-sdk-python/commit/211cd50dd07cfb44b7893f8e23079395ca4ba5c4))
* keep tool-call IDs and set answer TTFT from record_call [SDK-7547] ([#173](https://github.com/rudderlabs/ai-sdk-python/issues/173)) ([3897554](https://github.com/rudderlabs/ai-sdk-python/commit/3897554ab1ce7fde5521035690e0fe4ddd398a91))
* **langchain:** start interactions outside the handler lock [SDK-7297] ([#174](https://github.com/rudderlabs/ai-sdk-python/issues/174)) ([31ce02e](https://github.com/rudderlabs/ai-sdk-python/commit/31ce02e5ef2f50c854bfdcdaa783f46437def571))


### Miscellaneous

* **deps:** bump filelock to 4.3.3 in uv.lock ([#169](https://github.com/rudderlabs/ai-sdk-python/issues/169)) ([73f7788](https://github.com/rudderlabs/ai-sdk-python/commit/73f7788dcd998c6f7de241cea539933cf049d10d))
* **deps:** bump wcmatch to 11.2 in uv.lock ([#170](https://github.com/rudderlabs/ai-sdk-python/issues/170)) ([d3b2901](https://github.com/rudderlabs/ai-sdk-python/commit/d3b290167456edda84d104f26a711db35b38d2ba))
* **flush:** make the exit-flush test independent of upload speed [SDK-7587] ([#185](https://github.com/rudderlabs/ai-sdk-python/issues/185)) ([c2b4c51](https://github.com/rudderlabs/ai-sdk-python/commit/c2b4c51d787c722707fea7b0d0b97b10b48d962a))
* run every job on GitHub-hosted runners [SDK-7587] ([#178](https://github.com/rudderlabs/ai-sdk-python/issues/178)) ([c182f8d](https://github.com/rudderlabs/ai-sdk-python/commit/c182f8de50515aa7d127401e3ab75bfddd1a0599))
* stop persisting checkout credentials in branch cleanup [SDK-7587] ([#180](https://github.com/rudderlabs/ai-sdk-python/issues/180)) ([630df59](https://github.com/rudderlabs/ai-sdk-python/commit/630df5929e96c425acd482e9dcd1bc7569bd6199))


### Documentation

* unpin install commands and install rudder-sdk-python [SDK-7546] ([#172](https://github.com/rudderlabs/ai-sdk-python/issues/172)) ([0df700c](https://github.com/rudderlabs/ai-sdk-python/commit/0df700c22a88aeb86b56b24a577388b84331b985))

## [0.18.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.17.0...v0.18.0) (2026-12-07)


### Features

* **check:** accept the .NET SDK's events [SDK-7490] ([#167](https://github.com/rudderlabs/ai-sdk-python/issues/167)) ([7950f9e](https://github.com/rudderlabs/ai-sdk-python/commit/7950f9ed194a8b89e3176e5d52902b93fcae1f27))


### Miscellaneous

* allow newer uv versions for dependabot ([#165](https://github.com/rudderlabs/ai-sdk-python/issues/165)) ([4f54b2f](https://github.com/rudderlabs/ai-sdk-python/commit/4f54b2fccc4fb3d4bd1a6219de9636f0381c894d))


### Documentation

* **spec:** correct the .NET checker invocation and changelog wording [SDK-7490] ([#168](https://github.com/rudderlabs/ai-sdk-python/issues/168)) ([c116de2](https://github.com/rudderlabs/ai-sdk-python/commit/c116de25a6088224019f71672e2c73dd7d360e53))

## [0.17.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.16.0...v0.17.0) (2026-11-30)


### Features

* **openai-agents:** support openai-agents 0.26 [SDK-7264] ([#160](https://github.com/rudderlabs/ai-sdk-python/issues/160)) ([0002489](https://github.com/rudderlabs/ai-sdk-python/commit/0002489eb34afab1ead9d85aed8f1016e70c6f87))


### Bug Fixes

* **core:** handle cyclic and deep app context and properties [SDK-7299] ([#162](https://github.com/rudderlabs/ai-sdk-python/issues/162)) ([088287a](https://github.com/rudderlabs/ai-sdk-python/commit/088287ae7784fbcd3b3b5bf9a86c238d8d33f09e))
* **core:** keep tool outcomes and durations past the call cap [SDK-6951] ([#158](https://github.com/rudderlabs/ai-sdk-python/issues/158)) ([692e700](https://github.com/rudderlabs/ai-sdk-python/commit/692e700bbf5a046ce73092f39dc58f94799171d1))
* **langchain:** wait for a model call another thread is still reporting [SDK-7255] ([#157](https://github.com/rudderlabs/ai-sdk-python/issues/157)) ([a24f701](https://github.com/rudderlabs/ai-sdk-python/commit/a24f7015540d11c07057123fa162ed8ed5118194))


### Performance Improvements

* **masking:** run each rule only where a match can begin [SDK-6931] ([#164](https://github.com/rudderlabs/ai-sdk-python/issues/164)) ([c7ebe34](https://github.com/rudderlabs/ai-sdk-python/commit/c7ebe34290fb1f113a8a2287ba5453ac786c89aa))


### Miscellaneous

* open only security updates from dependabot [SDK-7307] ([#163](https://github.com/rudderlabs/ai-sdk-python/issues/163)) ([947e31f](https://github.com/rudderlabs/ai-sdk-python/commit/947e31f57949d853ff60c425262ae1a953db93b4))


### Documentation

* **spec:** note that Go passes the capture-budget fixture [SDK-7248] ([#159](https://github.com/rudderlabs/ai-sdk-python/issues/159)) ([0e6294b](https://github.com/rudderlabs/ai-sdk-python/commit/0e6294b4b5c8030657a2e0c19972203e106e8d98))

## [0.16.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.15.0...v0.16.0) (2026-11-27)


### Features

* add join_interaction for work that loses the SDK's context ([#123](https://github.com/rudderlabs/ai-sdk-python/issues/123)) ([9b984a9](https://github.com/rudderlabs/ai-sdk-python/commit/9b984a9cfd904f86c0e94f07902a1aa4d2774cae))


### Bug Fixes

* **capture:** bound the content walker's total work [SDK-7232] ([#142](https://github.com/rudderlabs/ai-sdk-python/issues/142)) ([664856a](https://github.com/rudderlabs/ai-sdk-python/commit/664856af37f6cfc1625cce8b7c73d87a2a49cc15))
* **core:** keep each AI event within 32 KiB as Node does [SDK-7229] ([#145](https://github.com/rudderlabs/ai-sdk-python/issues/145)) ([aeffbc0](https://github.com/rudderlabs/ai-sdk-python/commit/aeffbc05b4f88728232f4ae0d3c35bec3ca4b561))
* **core:** keep unencodable values out of the client's log [SDK-7221] ([#139](https://github.com/rudderlabs/ai-sdk-python/issues/139)) ([d863571](https://github.com/rudderlabs/ai-sdk-python/commit/d863571128700b839717d6e34da337ab7590f937))
* **core:** log invalid option values by type only [SDK-7015] ([#138](https://github.com/rudderlabs/ai-sdk-python/issues/138)) ([ce8305b](https://github.com/rudderlabs/ai-sdk-python/commit/ce8305bd4baed4ad3d5dbba14a44667ba470054d))
* **emit:** report events dropped by a full delivery queue as limit_reached [SDK-7215] ([#147](https://github.com/rudderlabs/ai-sdk-python/issues/147)) ([c3dea5f](https://github.com/rudderlabs/ai-sdk-python/commit/c3dea5f579d72405f573879d30abece2408cfd31))
* **masking:** match values split by format characters or written in fullwidth forms [SDK-7219] ([#144](https://github.com/rudderlabs/ai-sdk-python/issues/144)) ([97fb76f](https://github.com/rudderlabs/ai-sdk-python/commit/97fb76f713e461efb4af869bbb1267c8161fbb18))
* **mcp:** drop non-UUID IDs, mask client info, check versions [SDK-6943] ([#137](https://github.com/rudderlabs/ai-sdk-python/issues/137)) ([8f39f2b](https://github.com/rudderlabs/ai-sdk-python/commit/8f39f2b189feb674a531c8bdff8d06ba86eebf7c))
* **mcp:** send client session IDs only when ID-shaped [SDK-7218] ([#148](https://github.com/rudderlabs/ai-sdk-python/issues/148)) ([f78b437](https://github.com/rudderlabs/ai-sdk-python/commit/f78b43770fb4ad02c1dbe4b9fb72631f2c05a56b))
* **mcp:** send HTTP response properties on Python &lt;3.12.4 [SDK-7209] ([#135](https://github.com/rudderlabs/ai-sdk-python/issues/135)) ([6cd546d](https://github.com/rudderlabs/ai-sdk-python/commit/6cd546defd6c3eca154a11f637bb0dcffa51deed))
* **pause:** count a tool call re-reported after a resume once [SDK-7226] ([#149](https://github.com/rudderlabs/ai-sdk-python/issues/149)) ([b4cf367](https://github.com/rudderlabs/ai-sdk-python/commit/b4cf3676240b0e385589a424efd7f4e3e1b193e6))
* **pause:** keep context and pending call content across a JSON restore [SDK-6945, SDK-7019] ([#153](https://github.com/rudderlabs/ai-sdk-python/issues/153)) ([e8e2e74](https://github.com/rudderlabs/ai-sdk-python/commit/e8e2e7495bf2839f1e200669faa480b6602f43f9))
* report late vendor failures on paused tool events [SDK-6934] ([#140](https://github.com/rudderlabs/ai-sdk-python/issues/140)) ([3ebad3e](https://github.com/rudderlabs/ai-sdk-python/commit/3ebad3e0464794063f894a7d076a84f966a12a49))
* **streams:** wait for a cancelled finish on another thread [SDK-7244] ([#151](https://github.com/rudderlabs/ai-sdk-python/issues/151)) ([6899db4](https://github.com/rudderlabs/ai-sdk-python/commit/6899db470b7e33747f5f02fae1b86bd9fb923d27))
* **tools:** keep the is_error type when a failed tool result also says successful: false [SDK-7225] ([#150](https://github.com/rudderlabs/ai-sdk-python/issues/150)) ([4162229](https://github.com/rudderlabs/ai-sdk-python/commit/41622298b5ec0583015b4ced8a6a6897f27091de))
* **tracing:** drop a detached span whose owner is ambiguous [SDK-7017] ([#152](https://github.com/rudderlabs/ai-sdk-python/issues/152)) ([7c7f84f](https://github.com/rudderlabs/ai-sdk-python/commit/7c7f84f8d964f6aa7688579c74f9bfa8c154b34a))


### Miscellaneous

* audit each extra's locked dependencies for vulnerabilities [SDK-7016] ([#136](https://github.com/rudderlabs/ai-sdk-python/issues/136)) ([a956948](https://github.com/rudderlabs/ai-sdk-python/commit/a95694806c579464c286f6e7fdd38f430ececf9a))
* **capture:** make the budget timing checks hold on slower runtimes [SDK-7258] ([#154](https://github.com/rudderlabs/ai-sdk-python/issues/154)) ([bff4a6d](https://github.com/rudderlabs/ai-sdk-python/commit/bff4a6dbdb5776035044c049169eb0401169a6e0))
* cover bytes in declared tool events [SDK-6942] ([#131](https://github.com/rudderlabs/ai-sdk-python/issues/131)) ([e123ac7](https://github.com/rudderlabs/ai-sdk-python/commit/e123ac7e9c906543b02aa52ef2de8a5d26727ddd))
* drop parametrized cells that rerun identical input [SDK-7032] ([#133](https://github.com/rudderlabs/ai-sdk-python/issues/133)) ([e05558e](https://github.com/rudderlabs/ai-sdk-python/commit/e05558e7106e7d5e1538ffc5231b2b0aed6dd1d4))
* **load:** make the 5-minute soak pass on any runner [SDK-7210] ([#134](https://github.com/rudderlabs/ai-sdk-python/issues/134)) ([2063652](https://github.com/rudderlabs/ai-sdk-python/commit/20636522062cf63b6c82b2824a2dbb47e1540a89))
* remove unused code and simplify docs [SDK-7231] ([#141](https://github.com/rudderlabs/ai-sdk-python/issues/141)) ([19680fb](https://github.com/rudderlabs/ai-sdk-python/commit/19680fbdcfde7afe4cd8f4612adb7bb31c96a5d8))
* run tests in parallel on ARC, latest Python only on PRs [SDK-7032] ([#130](https://github.com/rudderlabs/ai-sdk-python/issues/130)) ([ed813a8](https://github.com/rudderlabs/ai-sdk-python/commit/ed813a88228473c1df8bd9c2feab148a5c58c7fb))


### Documentation

* restore qualifiers dropped by the docs cleanup [SDK-7231] ([#146](https://github.com/rudderlabs/ai-sdk-python/issues/146)) ([ecc1458](https://github.com/rudderlabs/ai-sdk-python/commit/ecc1458ae76d36d0a75f025e552998773086fb9c))

## [0.15.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.14.0...v0.15.0) (2026-11-18)


### Features

* **mcp:** name Claude-User, Codex, Copilot CLI and Devin from the User-Agent ([#114](https://github.com/rudderlabs/ai-sdk-python/issues/114)) ([61f20e1](https://github.com/rudderlabs/ai-sdk-python/commit/61f20e1e16fc08692f542f633e9fd001a00dae7b))
* **mcp:** record the calling model on mcp_tool_called ([#113](https://github.com/rudderlabs/ai-sdk-python/issues/113)) ([86d8365](https://github.com/rudderlabs/ai-sdk-python/commit/86d836556c2efb58d43cd153241cec8159b7978a))
* send one span per call with emit_spans and the span processor ([#115](https://github.com/rudderlabs/ai-sdk-python/issues/115)) ([d4d7412](https://github.com/rudderlabs/ai-sdk-python/commit/d4d7412a5146e743a7a93434443b1bad3f464838))


### Bug Fixes

* **core:** capture content through model_dump once per report ([#129](https://github.com/rudderlabs/ai-sdk-python/issues/129)) ([985ea23](https://github.com/rudderlabs/ai-sdk-python/commit/985ea239ed5d3660596a0ff5799cde60ed4689b9))
* **core:** log only the exception type for classifier config errors ([#127](https://github.com/rudderlabs/ai-sdk-python/issues/127)) ([37605aa](https://github.com/rudderlabs/ai-sdk-python/commit/37605aa801c54afd4c8118fe0366b76dbb9228ed))
* correct pause, overflow, twin and snapshot call accounting ([#117](https://github.com/rudderlabs/ai-sdk-python/issues/117)) ([1a2fde4](https://github.com/rudderlabs/ai-sdk-python/commit/1a2fde40b8b34dff52f500e8732feb1087a031f4))
* count a tool a pause waits on once, in the resumed segment ([#121](https://github.com/rudderlabs/ai-sdk-python/issues/121)) ([04f2e47](https://github.com/rudderlabs/ai-sdk-python/commit/04f2e471fb23d0ae1a38bd775a8e9a2d84ec480d))
* **deps-dev:** bump uv-build from 0.13.1 to 0.13.7 in the uv-version-non-major group ([#92](https://github.com/rudderlabs/ai-sdk-python/issues/92)) ([e7d721f](https://github.com/rudderlabs/ai-sdk-python/commit/e7d721f1b85924bedcd593d7e8b35bb85e2caae6))
* **deps:** bump step-security/harden-runner from 2.22.3 to 2.22.4 in the github-actions-version group across 1 directory ([#91](https://github.com/rudderlabs/ai-sdk-python/issues/91)) ([a7b1838](https://github.com/rudderlabs/ai-sdk-python/commit/a7b183874315b4ecd8f9ae063d14979db6e78fbd))
* **mcp:** read _meta.traceparent by the W3C rule ([#120](https://github.com/rudderlabs/ai-sdk-python/issues/120)) ([c2cb108](https://github.com/rudderlabs/ai-sdk-python/commit/c2cb108bdfbada10b0a6d566de37b1df719a6545))
* **mcp:** send error_message only after the response is written ([#125](https://github.com/rudderlabs/ai-sdk-python/issues/125)) ([7695479](https://github.com/rudderlabs/ai-sdk-python/commit/769547964c4d3c2d5a6811c4b3aad057b4a3fa08))
* **otel:** keep a product span's owner from span start ([#128](https://github.com/rudderlabs/ai-sdk-python/issues/128)) ([ae5812f](https://github.com/rudderlabs/ai-sdk-python/commit/ae5812fba1f6e31ec7be9831e7466ac6cab2020a))


### Miscellaneous

* add overhead benchmarks, a load test and property tests ([#118](https://github.com/rudderlabs/ai-sdk-python/issues/118)) ([76c6923](https://github.com/rudderlabs/ai-sdk-python/commit/76c692386191af5a53075e30525aa1bf22bfe577))
* **spec:** copy the Google ADK AgentTool cassette and changelog entry ([#119](https://github.com/rudderlabs/ai-sdk-python/issues/119)) ([06be116](https://github.com/rudderlabs/ai-sdk-python/commit/06be116e2b54d2201dc41e7ac811757c71c67aed))

## [0.14.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.13.0...v0.14.0) (2026-11-16)


### Features

* accept a per-feature capture_content policy ([#107](https://github.com/rudderlabs/ai-sdk-python/issues/107)) ([d994e48](https://github.com/rudderlabs/ai-sdk-python/commit/d994e48fef5bdcde647a15542f5d759cd5c21b31))
* **crewai:** track CrewAI native model calls and tools ([#106](https://github.com/rudderlabs/ai-sdk-python/issues/106)) ([42d090b](https://github.com/rudderlabs/ai-sdk-python/commit/42d090bcfbae800ac7c8bcaf79ea47efafc2f630))
* **dspy:** record DSPy tool runs, including ReAct ([#109](https://github.com/rudderlabs/ai-sdk-python/issues/109)) ([12e2c5e](https://github.com/rudderlabs/ai-sdk-python/commit/12e2c5ebb297eb43dcc6a134b397be8b37fbd9f1))
* **mcp:** name HTTP clients from the User-Agent when no clientInfo is found ([#94](https://github.com/rudderlabs/ai-sdk-python/issues/94)) ([628f3e8](https://github.com/rudderlabs/ai-sdk-python/commit/628f3e8587aa3363001b40077ed9c6af807b05c0))
* **mcp:** send an opt-in redacted error_message on failed requests ([#95](https://github.com/rudderlabs/ai-sdk-python/issues/95)) ([d797e50](https://github.com/rudderlabs/ai-sdk-python/commit/d797e50aea478f34e3a2720a29e38750960a0692))
* **mcp:** send error_message from the final response on mcp 2.x ([#103](https://github.com/rudderlabs/ai-sdk-python/issues/103)) ([5ff3941](https://github.com/rudderlabs/ai-sdk-python/commit/5ff39415eaeac9827d5c82722dd89a21548ebea9))
* record framework integration spans under emit_spans ([#96](https://github.com/rudderlabs/ai-sdk-python/issues/96)) ([6260462](https://github.com/rudderlabs/ai-sdk-python/commit/626046260c01e8d983bfd7edfe919c3eedd869dd))


### Bug Fixes

* count a forced schema tool with no result as structured output ([#111](https://github.com/rudderlabs/ai-sdk-python/issues/111)) ([dddc22c](https://github.com/rudderlabs/ai-sdk-python/commit/dddc22c774942ffe9e2a53ebcc6ec81cea184bd0))
* count a model request once when spans nest or LlamaIndex adds a prep span ([#108](https://github.com/rudderlabs/ai-sdk-python/issues/108)) ([104f7ca](https://github.com/rudderlabs/ai-sdk-python/commit/104f7ca6af0b27303bc19054ed911d77075185a0))
* count tool outputs with successful false as failed calls ([#101](https://github.com/rudderlabs/ai-sdk-python/issues/101)) ([fbc4a6a](https://github.com/rudderlabs/ai-sdk-python/commit/fbc4a6a16fd23889459c4ecd0c4982c0e08fb2c7))
* **litellm:** track litellm.responses and aresponses calls ([#112](https://github.com/rudderlabs/ai-sdk-python/issues/112)) ([a8347c5](https://github.com/rudderlabs/ai-sdk-python/commit/a8347c5f04a125c560e9fe64026c0c38867695a9))
* map cache writes, provider IDs, finish reasons, Traceloop tools and Mirascope usage ([#104](https://github.com/rudderlabs/ai-sdk-python/issues/104)) ([40cc5a1](https://github.com/rudderlabs/ai-sdk-python/commit/40cc5a155061271353a95d45547436d30660ac92))
* **mcp:** count a cancelled first call to a native capability tool ([#110](https://github.com/rudderlabs/ai-sdk-python/issues/110)) ([8fe540a](https://github.com/rudderlabs/ai-sdk-python/commit/8fe540addec3e2d36bfc73c031f8ec0ee39e972b))
* treat Pydantic AI, Mirascope and Eve message keys as span content ([#102](https://github.com/rudderlabs/ai-sdk-python/issues/102)) ([5743584](https://github.com/rudderlabs/ai-sdk-python/commit/5743584a8b0513e5d5514aa5c8bd69c2a2b59c30))


### Documentation

* add a Using Composio note to the integrations guide ([#97](https://github.com/rudderlabs/ai-sdk-python/issues/97)) ([80b6aa3](https://github.com/rudderlabs/ai-sdk-python/commit/80b6aa3311670544356d54253029510d99667a63))
* **litellm:** add verified CrewAI and DSPy guides ([#105](https://github.com/rudderlabs/ai-sdk-python/issues/105)) ([7e72090](https://github.com/rudderlabs/ai-sdk-python/commit/7e7209093d2236a7a43852dc3747c0820e62cc0c))
* **mcp:** add auth provider recipe for identifying users ([#98](https://github.com/rudderlabs/ai-sdk-python/issues/98)) ([900e0ba](https://github.com/rudderlabs/ai-sdk-python/commit/900e0ba03aac10b55b7b418eaf45972e075dcd1c))
* **tracing:** add verified Pydantic AI and Google ADK span guides ([#100](https://github.com/rudderlabs/ai-sdk-python/issues/100)) ([91cbebf](https://github.com/rudderlabs/ai-sdk-python/commit/91cbebf5a23647238e8212d6649b03770d27275e))

## [0.13.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.12.0...v0.13.0) (2026-11-13)


### Features

* add accept_output so an accepted token cap does not decide the outcome ([#86](https://github.com/rudderlabs/ai-sdk-python/issues/86)) ([2c8a841](https://github.com/rudderlabs/ai-sdk-python/commit/2c8a84106e06eb7a615672948003ef198d827ec0))
* add per-call input and output text to ai_llm_response_received ([#85](https://github.com/rudderlabs/ai-sdk-python/issues/85)) ([514bc84](https://github.com/rudderlabs/ai-sdk-python/commit/514bc844dbab9cdd3319c045f6d9011a00e9b3f4))
* emit wrapper and manual spans with emit_spans ([#89](https://github.com/rudderlabs/ai-sdk-python/issues/89)) ([58617d0](https://github.com/rudderlabs/ai-sdk-python/commit/58617d00cb2d40d0f7cdf3d2957ce2afad8502fb))
* export mask_text, align trimming and request_context with Node ([#90](https://github.com/rudderlabs/ai-sdk-python/issues/90)) ([bda760d](https://github.com/rudderlabs/ai-sdk-python/commit/bda760d9bded7848f5df02750084c6f86339e181))
* **mcp:** add client_info_fallback, resolved after remembered clients ([#88](https://github.com/rudderlabs/ai-sdk-python/issues/88)) ([893dc0d](https://github.com/rudderlabs/ai-sdk-python/commit/893dc0d47a3d21bd8cf087c913c55b3d61f3d7df))


### Miscellaneous

* normalise the SDK version in recorded spans-off fixtures ([#93](https://github.com/rudderlabs/ai-sdk-python/issues/93)) ([16b8769](https://github.com/rudderlabs/ai-sdk-python/commit/16b87691dd162271f30cd58fe8db6160638191f1))

## [0.12.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.11.0...v0.12.0) (2026-11-12)


### Features

* add track_classification for app-sent classifications ([#80](https://github.com/rudderlabs/ai-sdk-python/issues/80)) ([d85ad14](https://github.com/rudderlabs/ai-sdk-python/commit/d85ad145c47fc0fdc5dc97d3a152d2dab7502061))
* **mcp:** add OAuth client and remembered client name to MCP events ([#78](https://github.com/rudderlabs/ai-sdk-python/issues/78)) ([c6a311e](https://github.com/rudderlabs/ai-sdk-python/commit/c6a311ed94bf8ab8ff2d8c80f965f299e626de79))
* **mcp:** add opt-in submit_feedback tool and deprecate request_capability ([#84](https://github.com/rudderlabs/ai-sdk-python/issues/84)) ([eea2407](https://github.com/rudderlabs/ai-sdk-python/commit/eea2407f49d3689059cf5488dc2c18637ce29955))
* **spec:** add per-call content and wrapper span contract ([#79](https://github.com/rudderlabs/ai-sdk-python/issues/79)) ([bfdbd71](https://github.com/rudderlabs/ai-sdk-python/commit/bfdbd7134b10db65928c28b823dcd7eef08e48b6))


### Bug Fixes

* **deps:** bump the github-actions-version group with 2 updates ([#75](https://github.com/rudderlabs/ai-sdk-python/issues/75)) ([74aa096](https://github.com/rudderlabs/ai-sdk-python/commit/74aa096da86f4f28e7b53316d3060ccee10107b8))
* **mcp:** give the request_capability tool a title and full annotations ([#76](https://github.com/rudderlabs/ai-sdk-python/issues/76)) ([9ced45c](https://github.com/rudderlabs/ai-sdk-python/commit/9ced45cf7a9558b4897a7020be12aedfafdf8c3a))
* **mcp:** keep client-controlled text out of MCP events ([#81](https://github.com/rudderlabs/ai-sdk-python/issues/81)) ([ea481fb](https://github.com/rudderlabs/ai-sdk-python/commit/ea481fbef42c5f76f47c8089ca1a9819f889cd2a))
* **tracing:** mask strings inside structured content attributes ([#83](https://github.com/rudderlabs/ai-sdk-python/issues/83)) ([9bd1168](https://github.com/rudderlabs/ai-sdk-python/commit/9bd1168c20e08c0c6c827879058e73cde5def0e7))
* **tracing:** strip error text and content keys from all attribute locations ([#82](https://github.com/rudderlabs/ai-sdk-python/issues/82)) ([a7c8e83](https://github.com/rudderlabs/ai-sdk-python/commit/a7c8e833cea2b609d8c1210c2df47ec68cb65d03))

## [0.11.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.10.0...v0.11.0) (2026-11-05)


### ⚠ BREAKING CHANGES

* fixes from the production audit of AI events ([#73](https://github.com/rudderlabs/ai-sdk-python/issues/73))

### Bug Fixes

* fixes from the production audit of AI events ([#73](https://github.com/rudderlabs/ai-sdk-python/issues/73)) ([21aba67](https://github.com/rudderlabs/ai-sdk-python/commit/21aba67cde031d48696a2063dee492254292ddc2))

## [0.10.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.9.0...v0.10.0) (2026-11-05)


### ⚠ BREAKING CHANGES

* **mcp:** turn request_context off by default ([#71](https://github.com/rudderlabs/ai-sdk-python/issues/71))

### Features

* **mcp:** turn request_context off by default ([#71](https://github.com/rudderlabs/ai-sdk-python/issues/71)) ([331c4f3](https://github.com/rudderlabs/ai-sdk-python/commit/331c4f325de3969911b5f7b01bc5da2b7f925296))


### Miscellaneous

* **deps:** test against rudder-sdk-python 2.2.1 ([#72](https://github.com/rudderlabs/ai-sdk-python/issues/72)) ([b5024ff](https://github.com/rudderlabs/ai-sdk-python/commit/b5024ffff918ca485e7810f94986c82bd41527a0))
* **deps:** update pyasn1 to 0.6.5 ([#69](https://github.com/rudderlabs/ai-sdk-python/issues/69)) ([91a75f4](https://github.com/rudderlabs/ai-sdk-python/commit/91a75f470302228b775d106262a6517c3bbb03ac))

## [0.9.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.8.0...v0.9.0) (2026-11-04)


### Features

* add usage lifecycle options and fix Claude adapter usage gaps ([#64](https://github.com/rudderlabs/ai-sdk-python/issues/64)) ([0dcea88](https://github.com/rudderlabs/ai-sdk-python/commit/0dcea8876eaf6c352b01da7d31d4ed69f7367ab1))
* **catalog:** cover every SDK property and reuse shared properties ([#66](https://github.com/rudderlabs/ai-sdk-python/issues/66)) ([19531ca](https://github.com/rudderlabs/ai-sdk-python/commit/19531ca9ec57cf46f3ae6e233564549e00ae2a73))
* **mcp:** fill event gaps on stateless servers ([#67](https://github.com/rudderlabs/ai-sdk-python/issues/67)) ([a9ce88c](https://github.com/rudderlabs/ai-sdk-python/commit/a9ce88c597c206c4a08dcde9823b2df3ded2d719))


### Bug Fixes

* **deps:** bump the github-actions-version group with 3 updates ([#63](https://github.com/rudderlabs/ai-sdk-python/issues/63)) ([7476684](https://github.com/rudderlabs/ai-sdk-python/commit/7476684d0a3ee59a8faa7144ff45a8df5170fbfa))


### Miscellaneous

* **deps:** test against rudder-sdk-python 2.2.0 ([#68](https://github.com/rudderlabs/ai-sdk-python/issues/68)) ([8f90c92](https://github.com/rudderlabs/ai-sdk-python/commit/8f90c92ed533a5cd271a0b32e0e717371b38a3fb))

## [0.8.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.7.0...v0.8.0) (2026-10-30)


### Features

* add one-shot interactions and v0.4 client events ([#56](https://github.com/rudderlabs/ai-sdk-python/issues/56)) ([1f1c5b1](https://github.com/rudderlabs/ai-sdk-python/commit/1f1c5b163000a066cf2b1092b8b5721ee33f8e5b))
* add per-event sampling with sample_rate ([#58](https://github.com/rudderlabs/ai-sdk-python/issues/58)) ([05a22ef](https://github.com/rudderlabs/ai-sdk-python/commit/05a22ef6219ce4a7ba3488b7f2e3c48bb111367f))
* add v0.4 server fields from the customer audit ([#57](https://github.com/rudderlabs/ai-sdk-python/issues/57)) ([7eb4c7d](https://github.com/rudderlabs/ai-sdk-python/commit/7eb4c7dfe4fc837f416e7a09e15b1151a166fda8))
* **spec:** release AI events spec v0.4.0 ([#60](https://github.com/rudderlabs/ai-sdk-python/issues/60)) ([6117a65](https://github.com/rudderlabs/ai-sdk-python/commit/6117a65283516a43ca2e403f8afc241d53366058))
* support runs that pause and resume more than once ([#59](https://github.com/rudderlabs/ai-sdk-python/issues/59)) ([6fb7b7b](https://github.com/rudderlabs/ai-sdk-python/commit/6fb7b7b2270ab7264df761120ff0d36d48c7c502))


### Miscellaneous

* move the PR title check to check-pr-title v2.0.3 ([#54](https://github.com/rudderlabs/ai-sdk-python/issues/54)) ([4fbab29](https://github.com/rudderlabs/ai-sdk-python/commit/4fbab290c8b0b0b41c8b4411e20f65ca9fb4cf44))
* run CI on stacked PRs and drop the develop branch ([#62](https://github.com/rudderlabs/ai-sdk-python/issues/62)) ([866858c](https://github.com/rudderlabs/ai-sdk-python/commit/866858c55ff31b075f22247e27b8b8c3d29a0d24))

## [0.7.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.6.0...v0.7.0) (2026-10-27)


### Features

* add the migration check command and a recording client ([#51](https://github.com/rudderlabs/ai-sdk-python/issues/51)) ([a527122](https://github.com/rudderlabs/ai-sdk-python/commit/a527122eb5f5b4b7fd2c957f19e84ebcb78d078a))


### Bug Fixes

* argument_keys set diff, stream usage, app_error, null MCP _meta ([#53](https://github.com/rudderlabs/ai-sdk-python/issues/53)) ([963b49d](https://github.com/rudderlabs/ai-sdk-python/commit/963b49d7cf984eb51594459482a75d2bead7dde2))
* **deps:** bump certifi to 2026.10.23 to drop emSign roots [SEC-771] ([#48](https://github.com/rudderlabs/ai-sdk-python/issues/48)) ([882f31f](https://github.com/rudderlabs/ai-sdk-python/commit/882f31f4db131ade94cc85ffa76b07a92eafbc78))
* **deps:** bump langgraph-checkpoint-sqlite and filelock for alerts ([#49](https://github.com/rudderlabs/ai-sdk-python/issues/49)) ([bd55471](https://github.com/rudderlabs/ai-sdk-python/commit/bd55471a1522bd54c47db0090f07fd8007f97471))
* pass the RudderStack client's flush errors to on_error ([#52](https://github.com/rudderlabs/ai-sdk-python/issues/52)) ([39a0fa3](https://github.com/rudderlabs/ai-sdk-python/commit/39a0fa39ec76879057754dd23268240db0692491))


### Miscellaneous

* **deps-dev:** bump uv-build from 0.12.24 to 0.13.1 in the uv-version-non-major group ([#46](https://github.com/rudderlabs/ai-sdk-python/issues/46)) ([b057eea](https://github.com/rudderlabs/ai-sdk-python/commit/b057eea540d2e28dfb5e84090c474f4b0e42ddf9))
* **deps:** bump the github-actions-version group with 2 updates ([#45](https://github.com/rudderlabs/ai-sdk-python/issues/45)) ([ec970db](https://github.com/rudderlabs/ai-sdk-python/commit/ec970db1127e663fdd257fea35e5d1bacb09a00e))

## [0.6.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.5.0...v0.6.0) (2026-10-23)


### Features

* cap every in-memory store with configurable limits ([#43](https://github.com/rudderlabs/ai-sdk-python/issues/43)) ([1406c84](https://github.com/rudderlabs/ai-sdk-python/commit/1406c840b0b4f6a742b68694e5e45ac434f80b3a))
* contain every tracking failure and report it through on_error ([#42](https://github.com/rudderlabs/ai-sdk-python/issues/42)) ([de80990](https://github.com/rudderlabs/ai-sdk-python/commit/de809909e0de0d31d4c6494ec2e6b70432a0859a))
* drain clients on flush, add shutdown() and an exit flush ([#44](https://github.com/rudderlabs/ai-sdk-python/issues/44)) ([363e03f](https://github.com/rudderlabs/ai-sdk-python/commit/363e03f89d1adccf8953806753da6d521e89c4e6))


### Bug Fixes

* match Node and Go on Bedrock/Vertex requested_model and MCP key order ([#41](https://github.com/rudderlabs/ai-sdk-python/issues/41)) ([af9aee9](https://github.com/rudderlabs/ai-sdk-python/commit/af9aee975191fbd1b24113f26ad05399fceb6c5d))
* **pricing:** price India-region Bedrock inference profiles ([#40](https://github.com/rudderlabs/ai-sdk-python/issues/40)) ([ee381ed](https://github.com/rudderlabs/ai-sdk-python/commit/ee381ed60e5006c5636883dc373f6dfae04a293b))


### Miscellaneous

* fix git credentials in the branch-cleanup job ([#38](https://github.com/rudderlabs/ai-sdk-python/issues/38)) ([4c717e9](https://github.com/rudderlabs/ai-sdk-python/commit/4c717e931ccdedfc73d62d47fa86817bf9a21ef4))

## [0.5.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.4.0...v0.5.0) (2026-10-19)


### ⚠ BREAKING CHANGES

* apply the cross-SDK parity round-up fixes ([#37](https://github.com/rudderlabs/ai-sdk-python/issues/37))
* make trace_id from spans opt-in ([#36](https://github.com/rudderlabs/ai-sdk-python/issues/36))
* align the SDK with AI events spec v0.3 ([#33](https://github.com/rudderlabs/ai-sdk-python/issues/33))

### Features

* add provider and serverless examples, LangChain and Gemini fixes ([#30](https://github.com/rudderlabs/ai-sdk-python/issues/30)) ([beb1039](https://github.com/rudderlabs/ai-sdk-python/commit/beb10395d1b666500029e58b645ab9215582a998))
* align the SDK with AI events spec v0.3 ([#33](https://github.com/rudderlabs/ai-sdk-python/issues/33)) ([602f218](https://github.com/rudderlabs/ai-sdk-python/commit/602f2180e1840a566980123d147a1dced51667bc))
* make trace_id from spans opt-in ([#36](https://github.com/rudderlabs/ai-sdk-python/issues/36)) ([3fe4e47](https://github.com/rudderlabs/ai-sdk-python/commit/3fe4e4705f1e37f4882799a7330ab2091ed6d46e))
* **mcp:** add MCP server events with wrap_mcp_server ([#32](https://github.com/rudderlabs/ai-sdk-python/issues/32)) ([e1ba37d](https://github.com/rudderlabs/ai-sdk-python/commit/e1ba37d755c72131a6607e572abe865cab1dec83))


### Bug Fixes

* apply the cross-SDK parity round-up fixes ([#37](https://github.com/rudderlabs/ai-sdk-python/issues/37)) ([86f4297](https://github.com/rudderlabs/ai-sdk-python/commit/86f42979b31d3b434b97a32bd461011e5f8e3bee))


### Miscellaneous

* **deps:** bump astral-sh/setup-uv from 10.2.0 to 10.3.0 in the github-actions-version group ([#31](https://github.com/rudderlabs/ai-sdk-python/issues/31)) ([8c7372d](https://github.com/rudderlabs/ai-sdk-python/commit/8c7372dc104d0d12325a8be8fbc9a5af3a539d4d))
* **deps:** bump langgraph-checkpoint-sqlite to 3.1.1 in the langgraph-checkpoint example ([#35](https://github.com/rudderlabs/ai-sdk-python/issues/35)) ([a46e406](https://github.com/rudderlabs/ai-sdk-python/commit/a46e40628e7447c51af6fba94e9d57607591224d))

## [0.4.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.3.0...v0.4.0) (2026-10-14)


### Features

* add AI gateway and LiteLLM instrumentation ([#26](https://github.com/rudderlabs/ai-sdk-python/issues/26)) ([7e27462](https://github.com/rudderlabs/ai-sdk-python/commit/7e274626f61f48b064559efe630afafc49eed0b9))
* add Bedrock Converse integration and cloud model pricing ([#18](https://github.com/rudderlabs/ai-sdk-python/issues/18)) ([327fcf8](https://github.com/rudderlabs/ai-sdk-python/commit/327fcf8cf63818b2d4f4a2f3b2c2b9335f71d504))
* add reasoning tokens and Google Gen AI integration ([#20](https://github.com/rudderlabs/ai-sdk-python/issues/20)) ([ec3fcee](https://github.com/rudderlabs/ai-sdk-python/commit/ec3fcee25d8fc82e4e3434d9f09a085d1f085558))
* **ai:** add multi-agent usage and tool metrics ([#17](https://github.com/rudderlabs/ai-sdk-python/issues/17)) ([185a91e](https://github.com/rudderlabs/ai-sdk-python/commit/185a91e905cdb7c296a9b2fcf2fd6110d9952e8a))
* **ci:** add local model and cassette validation tiers ([#22](https://github.com/rudderlabs/ai-sdk-python/issues/22)) ([c36ad34](https://github.com/rudderlabs/ai-sdk-python/commit/c36ad34c4bdd5bec322b4dd469f652997003ff3a))
* **examples:** add agent, bot and stream-failure examples ([#27](https://github.com/rudderlabs/ai-sdk-python/issues/27)) ([73d117d](https://github.com/rudderlabs/ai-sdk-python/commit/73d117d204b6de2330007f417e9138b856805e78))
* **openai-agents:** track OpenAI Agents SDK runs ([#19](https://github.com/rudderlabs/ai-sdk-python/issues/19)) ([e38ba64](https://github.com/rudderlabs/ai-sdk-python/commit/e38ba64c5ab92a546e29da235ef47925f93dccbc))


### Bug Fixes

* align Python AI SDK parity and conformance behavior ([#25](https://github.com/rudderlabs/ai-sdk-python/issues/25)) ([8b68cf7](https://github.com/rudderlabs/ai-sdk-python/commit/8b68cf7015c3ce4b95df66560e4a56498097cca7))
* contain analytics failures and CLI-only usage ([#16](https://github.com/rudderlabs/ai-sdk-python/issues/16)) ([91d80f9](https://github.com/rudderlabs/ai-sdk-python/commit/91d80f9c6cdc417f05af4641553eb6acf95f82ab))
* **deps:** require a patched LiteLLM and isolate its tests ([#28](https://github.com/rudderlabs/ai-sdk-python/issues/28)) ([a9953ec](https://github.com/rudderlabs/ai-sdk-python/commit/a9953ecc4e840dc4917a55514c2607b2bc092e13))


### Miscellaneous

* complete parked Python SDK follow-ups ([#15](https://github.com/rudderlabs/ai-sdk-python/issues/15)) ([92b8c7b](https://github.com/rudderlabs/ai-sdk-python/commit/92b8c7b6d20709684c50b5082daab138491d0401))

## [0.3.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.2.0...v0.3.0) (2026-10-13)


### Features

* add opt-in tool_breakdown to ai_response_received ([#11](https://github.com/rudderlabs/ai-sdk-python/issues/11)) ([baf6164](https://github.com/rudderlabs/ai-sdk-python/commit/baf6164e605f7ecfc1673107abf4d9d550472b09))

## [0.2.0](https://github.com/rudderlabs/ai-sdk-python/compare/v0.1.1...v0.2.0) (2026-10-13)


### Features

* merge the OpenTelemetry tracing SDK into rudderstack-ai ([#6](https://github.com/rudderlabs/ai-sdk-python/issues/6)) ([5010957](https://github.com/rudderlabs/ai-sdk-python/commit/50109573c4583beec737b4e6a0ba6777382e90c0))


### Bug Fixes

* report resumed Claude sessions per turn and never send unknown costs ([#9](https://github.com/rudderlabs/ai-sdk-python/issues/9)) ([532f4d3](https://github.com/rudderlabs/ai-sdk-python/commit/532f4d313471e8f795ff6de57ac47ac6b5e6bd10))

## [0.1.1](https://github.com/rudderlabs/ai-sdk-python/compare/v0.1.0...v0.1.1) (2026-10-09)


### Miscellaneous

* **deps:** bump astral-sh/setup-uv from 8.3.2 to 10.2.0 in the github-actions-version group ([#3](https://github.com/rudderlabs/ai-sdk-python/issues/3)) ([be3a19f](https://github.com/rudderlabs/ai-sdk-python/commit/be3a19f7d7bc6a358fb514d9633e1d92965ff3e0))


### Documentation

* note 0.1.0 was uploaded by hand and drop first-release steps ([#4](https://github.com/rudderlabs/ai-sdk-python/issues/4)) ([ab2df64](https://github.com/rudderlabs/ai-sdk-python/commit/ab2df642381d75cb6ef57c78cbcfa67221090e34))

## 0.1.0 (2026-10-09)


### Features

* initial release of rudderstack-ai ([#1](https://github.com/rudderlabs/ai-sdk-python/issues/1)) ([a670238](https://github.com/rudderlabs/ai-sdk-python/commit/a670238eb7fb0ac6d4081c73a7526159383d00d9))


### Miscellaneous

* initial commit ([b2b129b](https://github.com/rudderlabs/ai-sdk-python/commit/b2b129ba29c2bd2d704611c7b4940c8cf382b6d7))
