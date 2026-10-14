# Changelog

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
