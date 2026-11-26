# Client events

See the [shared client specification](../spec/CLIENT-EVENTS.md) for web and mobile SDKs, one-shot interactions, suggestions, feedback, client engagement and declared tool events since v0.4.

Client `ai_response_received` accepts `response_status: "incomplete"` for a rendered partial terminal answer. Preserve the server status on the client copy. The schema filename remains v0.2.

For a feature without a chat thread, set `one_shot=True` when starting the interaction or task. Return `.id` as `interaction_id` and `.conversation_id` as `conversation_id` to the client. An explicit or inherited conversation ID takes precedence (the context's for an interaction, a chained parent's for a task); the existing chat default still generates a separate conversation ID. See [interaction lifecycle](api.md#interaction-lifecycle) for one-shot IDs and [user actions](events.md#ai_user_action) for export destinations.
