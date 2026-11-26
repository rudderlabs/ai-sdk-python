# Client events

See the [shared client specification](../spec/CLIENT-EVENTS.md) for web and mobile SDKs, one-shot interactions, suggestions, feedback, client engagement and declared tool events since v0.4.

Client `ai_response_received` accepts `response_status: "incomplete"` for a rendered partial terminal answer. Preserve the server status on the client copy. The schema filename remains v0.2.

For a feature without a chat thread, set `one_shot=True` when starting the interaction or task. Return the interaction ID to the client and use it as both `interaction_id` and `conversation_id`. Explicit or context conversation IDs take precedence; the existing chat default still generates a separate conversation ID. See [interaction lifecycle](api.md#interaction-lifecycle) for one-shot IDs and [user actions](events.md#ai_user_action) for export destinations.
