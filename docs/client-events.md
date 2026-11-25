# Client events

See the [shared client specification](../spec/CLIENT-EVENTS.md) for web and mobile SDKs, one-shot interactions, suggestions, feedback, client engagement and declared tool events since v0.4.

Client `ai_response_received` accepts `response_status: "incomplete"` for a rendered partial terminal answer. Preserve the server status on the client copy. The schema keeps its v0.2 filename for this additive enum change.

See [interaction lifecycle](api.md#interaction-lifecycle) for one-shot IDs and [user actions](events.md#ai_user_action) for export destinations.
