# Support API (FastAPI)

A realistic support chat service:

- `POST /chat` answers with a tool loop and returns `interaction_id` with the answer.
- `POST /chat/stream` streams the answer; `interaction.bind()` keeps the interaction open until the stream ends, and the `x-interaction-id` header carries its ID.
- `POST /feedback` sends `ai_user_action` server-side with `track_action`.

Identity is set once per request with `ai_context`; `intent` comes from a stand-in classifier and `outcome` is set from what happened.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run uvicorn app:app --port 8000
```

Try it:

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"user_id": "user_42", "message": "Where is the refund for order 7?"}'
# -> {"answer": "...", "conversation_id": "conv_...", "interaction_id": "int_..."}

curl -N localhost:8000/chat/stream -H 'content-type: application/json' \
  -d '{"user_id": "user_42", "message": "Thanks!"}'

curl -s localhost:8000/feedback -H 'content-type: application/json' \
  -d '{"user_id": "user_42", "conversation_id": "conv_...", "interaction_id": "int_...", "helpful": true}'
```

## Events sent per request

| Endpoint | Events |
| --- | --- |
| `/chat` | `ai_user_prompt_created`, `ai_response_received` (`intent`, `outcome`, tool and call counts) |
| `/chat/stream` | the same, sent when the stream finishes, with `time_to_first_token_ms` |
| `/feedback` | `ai_user_action` (`feedback_text` only if content capture is on) |
