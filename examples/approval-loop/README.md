# Approval loop

A refund task waits for a manager, then finance, and resumes from a JSON snapshot each time. The three worker invocations simulate approval deliveries. In production, invoke the next worker from the approval handler and persist the snapshot together with the job state in your database.

Every pause sends `ai_response_received` with `response_status: paused`, the same interaction ID and only that segment's usage. The final answer adds `pause_count: 2` and `total_paused_ms`. `ai_task_started` is enabled here and sent only once.

Set `ANTHROPIC_API_KEY`, `RUDDERSTACK_WRITE_KEY` and `RUDDERSTACK_DATA_PLANE_URL`, then run `uv run examples/approval-loop/main.py` from the repository root. CI runs the test in `tests/e2e/test_examples.py`; locally run `uv run pytest -m e2e tests/e2e/test_examples.py -k approval_loop`.

Snapshots contain IDs, run metadata and the message context. With per-call content capture on, they also keep the masked content of a call whose event is still pending, and no other prompt or response content. Serialize approvals per job: a snapshot can be restored in another process, but the SDK does not coordinate workers or deduplicate replayed snapshots.
