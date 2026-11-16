"""SDK-6799: a joined synthetic parent keeps call-ancestor coverage through manual middleware."""

from __future__ import annotations

from typing import Any

import pytest
from test_span_dedup import MODEL
from test_span_dedup_review import _provider, model_call, names

import rudderstack.ai as ai


@pytest.mark.parametrize("adopt", [False, True])
@pytest.mark.parametrize("operation", ["execute_tool", "retrieval", "invoke_agent"])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_joined_synthetic_parent_retains_call_coverage_through_manual_middleware(
    analytics: Any, kind: str, operation: str, adopt: bool
) -> None:
    ai.configure(emit_spans=True)
    provider, apm = _provider(analytics)
    tracer = provider.get_tracer("app")

    def work() -> None:
        with ai.span(name="middleware", operation=operation):  # type: ignore[arg-type]
            tracer.start_span("provider", attributes=MODEL).end()

    with ai.ai_interaction(user_id="u") as interaction:
        with ai.join_interaction(interaction.id, parent_span_id="1234567890abcdef"):
            if adopt:
                with tracer.start_as_current_span("outer", attributes=MODEL):
                    model_call(kind, work)
            else:
                model_call(kind, work)
    assert provider.force_flush()
    assert len(apm.get_finished_spans()) == (2 if adopt else 1)
    assert sorted(names(analytics)) == sorted(
        ["middleware", "chat gpt-4o-mini" if kind == "wrapper" else "integration model"]
    )
    provider.shutdown()
