"""Join an open interaction by ID where the SDK's context is lost."""

from __future__ import annotations

import contextvars
import logging
import re
import threading
import time
from typing import Any

from . import _span
from ._core import Interaction, _config, _ctx_var, _interaction_var, _join_var, open_interaction, safe_call

logger = logging.getLogger("rudderstack.ai")
_SPAN_ID = re.compile(r"[0-9a-f]{16}")
WARN_EVERY_S = 60.0
"""Shortest gap between two warnings of the same kind, so a hot worker cannot flood the log."""
_warned: dict[str, float] = {}
_warned_lock = threading.Lock()


def _warn(kind: str, message: str) -> None:
    """A WARNING at most once per ``WARN_EVERY_S`` per kind; DEBUG in between."""
    now = time.monotonic()
    with _warned_lock:
        last = _warned.get(kind)
        due = last is None or now - last >= WARN_EVERY_S
        if due:
            _warned[kind] = now
    logger.log(logging.WARNING if due else logging.DEBUG, "rudderstack.ai: " + message)


def _joined_parent(interaction: Interaction, span_id: Any) -> _span.SpanHandle | None:
    """New SDK spans nest under ``span_id`` in the interaction's SDK trace."""
    if not isinstance(span_id, str) or not _SPAN_ID.fullmatch(span_id) or not int(span_id, 16):
        return None
    # Resolve framework spans active now first: one begun lazily must order before the join.
    _span.integration_parent(interaction)
    with interaction._lock:
        if interaction._sdk_trace_id is None:
            interaction._sdk_trace_id = _span.new_trace_id()
        trace_id = interaction._sdk_trace_id
    return _span.SpanHandle(
        trace_id=trace_id,
        span_id=span_id,
        started_ns=time.time_ns(),
        interaction=interaction,
        interaction_id=interaction.id,
        seq=next(_span._seq),
    )


_Frame = tuple[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]], ...]
# One token frame per entry, per scope and context: reusable, re-entrant and shareable across threads.
# One variable for every scope, so a long-lived thread's context keeps no entry per scope it entered.
_entered: contextvars.ContextVar[dict[_JoinScope, tuple[_Frame, ...]] | None] = contextvars.ContextVar(
    "rudderstack_ai_join_entered", default=None
)


def _joinable(interaction: Interaction | None) -> bool:
    """Open and not pausing or paused, checked under the run's lock."""
    if interaction is None:
        return False
    with interaction._lock:
        return not interaction.ended and not interaction.paused


class _JoinScope:
    def __init__(self, interaction_id: Any, parent_span_id: Any) -> None:
        self.interaction_id, self.parent_span_id = interaction_id, parent_span_id

    def _resolve(self) -> tuple[Interaction, _span.SpanHandle | None] | None:
        found = open_interaction(self.interaction_id) if isinstance(self.interaction_id, str) else None
        interaction = found if _joinable(found) else None
        if interaction is None:
            _warn(
                "join:unknown",
                "join_interaction: no open interaction has this ID in this process; "
                "the block runs in the current context",
            )
            return None
        parent = None
        if _config.emit_spans and self.parent_span_id is not None:
            parent = _joined_parent(interaction, self.parent_span_id)
            if parent is None:
                _warn(
                    "join:parent",
                    "join_interaction: parent_span_id must be 16 lowercase hex characters, "
                    "not all zero; ignored",
                )
        # Parent resolvers and warning handlers can pause or end the target while it resolves.
        if not _joinable(interaction) or open_interaction(interaction.id) is not interaction:
            _warn(
                "join:unknown",
                "join_interaction: no open interaction has this ID in this process; "
                "the block runs in the current context",
            )
            return None
        return interaction, parent

    def __enter__(self) -> Interaction | None:
        joined: tuple[Interaction, _span.SpanHandle | None] | None = safe_call(self._resolve)
        frame: _Frame = ()
        if joined is not None:
            interaction, parent = joined
            outer = _interaction_var.get()
            # The run's own context, never the caller's metadata; framework runs started here count there.
            context = safe_call(interaction._saved_context)
            frame = (
                (_interaction_var, _interaction_var.set(interaction)),
                (_join_var, _join_var.set((interaction, outer if outer is not interaction else None))),
                *(((_ctx_var, _ctx_var.set(context)),) if context is not None else ()),
                *(((_span._active, _span._active.set(parent)),) if parent is not None else ()),
            )
        entered = _entered.get() or {}
        _entered.set({**entered, self: (*entered.get(self, ()), frame)})
        return joined[0] if joined is not None else None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        entered = _entered.get() or {}
        frames = entered.get(self)
        if not frames:
            return
        rest = dict(entered)
        if len(frames) > 1:
            rest[self] = frames[:-1]
        else:
            del rest[self]
        _entered.set(rest or None)
        for var, token in reversed(frames[-1]):
            try:
                var.reset(token)
            except (ValueError, RuntimeError):
                var.set(token.old_value if token.old_value is not contextvars.Token.MISSING else None)

    async def __aenter__(self) -> Interaction | None:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.__exit__(exc_type, exc, tb)


def join_interaction(interaction_id: str, *, parent_span_id: str | None = None) -> _JoinScope:
    """Run a block in an open interaction found by its ID, for code that lost the SDK's context.

    Use it with ``with`` or ``async with`` where context variables are not copied: a bare thread, a
    callback library, an in-process job queue. Wrapper calls, :func:`span` and integrations inside
    the block report into the joined interaction, which wins over the current one; the block gets
    it (or ``None``) and runs in its own context (identity, analytics client, an adapter's included,
    account, agent version, variant, conversation, session, also one read from its own cookies or
    request), never the caller's. A framework run started in the block counts for
    the joined interaction even when its parent run belongs to another one, and keeps its span parent;
    an interaction activated inside the block (a nested ``ai_interaction``, ``ai_task`` or
    ``activate()``) owns the framework runs started in it instead, under its own capture policy.
    With ``emit_spans``, ``parent_span_id`` (a span handle's ``span_id``, even of
    a span that already ended) parents the SDK spans started directly in the block, in the
    interaction's trace, ahead of the current SDK or OpenTelemetry parent; it is ignored with spans
    off. An unknown, paused or ended ID, or a malformed ``parent_span_id``, logs a warning (at most
    once a minute per kind) and the block runs in the current context (or without the parent).
    Never raises; exceptions from the block propagate unchanged.
    """
    return _JoinScope(interaction_id, parent_span_id)
