"""Per-event sampling (``configure(sample_rates=...)``)."""

from __future__ import annotations

import hashlib
import logging
import math
import random
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger("rudderstack.ai")


def sample_rates_of(value: Mapping[str, float] | None) -> dict[str, float]:
    """``sample_rates`` validated: event name to rate, or a ``TypeError`` / ``ValueError``."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("sample_rates must map event names to rates from 0 to 1")
    rates: dict[str, float] = {}
    for event, rate in value.items():
        if not isinstance(event, str) or not event:
            raise ValueError("sample_rates: event names must be non-empty strings")
        if isinstance(rate, bool) or not isinstance(rate, int | float):
            raise TypeError(f"sample_rates: {event!r} needs a rate from 0 to 1")
        if math.isnan(rate) or not 0 <= rate <= 1:
            raise ValueError(f"sample_rates: {event!r} needs a rate from 0 to 1")
        rates[event] = rate
    return rates


def bucket(interaction_id: str) -> float:
    """Where an interaction falls in [0, 1): the first 4 bytes of SHA-256 over its id.

    Every event of the interaction gets the same draw, so they are kept or dropped together.
    Identical in Node.js and Go.
    """
    # Pair up surrogates, then turn lone ones into U+FFFD, as Node's and Go's UTF-8 encoding does.
    canonical = interaction_id.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    digest = hashlib.sha256(canonical.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


def sample(event: str, properties: dict[str, Any], rates: Mapping[str, float]) -> dict[str, Any] | None:
    """The properties to send under ``sample_rates``.

    App stamps are discarded; SDK ``sample_rate`` is added when kept below rate 1; ``None`` when sampled out.
    Events without an ``interaction_id`` draw at random.
    """
    rate = rates.get(event)
    if rate is None or rate >= 1:
        return {k: v for k, v in properties.items() if k != "sample_rate"}
    interaction_id = properties.get("interaction_id")
    draw = (
        bucket(interaction_id) if isinstance(interaction_id, str) and interaction_id else random.random()  # noqa: S311 (sampling, not security)
    )
    if draw >= rate:
        logger.debug("rudderstack.ai: sampled out %s", event)
        return None
    return {**properties, "sample_rate": rate}
