"""Customer-supplied model prices, used when a framework doesn't report cost.

No prices ship with the package: list prices change and many teams pay negotiated
rates. Without a registered price, events carry tokens only and ``total_cost_usd``
is omitted. Prices are USD per 1M tokens.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Price:
    """Per-model prices in USD per 1M tokens.

    Attributes:
        input_per_mtok: Uncached input tokens.
        output_per_mtok: Output tokens.
        cached_input_per_mtok: Cache reads. Defaults to the input rate.
        cache_write_per_mtok: Cache writes (Anthropic). Defaults to the input rate.
    """

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None


def round_half_up(value: float) -> int:
    """JavaScript's ``Math.round``: halves round up, never to even, so both SDKs send the same numbers."""
    return math.floor(value + 0.5)


def round_cost(value: float) -> float:
    """A USD amount rounded to 1e-8 the way the Node.js SDK does (``Math.round(n * 1e8) / 1e8``)."""
    return round_half_up(value * 1e8) / 1e8


# (provider or None for any provider, model or model prefix) -> Price
_PRICES: dict[tuple[str | None, str], Price] = {}
_lock = threading.Lock()


def register_price(
    model: str,
    *,
    input_per_mtok: float,
    output_per_mtok: float,
    cached_input_per_mtok: float | None = None,
    cache_write_per_mtok: float | None = None,
    provider: str | None = None,
) -> None:
    """Add or replace the price of a model.

    ``model`` matches exactly or as the longest prefix, so ``gpt-4o`` also prices
    ``gpt-4o-2024-08-06``. A provider-specific price beats one registered for any provider.

    Args:
        model: Model name or prefix, matched case-insensitively.
        input_per_mtok: USD per 1M uncached input tokens.
        output_per_mtok: USD per 1M output tokens.
        cached_input_per_mtok: USD per 1M cache-read tokens. Defaults to ``input_per_mtok``.
        cache_write_per_mtok: USD per 1M cache-write tokens. Defaults to ``input_per_mtok``.
        provider: Restrict the price to one provider (e.g. ``azure.ai.openai``). ``None`` matches any.

    Raises:
        ValueError: ``model`` is empty, or a rate is negative, infinite or NaN.
    """
    if not model:
        raise ValueError("register_price: model must be a non-empty string")
    rates = {
        "input_per_mtok": input_per_mtok,
        "output_per_mtok": output_per_mtok,
        "cached_input_per_mtok": cached_input_per_mtok,
        "cache_write_per_mtok": cache_write_per_mtok,
    }
    for name, rate in rates.items():
        # A negative or non-finite rate would produce a cost the event schema rejects.
        if rate is not None and not (math.isfinite(rate) and rate >= 0):
            raise ValueError(f"register_price: {name} must be a finite number >= 0, got {rate!r}")
    key = ((provider or "").lower() or None, model.lower())
    price = Price(input_per_mtok, output_per_mtok, cached_input_per_mtok, cache_write_per_mtok)
    with _lock:
        _PRICES[key] = price


def register_prices(prices: Mapping[str, Mapping[str, Any] | Price]) -> None:
    """Register several prices: ``{"gpt-4o": {"input_per_mtok": 2.5, "output_per_mtok": 10}}``.

    Args:
        prices: Model name to :func:`register_price` keyword arguments (or a :class:`Price`).
    """
    for model, spec in prices.items():
        register_price(model, **(asdict(spec) if isinstance(spec, Price) else dict(spec)))


def clear_prices() -> None:
    """Remove every registered price."""
    with _lock:
        _PRICES.clear()


def lookup_price(provider: str | None, model: str | None) -> Price | None:
    """Find the price for a call: exact match, then longest prefix; provider-specific wins ties."""
    if not model:
        return None
    model = model.lower()
    provider = (provider or "").lower()
    with _lock:
        candidates = [
            ((key_model == model, len(key_model), key_provider is not None), price)
            for (key_provider, key_model), price in _PRICES.items()
            if (key_provider is None or key_provider == provider) and model.startswith(key_model)
        ]
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


def estimate_cost(
    provider: str | None,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float | None:
    """Cost in USD, or ``None`` when the model has no registered price.

    ``input_tokens`` includes cached and cache-write tokens (spec v0.2 normalisation).
    """
    price = lookup_price(provider, model)
    if price is None:
        return None
    uncached = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
    cached_rate = price.input_per_mtok if price.cached_input_per_mtok is None else price.cached_input_per_mtok
    write_rate = price.input_per_mtok if price.cache_write_per_mtok is None else price.cache_write_per_mtok
    cost = (
        uncached * price.input_per_mtok
        + cached_input_tokens * cached_rate
        + cache_write_tokens * write_rate
        + output_tokens * price.output_per_mtok
    ) / 1_000_000
    return round_cost(cost)
