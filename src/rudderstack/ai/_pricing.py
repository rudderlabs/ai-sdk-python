"""Customer-supplied model prices, used when a framework doesn't report cost.

No prices ship with the package: list prices change and many teams pay negotiated
rates. Without a registered price, events carry tokens only and ``total_cost_usd``
is omitted. Prices are USD per 1M tokens.
"""

from __future__ import annotations

import math
import re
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
        cache_write_1h_per_mtok: One-hour cache writes (Anthropic). Defaults to the cache write rate.
    """

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    cache_write_1h_per_mtok: float | None = None


def round_half_up(value: float) -> int:
    """JavaScript's ``Math.round``: halves round up, never to even, so both SDKs send the same numbers."""
    return math.floor(value + 0.5)


def round_cost(value: float) -> float:
    """A USD amount rounded to 1e-8 the way the Node.js SDK does (``Math.round(n * 1e8) / 1e8``)."""
    return round_half_up(value * 1e8) / 1e8


# What may follow a registered name in a model it prices: dates, version numbers, tags, never a new name
# (``gpt-4o`` prices ``gpt-4o-2024-08-06``, not ``gpt-4o-mini``). Same pattern as the Node.js SDK.
# The alternatives never overlap and a ``:``/``@`` tag only ends the suffix, so matching is linear.
_VERSION_SUFFIX = re.compile(
    r"^(?:-[0-9]{4}-[0-9]{2}-[0-9]{2}|-[0-9]{8}|-[0-9]{3,4}|-v[0-9]+(?:\.[0-9]+)*|-latest)*"
    r"(?:[:@][0-9a-z._-]+)?$"
)

# (provider or None for any provider, model) -> Price
_PRICES: dict[tuple[str | None, str], Price] = {}
# Azure deployment name -> registered model name, for price lookup only (configure(azure_deployment_models)).
_AZURE_DEPLOYMENT_MODELS: dict[str, str] = {}
_BEDROCK_PROFILE_PREFIXES = ("us.", "us-gov.", "eu.", "apac.", "jp.", "au.", "global.")
_lock = threading.Lock()


def validate_azure_deployment_models(mapping: Mapping[str, str] | None) -> dict[str, str]:
    """``mapping`` lowercased, or ``TypeError`` unless every entry is a non-empty string -> string."""
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError("azure_deployment_models must be a mapping of deployment name to model name")
    for name, model in mapping.items():
        if not (isinstance(name, str) and name and isinstance(model, str) and model):
            raise TypeError("azure_deployment_models: names and models must be non-empty strings")
    return {name.lower(): model.lower() for name, model in mapping.items()}


def set_azure_deployment_models(mapping: dict[str, str]) -> None:
    """Replace the Azure deployment mapping with an already validated one."""
    with _lock:
        _AZURE_DEPLOYMENT_MODELS.clear()
        _AZURE_DEPLOYMENT_MODELS.update(mapping)


def _model_candidates(provider: str, model: str) -> list[str]:
    """Price lookup forms, from most literal to cloud-normalised."""
    if provider == "azure.ai.openai":
        model = _AZURE_DEPLOYMENT_MODELS.get(model, model)
    candidates = [model]
    if provider == "aws.bedrock":
        for prefix in _BEDROCK_PROFILE_PREFIXES:  # cross-region inference profiles
            if model.startswith(prefix):
                model = model[len(prefix) :]
                candidates.append(model)
                break
        if "." in model:  # vendor prefix: anthropic., amazon., meta.
            candidates.append(model.split(".", 1)[1])
    bare = candidates[0].rsplit("/", 1)[-1]
    if bare and bare != candidates[0]:  # a router's vendor-prefixed name (openai/gpt-4o) prices as gpt-4o
        candidates.append(bare)
    return candidates


def register_price(
    model: str,
    *,
    input_per_mtok: float,
    output_per_mtok: float,
    cached_input_per_mtok: float | None = None,
    cache_write_per_mtok: float | None = None,
    cache_write_1h_per_mtok: float | None = None,
    provider: str | None = None,
) -> None:
    """Add or replace the price of a model.

    ``model`` prices a call's model with exactly that name, or that name followed by a version
    suffix (``-2024-08-06``, ``-20251001``, ``-0613``, ``-v2``, ``:0``, ``@20241022``, ``-latest``),
    so ``gpt-4o`` prices ``gpt-4o-2024-08-06`` but never ``gpt-4o-mini``. A router's vendor-prefixed
    name (``openai/gpt-4o``) also matches by its last ``/`` segment; the full name wins a tie. The
    longest matching name wins, and a provider-specific price beats one registered for any provider.

    Args:
        model: Model name or prefix, matched case-insensitively.
        input_per_mtok: USD per 1M uncached input tokens.
        output_per_mtok: USD per 1M output tokens.
        cached_input_per_mtok: USD per 1M cache-read tokens. Defaults to ``input_per_mtok``.
        cache_write_per_mtok: USD per 1M cache-write tokens. Defaults to ``input_per_mtok``.
        cache_write_1h_per_mtok: USD per 1M one-hour cache-write tokens (Anthropic). Defaults to
            ``cache_write_per_mtok``.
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
        "cache_write_1h_per_mtok": cache_write_1h_per_mtok,
    }
    for name, rate in rates.items():
        # A negative or non-finite rate would produce a cost the event schema rejects.
        if rate is not None and not (math.isfinite(rate) and rate >= 0):
            raise ValueError(f"register_price: {name} must be a finite number >= 0, got {rate!r}")
    key = ((provider or "").lower() or None, model.lower())
    price = Price(
        input_per_mtok, output_per_mtok, cached_input_per_mtok, cache_write_per_mtok, cache_write_1h_per_mtok
    )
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
    """Remove every registered price (the Azure deployment mapping stays)."""
    with _lock:
        _PRICES.clear()


# Labels naming the same service share prices; the emitted labels stay as they are. The Gemini
# API (``google``) and Vertex AI (``google.vertex``) are priced separately.
_SAME_SERVICE = {"gcp.gemini": "google", "gcp.vertex_ai": "google.vertex"}


def _service(provider: str) -> str:
    return _SAME_SERVICE.get(provider, provider)


def _provider_rank(registered: str | None, provider: str) -> int | None:
    """The call's provider beats its alias (Gemini API and Vertex AI are separate) beats any provider."""
    if registered == provider:
        return 2
    if registered is not None and _service(registered) == _service(provider):
        return 1
    if registered is None:
        return 0
    return None


def lookup_price(provider: str | None, model: str | None) -> Price | None:
    """Find the price for a call: the longest name matching it; on ties the provider, then its alias, wins."""
    if not model:
        return None
    model = model.lower()
    provider = (provider or "").lower()
    with _lock:
        models = _model_candidates(provider, model)
        candidates = [
            ((len(key_model), score, -position), price)
            for (key_provider, key_model), price in _PRICES.items()
            for position, candidate_model in enumerate(models)
            if (score := _provider_rank(key_provider, provider)) is not None
            and (
                candidate_model == key_model
                or (
                    candidate_model.startswith(key_model)
                    and _VERSION_SUFFIX.match(candidate_model[len(key_model) :])
                )
            )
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
    cache_write_1h_tokens: int = 0,
) -> float | None:
    """Cost in USD, or ``None`` when the model has no registered price.

    ``input_tokens`` includes cached and cache-write tokens (spec v0.2 normalisation);
    ``cache_write_1h_tokens`` are the one-hour part of ``cache_write_tokens``.
    """
    price = lookup_price(provider, model)
    if price is None:
        return None
    uncached = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
    cached_rate = price.input_per_mtok if price.cached_input_per_mtok is None else price.cached_input_per_mtok
    write_rate = price.input_per_mtok if price.cache_write_per_mtok is None else price.cache_write_per_mtok
    write_1h_rate = write_rate if price.cache_write_1h_per_mtok is None else price.cache_write_1h_per_mtok
    write_1h = min(cache_write_1h_tokens, cache_write_tokens)
    cost = (
        uncached * price.input_per_mtok
        + cached_input_tokens * cached_rate
        + (cache_write_tokens - write_1h) * write_rate
        + write_1h * write_1h_rate
        + output_tokens * price.output_per_mtok
    ) / 1_000_000
    return round_cost(cost)
