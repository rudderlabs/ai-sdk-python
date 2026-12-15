"""Registered and bundled model prices, used when a framework doesn't report cost."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from importlib.resources import files
from typing import Any, Literal

PriceSource = Literal["registered", "default"]
CostSource = Literal["reported", "registered", "default"]

logger = logging.getLogger("rudderstack.ai")

SERVICE_TIERS = frozenset({"batch", "flex", "standard", "fast", "other"})
"""Spec ``service_tier`` values."""


@dataclass(frozen=True)
class LongContextPrice:
    """Rates for every token of a call whose input tokens exceed ``threshold_tokens``, in USD per 1M tokens.

    Attributes:
        threshold_tokens: Input tokens above which these rates apply (e.g. 200000).
        input_per_mtok: Uncached input tokens.
        output_per_mtok: Output tokens.
        cached_input_per_mtok: Cache reads. Defaults to this ``input_per_mtok``.
        cache_write_per_mtok: Cache writes. Defaults to this ``input_per_mtok``.
        cache_write_1h_per_mtok: One-hour cache writes. Defaults to this ``cache_write_per_mtok``.
    """

    threshold_tokens: float
    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    cache_write_1h_per_mtok: float | None = None


@dataclass(frozen=True)
class Price:
    """Per-model prices in USD per 1M tokens.

    Attributes:
        input_per_mtok: Uncached input tokens.
        output_per_mtok: Output tokens.
        cached_input_per_mtok: Cache reads. Defaults to the input rate.
        cache_write_per_mtok: Cache writes (Anthropic). Defaults to the input rate.
        cache_write_1h_per_mtok: One-hour cache writes (Anthropic). Defaults to the cache write rate.
        tier_multipliers: Token-cost multiplier per service tier, e.g. ``{"batch": 0.5, "fast": 2}``.
        long_context: Long-context rates (see :class:`LongContextPrice`).
        server_tool_per_call: USD per provider-hosted tool call, by kind: ``{"web_search": 0.01}``.
    """

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    cache_write_1h_per_mtok: float | None = None
    tier_multipliers: Mapping[str, float] | None = None
    long_context: LongContextPrice | None = None
    server_tool_per_call: Mapping[str, float] | None = None


def round_half_up(value: float) -> int:
    """JavaScript's ``Math.round``: halves round up, never to even, so both SDKs send the same numbers."""
    # floor plus a fractional compare: `value + 0.5` itself rounds (0.49999999999999994, 2**52 + 1).
    floor = math.floor(value)
    return floor + 1 if value - floor >= 0.5 else floor


def round_cost(value: float) -> float:
    """A USD amount rounded to 1e-8 the way the Node.js SDK does (``Math.round(n * 1e8) / 1e8``)."""
    return round_half_up(value * 1e8) / 1e8


# Accept version/date/tag suffixes, never a new model name (gpt-4o-mini); shared with Node.js.
# The alternatives never overlap and a ``:``/``@`` tag only ends the suffix, so matching is linear.
_VERSION_SUFFIX = re.compile(
    r"^(?:-[0-9]{4}-[0-9]{2}-[0-9]{2}|-[0-9]{8}|-[0-9]{3,4}|-v[0-9]+(?:\.[0-9]+)*|-latest)*"
    r"(?:[:@][0-9a-z._-]+)?$"
)

_PRICES: dict[tuple[str | None, str], Price] = {}
_default_entries: Sequence[object] | None = None
_default_table: dict[str, dict[tuple[str | None, str], Price]] | None = None
# Azure deployment name -> registered model name, for price lookup only (configure(azure_deployment_models)).
_AZURE_DEPLOYMENT_MODELS: dict[str, str] = {}
_BEDROCK_PROFILE_PREFIXES = ("us.", "us-gov.", "eu.", "apac.", "jp.", "au.", "in.", "global.")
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
    tier_multipliers: Mapping[str, float] | None = None,
    long_context: LongContextPrice | Mapping[str, Any] | None = None,
    server_tool_per_call: Mapping[str, float] | None = None,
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
        tier_multipliers: Token-cost multiplier per service tier (``batch``, ``flex``, ``standard``,
            ``fast``, ``other``), e.g. ``{"batch": 0.5, "flex": 0.5, "fast": 2}``. A tier without one is
            priced at 1.
        long_context: Rates for every token of a call whose input tokens exceed ``threshold_tokens``
            (long-context pricing, e.g. above 200K tokens): a :class:`LongContextPrice` or a mapping of its
            fields. Its cache rates default to its own ``input_per_mtok`` (one-hour writes to its
            ``cache_write_per_mtok``). The tier multiplier still applies.
        server_tool_per_call: USD per call of a provider-hosted tool, by kind: ``{"web_search": 0.01}``.
            The fees are added to a call's cost (``server_tool_cost_usd``) only when every kind it used
            has one.

    Raises:
        ValueError: ``model`` is empty, a rate, multiplier or fee is negative, infinite or NaN, a tier is
            unknown, or ``long_context`` is invalid.
    """
    if not model:
        raise ValueError("register_price: model must be a non-empty string")
    price = _build_price(
        input_per_mtok=input_per_mtok,
        output_per_mtok=output_per_mtok,
        cached_input_per_mtok=cached_input_per_mtok,
        cache_write_per_mtok=cache_write_per_mtok,
        cache_write_1h_per_mtok=cache_write_1h_per_mtok,
        tier_multipliers=tier_multipliers,
        long_context=long_context,
        server_tool_per_call=server_tool_per_call,
    )
    with _lock:
        _PRICES[((provider or "").lower() or None, model.lower())] = price


def _build_price(
    *,
    input_per_mtok: float,
    output_per_mtok: float,
    cached_input_per_mtok: float | None = None,
    cache_write_per_mtok: float | None = None,
    cache_write_1h_per_mtok: float | None = None,
    tier_multipliers: Mapping[str, float] | None = None,
    long_context: LongContextPrice | Mapping[str, Any] | None = None,
    server_tool_per_call: Mapping[str, float] | None = None,
) -> Price:
    _check_rates(
        "",
        input_per_mtok=input_per_mtok,
        output_per_mtok=output_per_mtok,
        cached_input_per_mtok=cached_input_per_mtok,
        cache_write_per_mtok=cache_write_per_mtok,
        cache_write_1h_per_mtok=cache_write_1h_per_mtok,
    )
    tiers: dict[str, float] | None = None
    if tier_multipliers is not None:
        tiers = {}
        for tier, multiplier in dict(tier_multipliers).items():
            if tier not in SERVICE_TIERS:
                raise ValueError(f"register_price: unknown service tier in tier_multipliers ({tier})")
            if not _valid(multiplier):
                raise ValueError(f"register_price: tier_multipliers.{tier} must be >= 0")
            tiers[tier] = float(multiplier)
    long = _long_context(long_context) if long_context is not None else None
    fees: dict[str, float] | None = None
    if server_tool_per_call is not None:
        fees = {}
        for kind, fee in dict(server_tool_per_call).items():
            if not _valid(fee):
                raise ValueError(f"register_price: server_tool_per_call.{kind} must be >= 0")
            fees[str(kind)] = float(fee)
    return Price(
        input_per_mtok,
        output_per_mtok,
        cached_input_per_mtok,
        cache_write_per_mtok,
        cache_write_1h_per_mtok,
        tiers,
        long,
        fees,
    )


def register_prices(prices: Mapping[str, Mapping[str, Any] | Price]) -> None:
    """Register several prices: ``{"gpt-4o": {"input_per_mtok": 2.5, "output_per_mtok": 10}}``.

    Args:
        prices: Model name to :func:`register_price` keyword arguments (or a :class:`Price`).
    """
    for model, spec in prices.items():
        if isinstance(spec, Price):
            register_price(model, **{f.name: getattr(spec, f.name) for f in fields(spec)})
        else:
            register_price(model, **dict(spec))


def _valid(value: Any) -> bool:
    """A finite number >= 0 (a negative or non-finite rate would give a cost the schema rejects)."""
    return (
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    )


def _check_rates(prefix: str, **rates: Any) -> None:
    for name, rate in rates.items():
        required = name in ("input_per_mtok", "output_per_mtok")
        if (rate is not None or required) and not _valid(rate):
            raise ValueError(f"register_price: {prefix}{name} must be a finite number >= 0, got {rate!r}")


def _long_context(value: LongContextPrice | Mapping[str, Any]) -> LongContextPrice:
    if isinstance(value, Mapping):
        unknown = set(value) - {f.name for f in fields(LongContextPrice)}
        if unknown:
            raise ValueError(f"register_price: long_context has unknown keys {sorted(unknown)}")
        if not _valid(value.get("threshold_tokens")):
            raise ValueError("register_price: long_context.threshold_tokens must be a number >= 0")
        rates = {k: v for k, v in value.items() if k != "threshold_tokens"}
        rates.setdefault("input_per_mtok", None)
        rates.setdefault("output_per_mtok", None)
        _check_rates("long_context.", **rates)
        value = LongContextPrice(**value)
    if not isinstance(value, LongContextPrice):
        raise ValueError("register_price: long_context must be a LongContextPrice or a mapping")
    if not _valid(value.threshold_tokens):
        raise ValueError("register_price: long_context.threshold_tokens must be a number >= 0")
    rates = asdict(value)
    rates.pop("threshold_tokens")
    _check_rates("long_context.", **rates)
    return value


def clear_prices() -> None:
    """Remove every registered price (the Azure deployment mapping stays)."""
    with _lock:
        _PRICES.clear()


# Equivalent provider labels share prices; Gemini API and Vertex AI remain separate services.
_SAME_SERVICE = {"google": "gcp.gemini", "google.vertex": "gcp.vertex_ai"}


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


def _set_default_prices(entries: Sequence[object] | None = None) -> None:
    with _lock:
        global _default_entries, _default_table
        _default_entries = entries
        _default_table = None


_PRICE_FIELDS = frozenset(field.name for field in fields(Price))
_CONTEXT_FIELDS = frozenset(field.name for field in fields(LongContextPrice))
_TOKEN_RATE_FIELDS = _CONTEXT_FIELDS - {"threshold_tokens"}
_VARIANT_TAG = re.compile(r":[a-z]")


def _default_prices() -> dict[str, dict[tuple[str | None, str], Price]]:
    global _default_table
    if _default_table is None:
        entries = _default_entries
        if entries is None:
            try:
                resource = files(__package__).joinpath("model-prices-v1.json")
                entries = json.loads(resource.read_bytes())["prices"]
                if not isinstance(entries, list):
                    raise ValueError("expected a list of model prices")
            except (ImportError, KeyError, OSError, TypeError, ValueError) as exc:
                _default_table = {}
                logger.warning("Could not load bundled model prices: %s", exc)
                return _default_table
        table: dict[str, dict[tuple[str | None, str], Price]] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            provider, model = entry.get("provider"), entry.get("model")
            if not (isinstance(provider, str) and provider and isinstance(model, str) and model):
                continue
            rates = {key: entry[key] for key in _PRICE_FIELDS if key in entry}
            if any(rates[key] is None for key in _TOKEN_RATE_FIELDS & rates.keys()):
                continue
            if "long_context" in rates:
                long = rates["long_context"]
                if not isinstance(long, Mapping) or any(
                    long[key] is None for key in _TOKEN_RATE_FIELDS & long.keys()
                ):
                    continue
                rates["long_context"] = {key: long[key] for key in _CONTEXT_FIELDS if key in long}
            try:
                price = _build_price(**rates)
            except (TypeError, ValueError, OverflowError):
                continue
            provider = provider.lower()
            table.setdefault(_service(provider), {})[provider, model.lower()] = price
        _default_table = table
    return _default_table


def _best_price(
    prices: Mapping[tuple[str | None, str], Price],
    provider: str,
    models: list[str],
    *,
    default: bool = False,
) -> Price | None:
    best: tuple[int, int, int] | None = None
    result: Price | None = None
    for position, candidate in enumerate(models):
        tagged = default and _VARIANT_TAG.search(candidate) is not None
        for (key_provider, key_model), price in prices.items():
            rank = _provider_rank(key_provider, provider)
            if rank is None:
                continue
            score = (len(key_model), rank, 0 if default else -position)
            if (best is None or score > best) and (
                candidate == key_model
                or (
                    not tagged
                    and candidate.startswith(key_model)
                    and _VERSION_SUFFIX.fullmatch(candidate[len(key_model) :])
                )
            ):
                best, result = score, price
    return result


def _lookup_price(
    provider: str | None, model: str | None, *, registered_only: bool = False
) -> tuple[Price, PriceSource] | None:
    from ._core import _config

    if not model:
        return None
    model = model.lower()
    provider = (provider or "").lower()
    with _lock:
        models = _model_candidates(provider, model)
        registered = _best_price(_PRICES, provider, models)
        if registered is not None:
            return registered, "registered"
        if registered_only or not _config.default_prices:
            return None
        bucket = _default_prices().get(_service(provider))
        default = _best_price(bucket, provider, models, default=True) if bucket else None
        return (default, "default") if default is not None else None


def lookup_price(provider: str | None, model: str | None) -> Price | None:
    """Find the matching registered price, else the matching default list price if enabled."""
    found = _lookup_price(provider, model)
    return found[0] if found is not None else None


def estimate_cost(
    provider: str | None,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    *,
    service_tier: str | None = None,
    server_tool_calls: Mapping[str, int] | None = None,
) -> float | None:
    """Cost in USD from a registered price or, if enabled, a default price; ``None`` when unpriced.

    ``input_tokens`` includes cached and cache-write tokens; ``cache_write_1h_tokens`` are the one-hour
    part of ``cache_write_tokens``. Applies the price's long-context rates, the ``service_tier``'s
    multiplier and, when every kind used has a fee, the ``server_tool_calls`` fees (``{"web_search": 2}``).
    """
    priced = price_call(
        provider,
        model,
        input_tokens,
        output_tokens,
        cached_input_tokens,
        cache_write_tokens,
        cache_write_1h_tokens,
        service_tier=service_tier,
        server_tool_calls=server_tool_calls,
    )
    return None if priced is None else priced[0]


def price_call(
    provider: str | None,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    *,
    service_tier: str | None = None,
    server_tool_calls: Mapping[str, int] | None = None,
    registered_only: bool = False,
) -> tuple[float, float | None, PriceSource] | None:
    """``(cost, server-tool fees, source)`` of a call; ``None`` for an unpriced model.

    The fees are ``None`` when it made no server-tool call or one of a kind without a fee.
    """
    found = _lookup_price(provider, model, registered_only=registered_only)
    if found is None:
        return None
    price, source = found
    long = price.long_context
    rates: Price | LongContextPrice = (
        long if long is not None and input_tokens > long.threshold_tokens else price
    )
    uncached = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
    cached_rate = rates.input_per_mtok if rates.cached_input_per_mtok is None else rates.cached_input_per_mtok
    write_rate = rates.input_per_mtok if rates.cache_write_per_mtok is None else rates.cache_write_per_mtok
    write_1h_rate = write_rate if rates.cache_write_1h_per_mtok is None else rates.cache_write_1h_per_mtok
    write_1h = min(cache_write_1h_tokens, cache_write_tokens)
    tokens = (
        uncached * rates.input_per_mtok
        + cached_input_tokens * cached_rate
        + (cache_write_tokens - write_1h) * write_rate
        + write_1h * write_1h_rate
        + output_tokens * rates.output_per_mtok
    ) / 1_000_000
    multiplier = (price.tier_multipliers or {}).get(service_tier or "", 1.0)
    used = {kind: n for kind, n in (server_tool_calls or {}).items() if n > 0}
    fees_by_kind = price.server_tool_per_call or {}
    fees: float | None = None
    if used and all(kind in fees_by_kind for kind in used):
        fees = round_cost(sum(n * fees_by_kind[kind] for kind, n in used.items()))
    return round_cost(tokens * multiplier + (fees or 0.0)), fees, source


@dataclass(frozen=True)
class CreditCall:
    """A successful call passed to configure(credits=...), after USD pricing."""

    provider: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    cached_input_tokens: int
    cache_write_tokens: int
    service_tier: str | None
    cost_usd: float | None
    call_count: int
    agent_name: str | None
    call_purpose: str | None
    fallback_used: bool | None
    byok: bool | None
    cost_source: CostSource | None = None


CreditsFn = Callable[[CreditCall], float | None]


def credits_of(value: Any) -> float | None:
    """Return a finite nonnegative credit amount, preserving explicit zero."""
    return float(value) if _valid(value) else None
