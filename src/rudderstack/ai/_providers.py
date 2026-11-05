"""Provider aliases, router vendors and routed models, shared with the Node.js SDK.

The alias table equals ``spec/fixtures/providers-v0.1.json`` (a test keeps them equal). It holds aliases
only: a label already sent as a provider (``mistral``, ``aws.bedrock``, ``gcp.gemini``...) is never renamed,
and an unknown label is returned unchanged.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ._pricing import _BEDROCK_PROFILE_PREFIXES, _VERSION_SUFFIX


def canonical_model(model: str | None) -> str | None:
    """Claude family ID for events; keep other providers' model names unchanged."""
    if model is None:
        return None
    value = model.rsplit("/", 1)[-1]
    while True:
        previous = value
        for prefix in _BEDROCK_PROFILE_PREFIXES:
            if value.lower().startswith(prefix):
                value = value[len(prefix) :]
                break
        value = re.sub(r"^anthropic\.", "", value, flags=re.IGNORECASE)
        value = re.sub(r"(?:-v[0-9]+:[0-9]+|:[0-9]+)$", "", value, flags=re.IGNORECASE)
        value = re.sub(r"@[0-9a-z._-]+$", "", value, flags=re.IGNORECASE)
        value = re.sub(r"-[0-9]{8}$", "", value)
        if value == previous:
            return value.lower() if "claude" in value.lower() else model


PROVIDER_ALIASES: dict[str, str] = {
    "amazon_bedrock": "aws.bedrock",
    "amazon-bedrock": "aws.bedrock",
    "bedrock": "aws.bedrock",
    "anthropicaws": "aws.bedrock",
    "google_vertexai": "gcp.vertex_ai",
    "google.vertex": "gcp.vertex_ai",
    "vertex": "gcp.vertex_ai",
    "vertex_ai": "gcp.vertex_ai",
    "anthropicgooglecloud": "gcp.vertex_ai",
    "google_genai": "gcp.gemini",
    "google.generative-ai": "gcp.gemini",
    "gemini": "gcp.gemini",
    "azure": "azure.ai.openai",
    "azure_openai": "azure.ai.openai",
    "foundry": "azure.ai.inference",
    "firstparty": "anthropic",
    "mistralai": "mistral",
    "litellm_proxy": "litellm",
}
ROUTERS = frozenset({"openrouter", "litellm", "gateway"})


def normalize_provider(label: str | None) -> str | None:
    """A provider alias's canonical name; any other label unchanged."""
    if not label:
        return label
    return PROVIDER_ALIASES.get(label.strip().lower(), label)


def router_vendor(provider: str | None, model: str | None) -> str | None:
    """A router's call is reported under the vendor of its vendor-prefixed model (``openai/gpt-4o``)."""
    if not provider or not model or "/" not in model or provider.strip().lower() not in ROUTERS:
        return provider
    vendor = model.split("/", 1)[0]
    return normalize_provider(vendor) if vendor else provider


def _same(name: str, base: str) -> bool:
    return name.startswith(base) and _VERSION_SUFFIX.match(name[len(base) :]) is not None


# Bedrock's ``[region.]anthropic.`` prefix and ``-v1:0`` suffix, and Vertex's ``@<date>``, name the same
# model Anthropic serves as ``claude-…-<date>``.
_BEDROCK_ANTHROPIC = re.compile(r"^(?:[a-z-]+\.)?anthropic\.(claude-.*?)(?:-v[0-9]+:[0-9]+)?$")
_VERTEX_ANTHROPIC = re.compile(r"^(claude-.*)@([0-9]{8})$")


def _bare_model(model: str) -> str:
    name = _BEDROCK_ANTHROPIC.sub(r"\1", model.rsplit("/", 1)[-1].lower())
    return _VERTEX_ANTHROPIC.sub(r"\1-\2", name)


def routed_model(requested: str | None, served: str | None) -> str | None:
    """``requested`` when a router or fallback served another model, else ``None``.

    The same model, with or without a vendor prefix, as a Bedrock or Vertex ID, or a dated version of it
    is not a routing choice.
    """
    if not requested or not served:
        return None
    a = _bare_model(requested)
    b = _bare_model(served)
    return None if _same(b, a) or _same(a, b) else requested


def reported_cost(value: Any) -> float | None:
    """A provider or gateway's own cost, or ``None``.

    A finite number >= 0, or a decimal string of one: ``str(float)``, scientific notation too, as LiteLLM's
    ``x-litellm-response-cost``.
    """
    if isinstance(value, str):
        text = value.strip()
        if not text or "_" in text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def normalize_service_tier(provider: str | None, tier: Any) -> str | None:
    """A provider-reported service tier as a spec ``service_tier``; ``None`` when none was reported.

    ``default``/``auto`` are ``standard``; ``priority`` is ``fast`` (a premium, faster tier) except at
    Anthropic, where Priority Tier is committed capacity (``other``); ``scale`` (reserved capacity) and
    anything unknown are ``other``.
    """
    if not isinstance(tier, str) or not tier.strip():
        return None
    value = tier.strip().lower()
    if value in ("batch", "flex", "standard", "fast", "other"):
        return value
    if value in ("default", "auto", "standard_only"):
        return "standard"
    if value == "priority":
        return "other" if (normalize_provider(provider) or "").lower() == "anthropic" else "fast"
    return "other"


# Gemini ``finishReason`` values (Gemini API and Vertex AI) in Chat Completions' terms.
_GEMINI_FINISH_REASONS = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    **dict.fromkeys(
        (
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "IMAGE_SAFETY",
            "IMAGE_PROHIBITED_CONTENT",
            "IMAGE_RECITATION",
        ),
        "content_filter",
    ),
}


def gemini_finish_reason(raw: str | None) -> str | None:
    """A Gemini ``finishReason`` as a spec ``finish_reason``; unknown values pass through."""
    return _GEMINI_FINISH_REASONS.get(raw, raw) if raw is not None else None
