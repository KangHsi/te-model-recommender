"""Compact capability cards for LLM candidate ranking.

A card is derived purely from the catalog snapshot (``data/catalog.json``);
it never contains synthetic or guessed facts.  The ranking prompt sends one
card per model that belongs to the requested output modality, so every model
in the catalog can take part in the candidate pool.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import catalog as cat

# Limit how many values are shown for very long ``allowed`` lists so a card
# stays small while still describing the supported range.
_MAX_ALLOWED_VALUES = 24
_TEXT_SNIPPET = 320


def _shorten(text: Any, limit: int = _TEXT_SNIPPET) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    return s[: limit - 1].rstrip() + "…"


def _pricing_summary(model: Dict[str, Any]) -> str:
    """Human-readable price summary built from ``providers[].pricing_detail``."""
    providers = model.get("providers") or []
    if not providers:
        return "unknown"
    parts: List[str] = []
    for p in providers[:3]:
        mode = p.get("pricing_mode") or "unknown"
        detail = p.get("pricing_detail") or {}
        label = p.get("display_name") or p.get("slug") or "provider"
        if mode == "per_million_tokens":
            prompt = detail.get("prompt_per_1m")
            completion = detail.get("completion_per_1m")
            if prompt is not None:
                parts.append("%s: $%s input / $%s output per 1M tokens" % (
                    label, prompt, completion if completion is not None else "?"))
                continue
        if mode == "rate_card":
            unit = detail.get("unit") or ""
            rates = detail.get("rates_usd") or {}
            default = rates.get("default")
            if default is not None:
                parts.append("%s: $%s per %s" % (label, default, unit or "unit"))
                continue
        if mode == "token_media":
            out_img = detail.get("output_image_per_1m")
            if out_img is not None:
                parts.append("%s: $%s per 1M output image tokens" % (label, out_img))
                continue
        parts.append("%s: %s pricing" % (label, mode))
    if len(providers) > 3:
        parts.append("+%d more provider(s)" % (len(providers) - 3))
    return "; ".join(parts)


def _format_param(p: Dict[str, Any]) -> Optional[str]:
    name = p.get("name")
    if not name:
        return None
    bits: List[str] = [str(name)]
    allowed = p.get("allowed")
    if allowed is not None:
        values = [str(a) for a in allowed]
        if len(values) > _MAX_ALLOWED_VALUES:
            shown = values[:_MAX_ALLOWED_VALUES // 2] + ["…"] + values[-_MAX_ALLOWED_VALUES // 2:]
        else:
            shown = values
        bits.append("=" + "[%s]" % ", ".join(shown))
    if p.get("min") is not None or p.get("max") is not None:
        bits.append("range(%s..%s)" % (p.get("min", "?"), p.get("max", "?")))
    elif p.get("min_cnt") is not None or p.get("max_cnt") is not None:
        bits.append("count(%s..%s)" % (p.get("min_cnt", "?"), p.get("max_cnt", "?")))
    if p.get("default") is not None:
        bits.append("default=%s" % p.get("default"))
    if p.get("is_media"):
        bits.append("media")
    if p.get("required"):
        bits.append("required")
    return " ".join(bits)


def _ops_summary(model: Dict[str, Any]) -> Dict[str, Any]:
    """Per-op summary: parameter specs plus output types and constraints count."""
    ops = cat.model_ops(model)
    out: Dict[str, Any] = {}
    for op_name, spec in ops.items():
        params = []
        for p in spec.get("params") or []:
            formatted = _format_param(p)
            if formatted:
                params.append(formatted)
        entry: Dict[str, Any] = {
            "outputs": [o.get("name") for o in (spec.get("output") or []) if o.get("name")],
            "params": params,
        }
        constraints = spec.get("constraints") or []
        if constraints:
            entry["constraint_count"] = len(constraints)
        out[op_name] = entry
    return out


def build_card(model: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact, factual capability card for one model."""
    ops = cat.model_ops(model)
    # Newer models may have ``summary``/``description`` as null; the card keeps
    # the keys present and empty rather than failing.
    summary = _shorten(model.get("summary") or "")
    description = _shorten(model.get("description") or "")
    card: Dict[str, Any] = {
        "slug": model.get("slug"),
        "display_name": model.get("display_name") or model.get("slug"),
        "vendor": (model.get("vendor") or {}).get("name") or (model.get("vendor") or {}).get("slug") or "",
        "input_modalities": list(model.get("input_modalities") or []),
        "output_modalities": list(model.get("output_modalities") or []),
        "summary": summary,
        "description": description,
        "released_at": model.get("released_at"),
        "provider_count": model.get("provider_count") or len(model.get("providers") or []),
        "pricing": _pricing_summary(model),
    }
    if not summary and not description:
        outputs = "/".join(str(m) for m in (model.get("output_modalities") or []))
        # factual fallback so the ranking LLM still knows what the model does
        card["capabilities"] = [
            "model entry has no written summary; output modality: %s" % (outputs or "unspecified")
        ]
    for key in ("context_length", "max_output_tokens", "supports_tool_calling",
                "supports_reasoning", "supports_streaming", "recommended_coding_agents",
                "supported_protocols"):
        if model.get(key) is not None:
            card[key] = model[key]
    if ops:
        card["ops"] = _ops_summary(model)
    return card


def build_cards(models: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build cards for a list of catalog models (stable order: slug)."""
    return [build_card(m) for m in sorted(models, key=lambda x: x.get("slug") or "")]


def candidate_models(catalog: "cat.Catalog", output_modality: str) -> List[Dict[str, Any]]:
    """All models whose ``output_modalities`` contains ``output_modality``."""
    return list(catalog.models_by_output(output_modality))
