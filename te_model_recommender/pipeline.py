"""LLM-driven recommendation pipeline.

Two calls to the user's own OpenAI-compatible LLM do the reasoning:

1. **Intent extraction** — turn the prompt into a structured intent
   (output modality, task, constraints, preferences, summary).
2. **Ranking** — send the prompt, the intent and compact capability cards of
   every candidate model in the chosen output modality; the LLM returns
   ``recommendations: [{slug, score, reason}]``.

The code only does structural validation and anti-hallucination checks:
unknown slugs are dropped, duplicates merged, scores clamped and rounded,
ties broken by slug, results truncated to ``top_k``, and display fields
(display_name, vendor, output_modalities) are filled from the catalog rather
than trusted from the LLM.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import __version__
from . import catalog as cat
from .cards import build_cards, candidate_models
from .llm_client import ChatClient, LLMError, chat_json
from .prompts import OUTPUT_MODALITIES, build_intent_messages, build_ranking_messages

INTENT_TEMPERATURE = 0.0
RANKING_TEMPERATURE = 0.2

# Keys of the intent object.  Unknown keys returned by the LLM are kept under
# ``extra`` so the output contract stays stable.
_INTENT_KEYS = (
    "output_modality",
    "task",
    "constraints",
    "preferences",
    "summary",
)

_DEFAULT_CONSTRAINTS: Dict[str, Any] = {
    "duration_seconds": None,
    "resolution": None,
    "aspect_ratio": None,
    "output_format": None,
    "input_media": [],
    "needs_audio": False,
    "needs_audio_reference": False,
    "long_context": False,
    "long_context_tokens": None,
    "language": None,
    "other": [],
}

_DEFAULT_PREFERENCES: Dict[str, Any] = {
    "cost": None,
    "speed": None,
    "quality": None,
    "explicit_models": [],
    "notes": None,
}


class PipelineError(RuntimeError):
    """Raised when the LLM pipeline cannot produce a usable result."""


# ---------------------------------------------------------------------------
# Stage 1: intent
# ---------------------------------------------------------------------------


def allowed_modalities(catalog: Optional["cat.Catalog"] = None) -> Tuple[str, ...]:
    """Output modalities accepted for an intent.

    Always includes the static known set; when a catalog is given, every
    output modality present in the snapshot is accepted too (so new catalog
    modalities such as ``file`` work without a code change).
    """
    allowed = list(OUTPUT_MODALITIES)
    if catalog is not None:
        for modality in catalog.output_modalities():
            if modality not in allowed:
                allowed.append(modality)
    return tuple(allowed)


def normalize_intent(raw: Any, allowed_modalities: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Normalize the LLM's intent object into the stable output shape."""
    if not isinstance(raw, dict):
        raise PipelineError("LLM intent response is not a JSON object")
    modality = str(raw.get("output_modality") or "").strip().lower()
    allowed = tuple(allowed_modalities) if allowed_modalities is not None else OUTPUT_MODALITIES
    if modality not in allowed:
        raise PipelineError(
            "LLM intent response has an invalid output_modality: %r" % raw.get("output_modality")
        )
    constraints_raw = raw.get("constraints") if isinstance(raw.get("constraints"), dict) else {}
    constraints = dict(_DEFAULT_CONSTRAINTS)
    for key in _DEFAULT_CONSTRAINTS:
        if key in constraints_raw:
            constraints[key] = constraints_raw[key]
    # tolerate alternate spellings from the LLM
    if constraints.get("duration_seconds") is None and constraints_raw.get("duration") is not None:
        constraints["duration_seconds"] = constraints_raw.get("duration")
    if not isinstance(constraints.get("input_media"), list):
        constraints["input_media"] = [constraints["input_media"]] if constraints.get("input_media") else []
    if not isinstance(constraints.get("other"), list):
        constraints["other"] = [constraints["other"]] if constraints.get("other") else []
    if isinstance(constraints.get("needs_audio"), str):
        constraints["needs_audio"] = constraints["needs_audio"].strip().lower() in ("true", "yes", "1", "required")
    if isinstance(constraints.get("long_context"), str):
        constraints["long_context"] = constraints["long_context"].strip().lower() in ("true", "yes", "1")
    extra_constraints = {k: v for k, v in constraints_raw.items()
                         if k not in _DEFAULT_CONSTRAINTS and k not in ("duration",)}
    if extra_constraints:
        constraints["other"] = list(constraints["other"]) + [
            "%s=%s" % (k, v) for k, v in sorted(extra_constraints.items())
        ]

    preferences_raw = raw.get("preferences") if isinstance(raw.get("preferences"), dict) else {}
    preferences = dict(_DEFAULT_PREFERENCES)
    for key in _DEFAULT_PREFERENCES:
        if key in preferences_raw:
            preferences[key] = preferences_raw[key]
    if not isinstance(preferences.get("explicit_models"), list):
        preferences["explicit_models"] = (
            [preferences["explicit_models"]] if preferences.get("explicit_models") else []
        )

    intent: Dict[str, Any] = {
        "output_modality": modality,
        "task": str(raw.get("task") or "general"),
        "constraints": constraints,
        "preferences": preferences,
        "summary": str(raw.get("summary") or ""),
    }
    extra = {k: v for k, v in raw.items() if k not in _INTENT_KEYS}
    if extra:
        intent["extra"] = extra
    return intent


def extract_intent(client: ChatClient, prompt: str,
                   modalities: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Stage 1: ask the LLM for the structured intent.

    ``modalities`` is the allowed output modality set (the catalog passes its
    actual modalities); when omitted the static ``OUTPUT_MODALITIES`` is used.
    """
    allowed = tuple(modalities) if modalities is not None else OUTPUT_MODALITIES
    messages = build_intent_messages(prompt, modalities=allowed)
    raw = chat_json(client, messages, temperature=INTENT_TEMPERATURE, retries=1)
    try:
        return normalize_intent(raw, allowed)
    except PipelineError:
        # one retry for a structurally unusable intent
        raw = chat_json(client, messages, temperature=INTENT_TEMPERATURE, retries=1)
        return normalize_intent(raw, allowed)


# ---------------------------------------------------------------------------
# Stage 2: ranking
# ---------------------------------------------------------------------------


def _parse_score(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        score = float(value)
    else:
        try:
            score = float(str(value).strip())
        except (TypeError, ValueError):
            return None
    if score != score:  # NaN
        return None
    return max(0.0, min(10.0, score))


def reconcile_recommendations(
    raw: Any,
    candidates: List[Dict[str, Any]],
    top_k: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate LLM recommendations against the candidate catalog.

    Returns ``(recommendations, meta)`` where recommendations carry catalog
    facts (display_name, vendor, output_modalities) and normalized scores.
    """
    meta: Dict[str, Any] = {
        "dropped_unknown_slugs": [],
        "duplicates_merged": 0,
        "invalid_entries": 0,
        "missing_scores": 0,
    }
    if isinstance(raw, dict):
        items = raw.get("recommendations")
    elif isinstance(raw, list):
        items = raw
    else:
        items = None
    if not isinstance(items, list):
        raise PipelineError("LLM ranking response has no 'recommendations' list")

    by_slug = {m["slug"]: m for m in candidates}
    merged: Dict[str, Dict[str, Any]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            meta["invalid_entries"] += 1
            continue
        slug = str(entry.get("slug") or "").strip()
        if not slug or slug not in by_slug:
            if slug:
                meta["dropped_unknown_slugs"].append(slug)
            else:
                meta["invalid_entries"] += 1
            continue
        score = _parse_score(entry.get("score"))
        if score is None:
            meta["missing_scores"] += 1
            score = 0.0
        reason = str(entry.get("reason") or "").strip()
        if slug in merged:
            meta["duplicates_merged"] += 1
            existing = merged[slug]
            # keep the better score; keep the longer (more informative) reason
            if score > existing["score"]:
                existing["score"] = score
            if len(reason) > len(existing["reason"]):
                existing["reason"] = reason
        else:
            merged[slug] = {"slug": slug, "score": score, "reason": reason}

    # de-duplicate the reported unknown slugs while keeping order
    seen = set()
    meta["dropped_unknown_slugs"] = [
        s for s in meta["dropped_unknown_slugs"] if not (s in seen or seen.add(s))
    ]

    ordered = sorted(merged.values(), key=lambda r: (-r["score"], r["slug"]))[:top_k]
    recommendations: List[Dict[str, Any]] = []
    for rank, item in enumerate(ordered, 1):
        model = by_slug[item["slug"]]
        recommendations.append({
            "rank": rank,
            "slug": model["slug"],
            "display_name": model.get("display_name") or model["slug"],
            "vendor": (model.get("vendor") or {}).get("name") or (model.get("vendor") or {}).get("slug") or "",
            "output_modalities": list(model.get("output_modalities") or []),
            "score": round(item["score"], 2),
            "reason": item["reason"],
        })
    return recommendations, meta


def rank_candidates(
    client: ChatClient,
    prompt: str,
    intent: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    top_k: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stage 2: ask the LLM to score and order the candidates."""
    if not candidates:
        return [], {"dropped_unknown_slugs": [], "duplicates_merged": 0,
                    "invalid_entries": 0, "missing_scores": 0}
    cards = build_cards(candidates)
    messages = build_ranking_messages(prompt, intent, cards, top_k)
    last_error: Optional[Exception] = None
    for attempt in range(2):
        raw = chat_json(client, messages, temperature=RANKING_TEMPERATURE, retries=1)
        try:
            recommendations, meta = reconcile_recommendations(raw, candidates, top_k)
        except PipelineError as exc:
            last_error = exc
            continue
        if recommendations:
            return recommendations, meta
        last_error = PipelineError(
            "LLM returned no usable recommendations (all entries dropped as unknown slugs or invalid)"
        )
    raise PipelineError(str(last_error) if last_error else "LLM ranking failed")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def recommend_llm(
    prompt: str,
    catalog: "cat.Catalog",
    client: ChatClient,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run the two-stage LLM pipeline and return the public result dict."""
    top_k = max(1, min(10, int(top_k)))
    modalities = allowed_modalities(catalog)
    intent = extract_intent(client, prompt, modalities=modalities)
    modality = intent["output_modality"]
    candidates = candidate_models(catalog, modality)
    candidates_fallback = False
    if not candidates:
        # The catalog snapshot has no model for that domain (should not happen
        # with a complete snapshot): try text, then all models.
        candidates = candidate_models(catalog, "text") or list(catalog.models)
        candidates_fallback = True

    recommendations, meta = rank_candidates(client, prompt, intent, candidates, top_k)

    notes: List[str] = []
    if meta.get("dropped_unknown_slugs"):
        notes.append("ignored unknown slugs: %s" % ", ".join(meta["dropped_unknown_slugs"]))
    if candidates_fallback:
        notes.append("no model in the requested modality; fell back to %s candidates" % (
            candidates[0].get("output_modalities", ["?"])[0] if candidates else "text"))

    return {
        "prompt": prompt,
        "intent": intent,
        "catalog_size": len(catalog),
        "recommendations": recommendations,
        "llm": dict(client.config.public_dict(), pipeline="two-stage"),
        "validation": meta,
        "notes": notes,
    }
