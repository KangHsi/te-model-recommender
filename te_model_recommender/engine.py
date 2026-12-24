"""Recommendation engine: hard filtering, deterministic scoring, diversity."""

from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional, Tuple

from . import catalog as cat
from .intent import Intent, parse_intent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _log_scale(value: Optional[float], lo: float, hi: float) -> float:
    """Map value in [lo, hi] to 0..1 on a log scale; missing -> 0.5 neutral."""
    import math

    if value is None or value <= 0:
        return 0.5
    if value <= lo:
        return 0.0
    if value >= hi:
        return 1.0
    return _clamp((math.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo)))


def _recency_score(released_at: Optional[str], now: Optional[datetime.date] = None) -> float:
    if not released_at:
        return 0.25
    try:
        d = datetime.date.fromisoformat(str(released_at)[:10])
    except ValueError:
        return 0.25
    now = now or datetime.date.today()
    age_days = (now - d).days
    if age_days <= 30:
        return 1.0
    if age_days <= 180:
        return 0.8
    if age_days <= 365:
        return 0.6
    if age_days <= 730:
        return 0.4
    return 0.2


def _price_rank(model: Dict[str, Any]) -> float:
    """0..1 score where 1 = cheapest in its output domain (computed lazily)."""
    return 0.5


def _pricing_band(model: Dict[str, Any]) -> str:
    """Coarse price band from catalog metadata: budget | standard | premium | unknown."""
    price = cat.token_price(model)
    if price is not None:
        if price < 0.5:
            return "budget"
        if price < 3.0:
            return "standard"
        return "premium"
    # non-token priced: look at pricing_mode and provider slug hints
    modes = {p.get("pricing_mode") for p in model.get("providers") or []}
    if "formula" in modes:
        name = model.get("slug", "").lower()
        if "mini" in name or "fast" in name or "eco" in name or "turbo" in name:
            return "budget"
        return "standard"
    if "rate_card" in modes:
        d = ((model.get("providers") or [{}])[0]).get("pricing_detail") or {}
        rates = d.get("rates_usd") or {}
        try:
            r = float(rates.get("default"))
        except (TypeError, ValueError):
            return "standard"
        if d.get("unit") == "1k_chars":
            return "budget" if r <= 0.06 else "standard"
        return "standard"
    return "standard"


# ---------------------------------------------------------------------------
# Hard filter
# ---------------------------------------------------------------------------


# Op fallback chains per task, best-first.  Every fallback after the first
# entry is recorded as a relaxation note.
VIDEO_OP_CHAINS = {
    "first_last_frame": ["first_last_frame", "image2video", "reference2video", "text2video"],
    "image2video": ["image2video", "first_last_frame", "reference2video", "text2video"],
    "reference2video": ["reference2video", "image2video", "first_last_frame", "text2video"],
    "videoedit": ["videoedit", "reference2video", "image2video", "text2video"],
    "videoextend": ["videoextend", "reference2video", "image2video", "text2video"],
    "text2video": ["text2video", "image2video", "reference2video"],
}
# Text2video and reference2video both "work" on video without editing, but a
# task that only asks for video generation is best served by text2video.
VIDEO_OP_LABELS = {
    "first_last_frame": "首尾帧", "image2video": "图生视频", "reference2video": "参考生视频",
    "videoedit": "视频编辑", "videoextend": "视频延长", "text2video": "文生视频",
}


def _op_constraint_result(intent: Intent, model: Dict[str, Any], ops: Dict[str, Any], op: str) -> List[str]:
    """Return a list of relaxation notes for using ``op``; empty means compliant."""
    out: List[str] = []
    in_media = set(intent.input_media)
    if intent.duration_seconds is not None and not cat.duration_supported(ops, op, float(intent.duration_seconds)):
        rng = cat.duration_range(ops, op)
        if rng:
            out.append("duration %ss not supported by op %s (range %g-%g)" % (
                intent.duration_seconds, op, rng[0], rng[1]))
        else:
            out.append("op %s has no duration parameter; duration %ss ignored" % (op, intent.duration_seconds))
    if intent.resolution is not None and not cat.resolution_supported(ops, op, intent.resolution):
        p = cat.op_param(ops, op, "resolution")
        if p is not None and p.get("allowed") is not None:
            out.append("resolution %s not supported by op %s (allowed %s)" % (
                intent.resolution, op, "/".join(str(a).upper() for a in p.get("allowed") or [])))
        else:
            mode = cat.op_param(ops, op, "mode")
            if mode is not None and mode.get("allowed"):
                out.append("resolution %s not supported by op %s (mode %s)" % (
                    intent.resolution, op, "/".join(str(a) for a in mode.get("allowed") or [])))
    if intent.aspect_ratio is not None and not cat.ratio_supported(ops, op, intent.aspect_ratio):
        out.append("aspect_ratio %s not supported by op %s" % (intent.aspect_ratio, op))
    if intent.needs_audio and intent.output_modality == "video":
        if not cat.op_supports_audio(ops, op):
            out.append("op %s has no audio option" % op)
    return out


def _filter_video(intent: Intent, model: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    """Pick the best op for the intent; returns (op, relaxation_notes) or (None, notes)."""
    ops = cat.model_ops(model)
    if not ops:
        return None, ["no video generation ops in metadata"]
    task = intent.task
    chain = VIDEO_OP_CHAINS.get(task, ["text2video"])

    task_op = chain[0]
    if task_op not in ops:
        # The explicit task is not supported by this model: it must not be
        # recommended for that task (e.g. a model without ``videoedit`` is not
        # a valid video editor).
        return None, ["%s not supported" % task_op]

    # The exact task op exists.  Validate the constraints against it: if it
    # violates them, the model still appears but is penalised by the caller
    # and the relaxation is reported.
    notes = _op_constraint_result(intent, model, ops, task_op)
    return task_op, notes


def _filter_image(intent: Intent, model: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    ops = cat.model_ops(model)
    if not ops:
        return None, ["no image ops in metadata"]
    task = intent.task
    # specialized image ops (super resolution, layer decomposition, ...)
    if task in ops and task not in ("image2image", "text2image"):
        return task, []
    if task == "image2image":
        if "image2image" not in ops:
            return None, ["image2image not supported"]
        return "image2image", _op_constraint_result(intent, model, ops, "image2image")
    # text2image (default): prefer text2image, fall back to image2image only
    # when the model genuinely has no text2image op.
    op = "text2image" if "text2image" in ops else ("image2image" if "image2image" in ops else None)
    if op is None:
        return None, ["no compatible image op"]
    notes = _op_constraint_result(intent, model, ops, op)
    if op != "text2image":
        notes = ["text2image not supported; using %s" % op] + notes
    return op, notes


def _filter_audio(intent: Intent, model: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    ops = cat.model_ops(model)
    if not ops:
        return None, ["no audio ops in metadata"]
    if intent.task == "voice_clone":
        if "voice_clone" in ops:
            return "voice_clone", []
        return None, ["voice_clone not supported"]
    if "text2speech" in ops:
        return "text2speech", []
    return None, ["text2speech not supported"]


def _filter_text(intent: Intent, model: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    relaxed: List[str] = []
    if intent.needs_vision_input and not cat.supports_modality_input(model, "image"):
        relaxed.append("model has no image input")
    if intent.needs_file_input and not cat.supports_modality_input(model, "file"):
        # not all models declare file; video/audio input is an acceptable proxy
        if not any(cat.supports_modality_input(model, m) for m in ("file", "video", "audio")):
            relaxed.append("model has no file/document input")
    if intent.needs_tool_calling and not model.get("supports_tool_calling"):
        # no model in this catalog lacks tool calling for text, but be safe
        relaxed.append("model does not declare tool calling")
    if intent.needs_reasoning and model.get("supports_reasoning") is False:
        relaxed.append("model does not declare reasoning")
    if intent.long_context and intent.long_context_tokens:
        ctx = model.get("context_length")
        if ctx is not None and ctx < intent.long_context_tokens:
            relaxed.append("context_length %s < requested %s" % (ctx, intent.long_context_tokens))
    return "chat", relaxed


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

WEIGHTS = {
    "text": {
        "capability": 0.44,
        "price": 0.15,
        "quality": 0.11,
        "provider": 0.05,
        "recency": 0.07,
        "mention": 0.18,
        "exact_op": 0.0,
    },
    "image": {
        "capability": 0.40,
        "price": 0.16,
        "quality": 0.09,
        "provider": 0.06,
        "recency": 0.07,
        "mention": 0.20,
        "exact_op": 0.02,
    },
    "video": {
        "capability": 0.34,
        "price": 0.12,
        "quality": 0.12,
        "provider": 0.06,
        "recency": 0.06,
        "mention": 0.22,
        "exact_op": 0.08,
    },
    "audio": {
        "capability": 0.38,
        "price": 0.16,
        "quality": 0.09,
        "provider": 0.06,
        "recency": 0.07,
        "mention": 0.20,
        "exact_op": 0.04,
    },
    "embedding": {
        "capability": 0.30,
        "price": 0.32,
        "quality": 0.05,
        "provider": 0.06,
        "recency": 0.00,
        "mention": 0.22,
        "exact_op": 0.05,
    },
}

# Domain-normalised price: computed per modality at recommend-time.
def _price_scores(candidates: List[Dict[str, Any]]) -> Dict[str, float]:
    """Return slug -> 0..1 cheapness score within a candidate pool."""
    priced = []
    for m in candidates:
        p = cat.token_price(m)
        if p is not None:
            priced.append((m["slug"], p))
    out: Dict[str, float] = {}
    if not priced:
        for m in candidates:
            out[m["slug"]] = 0.6
        return out
    prices = sorted(p for _, p in priced)
    lo, hi = prices[0], prices[-1]
    for slug, p in priced:
        if hi <= lo:
            out[slug] = 1.0
        else:
            import math
            # log scale cheapness
            v = (math.log(hi) - math.log(max(p, lo))) / (math.log(hi) - math.log(lo))
            out[slug] = _clamp(v)
    for m in candidates:
        out.setdefault(m["slug"], 0.6)
    return out


def _text_capability(intent: Intent, model: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    parts: Dict[str, float] = {}
    ctx = model.get("context_length")
    ctx_norm = _log_scale(ctx, 128_000, 1_000_000)
    has_vision = cat.supports_modality_input(model, "image")
    has_file = cat.supports_modality_input(model, "file")
    has_av = any(cat.supports_modality_input(model, m) for m in ("audio", "video"))
    tool = bool(model.get("supports_tool_calling"))
    reasoning = bool(model.get("supports_reasoning"))
    agents = len(model.get("recommended_coding_agents") or [])
    summary = " ".join([model.get("summary") or "", model.get("description") or ""]).lower()

    if intent.needs_vision_input:
        parts["vision_input"] = 1.0 if has_vision else 0.0
    if intent.needs_file_input:
        parts["file_input"] = 1.0 if has_file else (0.5 if has_av else 0.0)
    if intent.needs_tool_calling:
        parts["tool_calling"] = 1.0 if tool else 0.0
    if intent.needs_reasoning:
        parts["reasoning"] = 1.0 if reasoning else 0.0
    if intent.needs_coding:
        parts["coding"] = 1.0 if agents >= 3 else (0.6 if agents >= 1 else 0.2)
    if intent.long_context:
        parts["long_context"] = ctx_norm if ctx is not None else 0.0

    # Models that explicitly declare reasoning are preferred over ones that
    # merely mention the word; a missing flag is a soft signal, not a hard fail.
    if intent.needs_reasoning and not reasoning:
        parts["reasoning"] = 0.6 if "reasoning" in summary else 0.45

    if not parts:
        # generic chat: reward all-round capability a bit
        parts["general"] = 0.55 + 0.15 * (1 if tool else 0) + 0.15 * (1 if reasoning else 0) + 0.15 * ctx_norm
    # preference alignment (cost/speed/quality) contributes to capability too
    parts["preference"] = _pref_score(intent, model)
    # keyword relevance against the model's own summary/description (only
    # meaningful for generic prompts where no capability constraint is given)
    kw = _keyword_relevance(intent, model)
    if kw > 0:
        parts["relevance"] = kw
    return _clamp(sum(parts.values()) / max(1, len(parts))), parts


# Stop words / generic prompt words that must not drive keyword relevance.
_STOP = {
    "write", "writing", "help", "me", "a", "an", "the", "for", "with", "and", "to", "of", "in", "on",
    "please", "make", "create", "generate", "give", "some", "this", "that", "is", "are", "do", "can",
    "写", "帮我", "一下", "一个", "一段", "一些", "这个", "那个", "我的", "可以", "请", "给我", "生成",
    "做", "用", "要", "的", "了", "吗", "呢", "和", "与", "或", "是", "有", "很", "最", "想", "需要",
    "推荐", "模型", "回答", "问题", "内容", "文字", "文本", "英文", "中文", "怎么", "如何", "什么",
    "for", "about", "why", "what", "how", "best", "top", "good", "nice", "simple", "quick",
}


def _keyword_relevance(intent: Intent, model: Dict[str, Any]) -> float:
    """Fraction of distinctive prompt tokens that appear in the model's description."""
    tokens = getattr(intent, "_tokens", None)
    if not tokens:
        return 0.0
    text = " ".join([
        model.get("summary") or "", model.get("description") or "",
        model.get("display_name") or "", model.get("slug") or "",
    ]).lower()
    hits = sum(1 for tok in tokens if tok in text)
    return _clamp(hits / float(len(tokens))) if tokens else 0.0


def _op_param_score(ops: Dict[str, Any], op: str, param: str, wanted: Any, numeric: bool = False) -> float:
    """1.0 if op natively exposes the parameter; 0.5 if it exists but not matching; 0 if absent."""
    p = cat.op_param(ops, op, param)
    if p is None:
        return 0.0
    if wanted is None:
        return 1.0
    if p.get("allowed") is not None:
        if numeric:
            return 1.0 if any(abs(float(a) - float(wanted)) < 1e-6 for a in p["allowed"] if isinstance(a, (int, float))) else 0.5
        return 1.0 if any(str(a).lower() == str(wanted).lower() for a in p["allowed"]) else 0.5
    lo, hi = p.get("min"), p.get("max")
    if numeric and lo is not None and wanted < lo:
        return 0.5
    if numeric and hi is not None and wanted > hi:
        return 0.5
    return 1.0


def _video_capability(intent: Intent, model: Dict[str, Any], op: str) -> Tuple[float, Dict[str, float]]:
    ops = cat.model_ops(model)
    parts: Dict[str, float] = {}
    # preference alignment
    parts["preference"] = _pref_score(intent, model)
    if intent.duration_seconds is not None:
        parts["duration"] = _op_param_score(ops, op, "duration", float(intent.duration_seconds), numeric=True)
    if intent.resolution is not None:
        parts["resolution"] = _op_param_score(ops, op, "resolution", intent.resolution)
    if intent.aspect_ratio is not None:
        ratio_ok = cat.ratio_supported(ops, op, intent.aspect_ratio)
        parts["aspect_ratio"] = 1.0 if ratio_ok else 0.5
    if intent.needs_audio:
        parts["audio"] = 1.0 if cat.op_supports_audio(ops, op) else 0.0
    if intent.output_modality == "video":
        # richer modality coverage = more versatile
        inmods = model.get("input_modalities") or []
        parts["versatility"] = _clamp(len(inmods) / 4.0)
    return _clamp(sum(parts.values()) / max(1, len(parts))), parts


def _image_capability(intent: Intent, model: Dict[str, Any], op: str) -> Tuple[float, Dict[str, float]]:
    ops = cat.model_ops(model)
    parts: Dict[str, float] = {}
    parts["preference"] = _pref_score(intent, model)
    if intent.resolution is not None:
        parts["resolution"] = _op_param_score(ops, op, "resolution", intent.resolution)
    if intent.aspect_ratio is not None:
        parts["aspect_ratio"] = 1.0 if cat.ratio_supported(ops, op, intent.aspect_ratio) else 0.5
    # number of ops = editing versatility
    parts["op_breadth"] = _clamp(len(ops) / 6.0)
    return _clamp(sum(parts.values()) / max(1, len(parts))), parts


def _audio_capability(intent: Intent, model: Dict[str, Any], op: str) -> Tuple[float, Dict[str, float]]:
    parts: Dict[str, float] = {"preference": _pref_score(intent, model)}
    ops = cat.model_ops(model)
    if intent.task == "voice_clone":
        parts["voice_clone"] = 1.0 if "voice_clone" in ops else 0.0
    # language coverage from summary/description
    text = " ".join([model.get("summary") or "", model.get("description") or ""]).lower()
    if any(k in text for k in ("multilingual", "多语言", "languages", "language")):
        parts["languages"] = 1.0
    return _clamp(sum(parts.values()) / max(1, len(parts))), parts


def _embedding_capability(intent: Intent, model: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    parts = {"preference": _pref_score(intent, model)}
    return _clamp(sum(parts.values()) / max(1, len(parts))), parts


def _pref_score(intent: Intent, model: Dict[str, Any]) -> float:
    """How well the model's price/speed/quality priors match the prompt preferences."""
    band = _pricing_band(model)
    s = 0.5
    if intent.preference_cost:
        s += 0.35 if band == "budget" else (0.05 if band == "standard" else -0.25)
    if intent.preference_quality:
        s += 0.35 if band == "premium" else (0.05 if band == "standard" else -0.25)
    if intent.preference_speed:
        name = model.get("slug", "").lower()
        text = " ".join([model.get("summary") or "", model.get("description") or ""]).lower()
        if any(k in name for k in ("flash", "mini", "fast", "turbo", "haiku", "lite", "nano")) or any(
            k in text for k in ("fast", "low-latency", "latency", "rapid", "low latency", "quick", "efficient")
        ):
            s += 0.3
    return _clamp(s)


def _quality_score(intent: Intent, model: Dict[str, Any], band: str) -> float:
    """A quality prior built from metadata: price band, vendor position, summary wording."""
    s = {"premium": 0.9, "standard": 0.6, "budget": 0.35}.get(band, 0.5)
    text = " ".join([model.get("summary") or "", model.get("description") or ""]).lower()
    if any(k in text for k in ("flagship", "best", "top", "high-fidelity", "high fidelity", "production-grade", "professional", "state of the art", "cinematic")):
        s = min(1.0, s + 0.15)
    if intent.preference_quality:
        s = min(1.0, s + 0.1)
    if intent.preference_cost:
        s = max(0.0, s - 0.15)
    return _clamp(s)


def _provider_score(model: Dict[str, Any]) -> float:
    n = len(model.get("providers") or [])
    badges = cat.provider_badges(model)
    return _clamp(0.25 + 0.2 * (n - 1) + (0.1 if "AUTO_ROUTE" in badges else 0.0))


def _mention_score(intent: Intent, model: Dict[str, Any]) -> float:
    slug = model.get("slug")
    vendor = (model.get("vendor") or {}).get("slug")
    s = 0.0
    if slug in intent.mentioned_models:
        s += 1.0
    if vendor and vendor in intent.mentioned_vendors:
        s += 0.6
    return _clamp(s)


def _score_model(intent: Intent, model: Dict[str, Any], op: Optional[str], price_score: float) -> Tuple[float, Dict[str, float]]:
    modality = intent.output_modality
    w = WEIGHTS.get(modality, WEIGHTS["text"])
    band = _pricing_band(model)
    breakdown: Dict[str, float] = {}

    if modality == "text":
        cap, parts = _text_capability(intent, model)
    elif modality == "video":
        cap, parts = _video_capability(intent, model, op)
    elif modality == "image":
        cap, parts = _image_capability(intent, model, op)
    elif modality == "audio":
        cap, parts = _audio_capability(intent, model, op)
    else:
        cap, parts = _embedding_capability(intent, model)

    breakdown["capability"] = cap
    breakdown["price"] = price_score
    breakdown["quality"] = _quality_score(intent, model, band)
    breakdown["provider"] = _provider_score(model)
    breakdown["recency"] = _recency_score(model.get("released_at"))
    breakdown["mention"] = _mention_score(intent, model)
    exact = 0.0
    if modality == "video":
        task_op = {
            "first_last_frame": "first_last_frame",
            "image2video": "image2video",
            "reference2video": "reference2video",
            "videoedit": "videoedit",
            "videoextend": "videoextend",
            "text2video": "text2video",
        }.get(intent.task)
        exact = 1.0 if task_op and op == task_op else 0.0
    elif modality == "image":
        task_op = {"image2image": "image2image", "text2image": "text2image"}.get(intent.task)
        if task_op and op == task_op:
            exact = 1.0
        elif intent.task in cat.model_ops(model):
            exact = 1.0
    elif modality == "audio":
        exact = 1.0 if op == {"voice_clone": "voice_clone", "tts": "text2speech", "tts_expressive": "text2speech"}.get(intent.task, "text2speech") else 0.0
    elif modality == "embedding":
        exact = 1.0
    breakdown["exact_op"] = exact

    total = sum(w.get(k, 0.0) * v for k, v in breakdown.items())
    return _clamp(total), breakdown


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


def _candidate_models(catalog: "cat.Catalog", intent: Intent) -> List[Dict[str, Any]]:
    modality = intent.output_modality
    return catalog.models_by_output(modality)


def _filter_model(intent: Intent, model: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    modality = intent.output_modality
    if modality == "video":
        return _filter_video(intent, model)
    if modality == "image":
        return _filter_image(intent, model)
    if modality == "audio":
        return _filter_audio(intent, model)
    if modality == "embedding":
        return "embedding", []
    return _filter_text(intent, model)


def _op_candidates(intent: Intent, model: Dict[str, Any]) -> List[str]:
    """All ops of the model relevant as scoring alternatives, in priority order."""
    ops = list(cat.model_ops(model).keys())
    task = intent.task
    order: List[str] = []
    if intent.output_modality == "video":
        chain = VIDEO_OP_CHAINS.get(task, ["text2video"])
        order = chain + [o for o in ops if o not in chain]
    elif intent.output_modality == "image":
        mapping = {
            "image2image": ["image2image", "text2image"],
            "text2image": ["text2image", "image2image"],
        }
        base = mapping.get(task, ["text2image"])
        order = base + [o for o in ops if o not in base]
    elif intent.output_modality == "audio":
        order = ["text2speech", "voice_clone"]
    elif intent.output_modality == "embedding":
        order = []
    else:
        order = []
    return [o for o in order if o in ops] or ops[:1]


def _diversify(ranked: List[Dict[str, Any]], top_k: int, max_per_vendor: int = 3, intent: Optional[Intent] = None) -> List[Dict[str, Any]]:
    """Pick the top ``top_k`` from a score-sorted list, with a soft diversity rule.

    Rule: within the first ``max(3, top_k // 2)`` slots, at most
    ``max_per_vendor`` models from the same vendor (so the early results are
    not all from one vendor); the remaining slots follow strict score order so
    a model explicitly named by the user is never pushed out.
    """
    if len(ranked) <= top_k or top_k <= 1:
        return ranked[:top_k]
    early = max(3, top_k // 2)
    picked: List[Dict[str, Any]] = []
    vendor_counts: Dict[str, int] = {}
    deferred: List[Dict[str, Any]] = []
    for item in ranked:
        if len(picked) >= top_k:
            break
        vendor = (item["_model"].get("vendor") or {}).get("slug", "")
        mentioned = item["_model"].get("slug") in (intent.mentioned_models if intent else [])
        if len(picked) < early and vendor_counts.get(vendor, 0) >= max_per_vendor and not mentioned:
            deferred.append(item)
            continue
        picked.append(item)
        vendor_counts[vendor] = vendor_counts.get(vendor, 0) + 1
    for item in deferred:
        if len(picked) >= top_k:
            break
        picked.append(item)
    return picked[:top_k]


def recommend(
    prompt: str,
    catalog: "cat.Catalog",
    top_k: int = 3,
) -> Dict[str, Any]:
    """Recommend models for ``prompt`` from ``catalog``."""
    top_k = max(1, min(10, int(top_k)))
    intent = parse_intent(prompt, catalog)

    pool = _candidate_models(catalog, intent)
    if not pool:
        # fallback to text domain
        pool = catalog.models_by_output("text")

    # 1. hard filter
    filtered: List[Tuple[Dict[str, Any], str, List[str]]] = []
    for m in pool:
        op, relax = _filter_model(intent, m)
        if op is not None:
            filtered.append((m, op, relax))

    relaxed_constraints: List[str] = []
    # If nothing survives hard filtering, progressively relax.
    if not filtered:
        for stage in range(1, 7):
            filtered, relaxed_constraints = _degrade(intent, pool, stage)
            if filtered:
                break

    # collect relaxation notes from matching candidates
    relaxed_notes = set()
    for m, op, relax in filtered:
        # Only surface notes for models that made it into the ranking pool
        # when they are the same relaxation; collect all for transparency.
        for r in relax:
            if r:
                relaxed_notes.add(r)

    # 2. score
    # Compliant models (no constraint relaxation) always outrank models that
    # need a relaxation, so the ranking is: compliant first, then relaxed.
    compliant = [(m, op, relax) for m, op, relax in filtered if not relax]
    relaxed_pool = [(m, op, relax) for m, op, relax in filtered if relax]
    if not compliant:
        # nothing is fully compliant: rank the relaxed pool by constraint fit
        compliant = []
        relaxed_pool = filtered
    price_by_slug = _price_scores([m for m, _, _ in filtered])
    scored: List[Dict[str, Any]] = []
    for m, op, relax in relaxed_pool:
        op_candidates = [op]
        # Evaluate alternative ops only when they are *equally* compliant: for
        # image tasks, do not substitute image2image for text2image (a prompt
        # without an image does not need image-to-image).
        if intent.output_modality == "video":
            for alt in _op_candidates(intent, m):
                if alt not in op_candidates and not _op_constraint_result(intent, m, cat.model_ops(m), alt):
                    op_candidates.append(alt)
        best_score = -1.0
        best_op = op
        best_parts: Dict[str, float] = {}
        for opc in op_candidates:
            score, parts = _score_model(intent, m, opc, price_by_slug.get(m["slug"], 0.5))
            if score > best_score or (score == best_score and opc < best_op):
                best_score, best_op, best_parts = score, opc, parts
        scored.append({
            "_model": m,
            "_op": best_op,
            "_raw_score": round(best_score, 6),
            "_parts": best_parts,
            "_relax": relax,
            "_compliant": False,
        })

    compliant_scored: List[Dict[str, Any]] = []
    for m, op, relax in compliant:
        op_candidates = [op]
        for alt in _op_candidates(intent, m):
            if alt not in op_candidates and not _op_constraint_result(intent, m, cat.model_ops(m), alt):
                op_candidates.append(alt)
        best_score = -1.0
        best_op = op
        best_parts: Dict[str, float] = {}
        for opc in op_candidates:
            score, parts = _score_model(intent, m, opc, price_by_slug.get(m["slug"], 0.5))
            if score > best_score:
                best_score, best_op, best_parts = score, opc, parts
        compliant_scored.append({
            "_model": m, "_op": best_op, "_raw_score": round(best_score, 6),
            "_parts": best_parts, "_relax": [], "_compliant": True,
        })
    scored = compliant_scored + scored

    # record relaxation markers on scored items
    for item in scored:
        stored = [r for r in (item.get("_relax") or []) if r]
        item["_notes"] = [r for r in relaxed_constraints if r]
        for r in item["_notes"]:
            if r not in item["_relax"]:
                item["_relax"].append(r)

    # 3. stable sort: compliant first, then score desc, slug asc
    scored.sort(key=lambda x: (0 if x.get("_compliant") else 1, -x["_raw_score"], x["_model"]["slug"]))

    # 4. diversity
    picked = _diversify(scored, top_k, intent=intent)

    recommendations: List[Dict[str, Any]] = []
    for rank, item in enumerate(picked, 1):
        m = item["_model"]
        recommendations.append({
            "rank": rank,
            "slug": m["slug"],
            "display_name": m.get("display_name") or m["slug"],
            "vendor": (m.get("vendor") or {}).get("name") or (m.get("vendor") or {}).get("slug") or "",
            "output_modalities": list(m.get("output_modalities") or []),
            "score": round(item["_raw_score"] * 10, 2),
            "reason": "",
            "_model": m,
            "_op": item["_op"],
            "_parts": item["_parts"],
            "_relax": item["_relax"],
            "_notes": item.get("_notes") or [],
        })

    # 5. reasons (separate module to keep this file focused)
    from .reasons import build_reason

    for rec in recommendations:
        rec["reason"] = build_reason(
            intent, rec["_model"], rec["_op"], rec["_parts"], catalog
        )

    picked_relax: List[str] = []
    for item in picked:
        for r in item.get("_relax") or []:
            if r and r not in picked_relax:
                picked_relax.append(r)
    # Keep the constraint-relaxation report compact: collapse "constraint X
    # not supported by op Y" variants into one line per constraint.
    def _collapse(notes: List[str]) -> List[str]:
        grouped: Dict[str, List[str]] = {}
        out: List[str] = []
        for n in notes:
            m = re.match(r"^(duration|resolution|aspect_ratio|audio|op) (.+?) (not supported|has no)", n)
            if m:
                grouped.setdefault(m.group(1), []).append(n)
            elif n not in out:
                out.append(n)
        for key in ("duration", "resolution", "aspect_ratio"):
            if key in grouped:
                matches = grouped[key]
                if key == "duration":
                    ms = sorted({re.search(r"duration ([\d.]+)s", x).group(1) for x in matches if re.search(r"duration ([\d.]+)s", x)})
                    out.append("duration %ss exceeds/unsupported by the candidate ops (%d)" % ("/".join(ms) or "?", len(matches)))
                elif key == "resolution":
                    ms = sorted({re.search(r"resolution (\S+)", x).group(1) for x in matches if re.search(r"resolution (\S+)", x)})
                    out.append("resolution %s not offered by the candidate ops (%d)" % ("/".join(ms) or "?", len(matches)))
                else:
                    ms = sorted({re.search(r"aspect_ratio (\S+)", x).group(1) for x in matches if re.search(r"aspect_ratio (\S+)", x)})
                    out.append("aspect_ratio %s not offered by the candidate ops (%d)" % ("/".join(ms) or "?", len(matches)))
        for key in ("audio", "op"):
            if key in grouped:
                out.extend(sorted(set(grouped[key])))
        return out
    picked_relax = _collapse(picked_relax)
    notes: List[str] = []
    if picked_relax:
        notes.extend(sorted(picked_relax))
    # expose in output even when no hard filter is used (constraint relaxation is
    # meaningful to downstream callers)
    relaxed_constraints = sorted(set(relaxed_constraints) | set(picked_relax))
    if not filtered:
        notes.append("no model satisfied constraints; fell back to full pool")
    if intent.output_modality == "text" and intent.task == "coding" and intent.mentioned_vendors:
        notes.append("explicit vendor mention weights %s" % ", ".join(intent.mentioned_vendors))

    output_recommendations = []
    for rec in recommendations:
        output_recommendations.append({
            "rank": rec["rank"],
            "slug": rec["slug"],
            "display_name": rec["display_name"],
            "vendor": rec["vendor"],
            "output_modalities": rec["output_modalities"],
            "score": rec["score"],
            "reason": rec["reason"],
        })

    intent_dict = intent.to_dict()
    intent_dict.pop("score_breakdown", None)
    intent_dict["score_breakdown"] = intent.score_breakdown
    if relaxed_constraints:
        intent_dict["relaxed_constraints"] = relaxed_constraints

    return {
        "prompt": prompt,
        "intent": intent_dict,
        "catalog_size": len(catalog),
        "recommendations": output_recommendations,
        "notes": notes,
        "relaxed_constraints": relaxed_constraints,
    }


def _degrade(intent: Intent, pool: List[Dict[str, Any]], stage: int) -> Tuple[List[Tuple[Dict[str, Any], str, List[str]]], List[str]]:
    """Progressively drop constraints to always produce candidates."""
    relaxed: List[str] = []
    i2 = Intent(**{k: v for k, v in intent.__dict__.items()})
    if stage == 1:
        i2.aspect_ratio = None
        relaxed.append("relaxed aspect_ratio constraint")
    elif stage == 2:
        i2.aspect_ratio = None
        i2.resolution = None
        relaxed.append("relaxed resolution & aspect_ratio constraints")
    elif stage == 3:
        i2.aspect_ratio = None
        i2.resolution = None
        i2.duration_seconds = None
        relaxed.append("relaxed duration, resolution & aspect_ratio constraints")
    elif stage == 4:
        i2.aspect_ratio = None
        i2.resolution = None
        i2.duration_seconds = None
        i2.needs_audio = False
        i2.input_media = []
        relaxed.append("relaxed audio & input media requirements")
    else:
        i2 = Intent(output_modality=intent.output_modality, task="general")
        i2.input_media = []
        relaxed = ["all constraints relaxed; returning domain best matches"]

    out: List[Tuple[Dict[str, Any], str, List[str]]] = []
    for m in pool:
        op, r = _filter_model(i2, m)
        if op is not None:
            out.append((m, op, r))
    if out:
        return out, relaxed
    # final fallback: return every model in the pool with its first op
    for m in pool:
        ops = list(cat.model_ops(m).keys())
        out.append((m, ops[0] if ops else "chat", ["constraints unsatisfiable"]))
    return out, relaxed + ["constraints unsatisfiable; returning full domain pool"]
