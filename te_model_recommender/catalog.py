"""Catalog loading and model metadata helpers.

The catalog is a deterministic, compact snapshot derived from the TE CLI:

* ``te model list -l 100 --json --non-interactive``
* ``te model inspect <slug> --json --non-interactive`` (one per model)

Nothing here talks to the network.  ``catalog_refresh.py`` is responsible for
producing the snapshot.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Display order for the well-known output modalities.  The catalog is not
# limited to these: any other output modality present in the snapshot (for
# example ``file`` for 3D model generation) is appended dynamically, sorted.
OUTPUT_DOMAINS = ("text", "image", "video", "audio", "embedding", "file")

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEFAULT_CATALOG_PATH = os.path.join(_DATA_DIR, "catalog.json")


def _norm_ratio(value: str) -> str:
    """Normalise an aspect-ratio-ish string to ``W:H`` when possible."""
    s = str(value).strip().lower()
    m = re.match(r"^(\d+)\s*:\s*(\d+)$", s)
    if m:
        return "%s:%s" % (m.group(1), m.group(2))
    m = re.match(r"^(\d+)\s*x\s*(\d+)$", s)
    if m:
        from math import gcd

        a, b = int(m.group(1)), int(m.group(2))
        g = gcd(a, b) or 1
        return "%d:%d" % (a // g, b // g)
    return s


def _norm_resolution(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    return value


class Catalog:
    """In-memory view over a catalog snapshot."""

    def __init__(self, payload: Dict[str, Any], source: str = "<memory>"):
        self.payload = payload
        self.source = source
        self.models: List[Dict[str, Any]] = list(payload.get("models") or [])
        self._by_slug = {m["slug"]: m for m in self.models}
        self.generated_at = payload.get("generated_at")
        self.complete = payload.get("complete", True)
        self.total_from_list = payload.get("total")
        self.failed_inspects = payload.get("failed_inspects") or []

    # -- basic accessors -------------------------------------------------
    def __len__(self) -> int:
        return len(self.models)

    def get(self, slug: str) -> Optional[Dict[str, Any]]:
        return self._by_slug.get(slug)

    def slugs(self) -> List[str]:
        return [m["slug"] for m in self.models]

    def models_by_output(self, modality: str) -> List[Dict[str, Any]]:
        return [m for m in self.models if modality in (m.get("output_modalities") or [])]

    def output_modalities(self) -> List[str]:
        """Output modalities actually present in this catalog, in display order."""
        present = set()
        for m in self.models:
            for mod in m.get("output_modalities") or []:
                if mod:
                    present.add(str(mod))
        ordered = [d for d in OUTPUT_DOMAINS if d in present]
        ordered.extend(sorted(present - set(ordered)))
        return ordered

    def output_counts(self) -> Dict[str, int]:
        counts = {d: 0 for d in self.output_modalities()}
        for m in self.models:
            for mod in m.get("output_modalities") or []:
                counts[mod] = counts.get(mod, 0) + 1
        return counts

    def stats(self) -> Dict[str, Any]:
        return {
            "catalog_size": len(self.models),
            "generated_at": self.generated_at,
            "complete": self.complete,
            "total_from_list": self.total_from_list,
            "output_modalities": self.output_counts(),
            "failed_inspects": self.failed_inspects,
        }


def load_catalog(path: Optional[str] = None) -> Catalog:
    """Load a catalog snapshot from ``path`` (defaults to the bundled one)."""
    p = path or os.environ.get("TE_MODEL_RECOMMENDER_CATALOG") or DEFAULT_CATALOG_PATH
    with open(p, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if "models" not in payload:
        raise ValueError("catalog file %s has no 'models' list" % p)
    return Catalog(payload, source=p)


# ---------------------------------------------------------------------------
# Derived metadata helpers used by the engine and reasons
# ---------------------------------------------------------------------------


def model_ops(model: Dict[str, Any]) -> Dict[str, Any]:
    gen = model.get("generation") or {}
    return gen.get("op_task_types") or {}


def op_param(ops: Dict[str, Any], op: str, param: str) -> Optional[Dict[str, Any]]:
    op_spec = ops.get(op) or {}
    for p in op_spec.get("params") or []:
        if p.get("name") == param:
            return p
    return None


def _as_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def token_price(model: Dict[str, Any]) -> Optional[float]:
    """Blended USD price per 1M tokens (prompt + completion, completion weighted 0.3).

    Uses the default provider when available, else the cheapest provider.
    Returns ``None`` for non-token-priced models (formula/rate_card/token_media).
    """
    candidates = []
    for p in model.get("providers") or []:
        if p.get("pricing_mode") != "per_million_tokens":
            continue
        d = p.get("pricing_detail") or {}
        prompt = _as_float(d.get("prompt_per_1m"))
        if prompt is None:
            continue
        comp = _as_float(d.get("completion_per_1m")) or 0.0
        candidates.append((0 if p.get("is_default") else 1, prompt + 0.3 * comp))
    if not candidates:
        return None
    candidates.sort()
    return round(candidates[0][1], 6)


def provider_badges(model: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for p in model.get("providers") or []:
        for b in p.get("badges") or []:
            if b not in out:
                out.append(b)
    return out


def supports_modality_input(model: Dict[str, Any], modality: str) -> bool:
    return modality in (model.get("input_modalities") or [])


def allowed_values(ops: Dict[str, Any], op: str, param: str) -> List[Any]:
    p = op_param(ops, op, param)
    if not p or p.get("allowed") is None:
        return []
    return list(p["allowed"])


def _min_max(p: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    if not p:
        return None, None
    return _as_float(p.get("min")), _as_float(p.get("max"))


def duration_supported(ops: Dict[str, Any], op: str, seconds: float) -> bool:
    """Whether the op's ``duration`` parameter accepts ``seconds``."""
    p = op_param(ops, op, "duration")
    if not p:
        return False
    allowed = p.get("allowed")
    if allowed:
        nums = [float(a) for a in allowed if _as_float(a) is not None and float(a) > 0]
        if not nums:
            return False
        if any(abs(n - float(seconds)) < 1e-6 for n in nums):
            return True
        # continuous range: allowed list is a contiguous integer sequence
        if len(nums) >= 3 and max(nums) - min(nums) + 1 == len(set(nums)):
            return min(nums) <= seconds <= max(nums)
        return False
    lo, hi = _min_max(p)
    if lo is not None and seconds < lo:
        return False
    if hi is not None and seconds > hi:
        return False
    return True


def duration_range(ops: Dict[str, Any], op: str) -> Optional[Tuple[float, float]]:
    """Best-effort [min, max] duration for display/inspection purposes."""
    p = op_param(ops, op, "duration")
    if not p:
        return None
    allowed = p.get("allowed")
    if allowed:
        nums = [float(a) for a in allowed if _as_float(a) is not None and float(a) > 0]
        if not nums:
            return None
        return min(nums), max(nums)
    lo, hi = _min_max(p)
    return (lo, hi)


def resolution_supported(ops: Dict[str, Any], op: str, res: str) -> bool:
    p = op_param(ops, op, "resolution")
    if p is not None and p.get("allowed") is not None:
        want = str(res).strip().lower()
        return any(str(a).strip().lower() == want for a in p["allowed"])
    # Some ops encode resolution in a ``mode`` parameter (e.g. Kling: std/pro/4k).
    mode = op_param(ops, op, "mode")
    if mode is not None and mode.get("allowed"):
        allowed = [str(a).strip().lower() for a in mode["allowed"]]
        want = str(res).strip().lower()
        if want in ("4k", "1080p", "720p", "480p"):
            if want in allowed:
                return True
            # "pro" mode is the high-resolution tier; treat 1080p as satisfied
            if want == "1080p" and "pro" in allowed:
                return True
            return False
    # No resolution knob at all: cannot hard-filter on it.
    return True


def resolution_family(ops: Dict[str, Any], op: str) -> str:
    """Return a coarse resolution tier name for reasoning (4k/1080p/... or '')."""
    p = op_param(ops, op, "resolution")
    if p is not None and p.get("allowed"):
        return ""
    mode = op_param(ops, op, "mode")
    if mode is not None and mode.get("allowed"):
        return "mode"
    return ""


def ratio_supported(ops: Dict[str, Any], op: str, ratio: str) -> bool:
    """Ratio support across the various parameter names used by TE ops."""
    want = _norm_ratio(ratio)
    # first try explicit ratio params
    for name in ("ratio", "aspect_ratio"):
        p = op_param(ops, op, name)
        if p and p.get("allowed"):
            allowed = [_norm_ratio(a) for a in p["allowed"]]
            if want in allowed:
                return True
    # then ``size`` (image models)
    p = op_param(ops, op, "size")
    if p and p.get("allowed"):
        for s in p["allowed"]:
            if "x" in str(s):
                try:
                    w, h = str(s).lower().split("x")
                    if _norm_ratio("%s:%s" % (w, h)) == want:
                        return True
                except ValueError:
                    continue
    return False


def op_supports_audio(ops: Dict[str, Any], op: str) -> bool:
    for name in ("generate_audio", "audio"):
        if op_param(ops, op, name):
            return True
    return False


def model_has_op(model: Dict[str, Any], op: str) -> bool:
    return op in model_ops(model)


def ops_list(model: Dict[str, Any]) -> List[str]:
    return list(model_ops(model).keys())


def has_required_media_param(ops: Dict[str, Any], op: str, names: Iterable[str]) -> bool:
    op_spec = ops.get(op) or {}
    wanted = set(names)
    for p in op_spec.get("params") or []:
        if p.get("name") in wanted:
            return True
    for o in op_spec.get("output") or []:
        if o.get("name") in wanted:
            return True
    return False


def media_param_names(ops: Dict[str, Any], op: str) -> List[str]:
    """Names of media-ish params for an op (is_media flag or name heuristic)."""
    out = []
    for p in (ops.get(op) or {}).get("params") or []:
        name = p.get("name") or ""
        if p.get("is_media") or any(k in name for k in ("url", "image", "video", "audio", "frame", "file", "mask")):
            out.append(name)
    return out
