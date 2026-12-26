"""Refresh the bundled catalog snapshot using the free, read-only TE CLI.

Only these commands are ever executed:

* ``te model list -l 100 --json --non-interactive``
* ``te model inspect <slug> --json --non-interactive`` (one per model)

No paid commands (``te model run``, ``te plugin run`` …) are invoked and the
TE configuration / login state is never modified.  No token or secret is
printed or persisted: the commands only emit public catalog metadata and we
whitelist the fields that end up in the snapshot.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from .catalog import DEFAULT_CATALOG_PATH

DEFAULT_TE_BIN = "/Users/kane/.local/bin/te"
COMMAND_TIMEOUT = 60


class TeCliError(RuntimeError):
    pass


def _resolve_te(te_bin: Optional[str]) -> str:
    """Resolve the ``te`` executable: explicit flag > TE_BIN env > default dir > PATH."""
    if te_bin:
        return te_bin
    env_bin = (os.environ.get("TE_BIN") or "").strip()
    if env_bin:
        # an explicit TE_BIN is honoured as-is (even if missing: fail deterministically)
        return os.path.expanduser(env_bin)
    if os.path.exists(DEFAULT_TE_BIN):
        return DEFAULT_TE_BIN
    found = shutil.which("te")
    if found:
        return found
    raise TeCliError(
        "TE CLI not found. Pass --te-bin or set TE_BIN (looked for %s and PATH)." % DEFAULT_TE_BIN
    )


def run_te(args: List[str], te_bin: Optional[str] = None, timeout: int = COMMAND_TIMEOUT) -> Any:
    """Run a read-only ``te`` command and return parsed JSON."""
    exe = _resolve_te(te_bin)
    cmd = [exe] + list(args) + ["--json", "--non-interactive"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise TeCliError("command timed out after %ss: %s" % (timeout, " ".join(args[:3])))
    except OSError as exc:
        raise TeCliError("failed to execute TE CLI: %s" % exc)
    if proc.returncode != 0:
        # stderr may contain tokens? It is only shown for diagnostics; strip lines
        # that look like token assignments just in case.
        err = _sanitize(proc.stderr or proc.stdout or "")
        raise TeCliError("TE CLI exited %s for `te %s`: %s" % (
            proc.returncode, " ".join(args[:4]), err.strip()[:500]))
    raw = proc.stdout.strip()
    if not raw:
        raise TeCliError("TE CLI returned empty output for `te %s`" % " ".join(args[:4]))
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TeCliError("TE CLI returned non-JSON for `te %s`: %s" % (" ".join(args[:4]), exc))


def _sanitize(text: str) -> str:
    out = []
    for line in (text or "").splitlines():
        low = line.lower()
        if any(k in low for k in ("token", "secret", "authorization", "api_key", "apikey", "password")):
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Whitelisting: build the compact snapshot record from a raw inspect payload
# ---------------------------------------------------------------------------


def _compact_param(p: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "name": p.get("name"),
        "type": p.get("type"),
        "required": bool(p.get("required")),
    }
    if p.get("allowed") is not None:
        allowed = p["allowed"]
        # keep allowed lists; very long lists are fine but keep them bounded
        out["allowed"] = list(allowed)[:200]
    for k in ("min", "max", "min_cnt", "max_cnt"):
        if p.get(k) is not None:
            out[k] = p[k]
    if p.get("default") is not None:
        out["default"] = p["default"]
    if p.get("is_media"):
        out["is_media"] = True
    if p.get("comment") and p.get("name") in (
        "prompt", "first_frame_url", "last_frame_url", "image_url", "image_urls",
        "video_url", "video_urls", "audio_url", "audio_urls", "text", "voice_id",
        "duration", "resolution", "aspect_ratio", "ratio", "generate_audio", "audio",
        "mask_url", "mask_image_url", "output_format", "language_code",
    ):
        out["comment"] = str(p["comment"])[:200]
    return out


def _compact_output(o: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": o.get("name"), "type": o.get("type")}
    if o.get("media"):
        out["media"] = o["media"]
    if o.get("required") is not None:
        out["required"] = bool(o.get("required"))
    for k in ("min_cnt", "max_cnt"):
        if o.get(k) is not None:
            out[k] = o[k]
    return out


def _compact_op(spec: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "params": [_compact_param(p) for p in (spec.get("params") or [])],
        "output": [_compact_output(o) for o in (spec.get("output") or [])],
    }
    cons = spec.get("constraints")
    if cons:
        out["constraints"] = cons
    return out


def compact_model(inspect_payload: Dict[str, Any], list_item: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Whitelist fields needed for recommendation (no secrets, no huge blobs)."""
    j = inspect_payload or {}
    item = list_item or {}
    providers_raw = j.get("providers") or []
    providers: List[Dict[str, Any]] = []
    for p in providers_raw:
        if not isinstance(p, dict):
            continue
        detail = p.get("pricing_detail") or {}
        # compact pricing_detail: drop huge per-dimension rate tables' rare bits but keep structure
        detail_compact = _compact_pricing_detail(detail)
        providers.append({
            "slug": p.get("slug"),
            "display_name": p.get("display_name"),
            "is_default": bool(p.get("is_default")),
            "pricing_mode": p.get("pricing_mode"),
            "pricing_detail": detail_compact,
            "badges": list(p.get("badges") or []),
            "context_length": p.get("context_length"),
            "supported_protocols": list(p.get("supported_protocols") or []),
        })

    gen = j.get("generation") or {}
    ops = gen.get("op_task_types") or {}
    compact_ops = {name: _compact_op(spec) for name, spec in ops.items()}

    vendor = j.get("vendor") or item.get("vendor") or {}
    model: Dict[str, Any] = {
        "slug": j.get("slug") or item.get("slug"),
        "display_name": j.get("display_name") or item.get("display_name"),
        "vendor": {"slug": vendor.get("slug"), "name": vendor.get("name")},
        "summary": j.get("summary") or item.get("summary") or "",
        "description": j.get("description") or "",
        "input_modalities": list(j.get("input_modalities") or item.get("input_modalities") or []),
        "output_modalities": list(j.get("output_modalities") or item.get("output_modalities") or []),
        "released_at": j.get("released_at") or item.get("released_at"),
        "provider_count": len(providers) or item.get("provider_count") or 0,
        "providers": providers,
        "generation": {"op_task_types": compact_ops} if compact_ops else {},
    }
    for k in ("context_length", "max_output_tokens", "supports_tool_calling", "supports_reasoning",
              "supports_streaming", "supported_protocols", "recommended_coding_agents"):
        if j.get(k) is not None:
            model[k] = j[k]
    return model


def _compact_pricing_detail(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Keep pricing structure but trim very large tables (rates_usd can have thousands of keys)."""
    if not isinstance(detail, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in detail.items():
        if k == "rates_usd" and isinstance(v, dict) and len(v) > 40:
            # Keep cheapest & most expensive & default-like entries only.
            def _num(x: Any) -> float:
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return float("inf")

            items = sorted(v.items(), key=lambda kv: _num(kv[1]))
            keep = items[:12] + items[-4:]
            out[k] = {kk: vv for kk, vv in keep}
            out["rates_usd_truncated"] = True
            out["rates_usd_count"] = len(v)
        elif k == "server_tool_prices_usd" and isinstance(v, dict) and len(v) > 20:
            out[k] = dict(list(v.items())[:20])
            out["server_tool_prices_usd_truncated"] = True
        else:
            out[k] = v
    return out


def _fallback_model(list_item: Dict[str, Any]) -> Dict[str, Any]:
    """Model record when inspect failed: keep what the list endpoint provided."""
    vendor = list_item.get("vendor") or {}
    return {
        "slug": list_item.get("slug"),
        "display_name": list_item.get("display_name"),
        "vendor": {"slug": vendor.get("slug"), "name": vendor.get("name")},
        "summary": list_item.get("summary") or "",
        "description": "",
        "input_modalities": list(list_item.get("input_modalities") or []),
        "output_modalities": list(list_item.get("output_modalities") or []),
        "released_at": list_item.get("released_at"),
        "provider_count": list_item.get("provider_count") or 0,
        "providers": [],
        "generation": {},
        "_inspect_failed": True,
    }


# ---------------------------------------------------------------------------
# Refresh orchestration
# ---------------------------------------------------------------------------


def fetch_catalog(te_bin: Optional[str] = None, timeout: int = COMMAND_TIMEOUT, workers: int = 8) -> Dict[str, Any]:
    """Fetch list + inspect for all models and return the catalog payload."""
    listing = run_te(["model", "list", "-l", "100"], te_bin=te_bin, timeout=timeout)
    items = listing.get("items") or []
    total = listing.get("total", len(items))
    if not items:
        raise TeCliError("te model list returned no items")

    def _inspect(item: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[str]]:
        slug = item.get("slug")
        try:
            payload = run_te(["model", "inspect", slug], te_bin=te_bin, timeout=timeout)
            return item, payload, None
        except TeCliError as exc:
            return item, None, str(exc)

    failed: List[Dict[str, Any]] = []
    models: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(_inspect, items))
    for item, payload, err in results:
        if payload is not None:
            try:
                models.append(compact_model(payload, item))
            except Exception as exc:  # pragma: no cover - defensive
                failed.append({"slug": item.get("slug"), "error": "compact failed: %s" % exc})
                models.append(_fallback_model(item))
        else:
            failed.append({"slug": item.get("slug"), "error": err or "inspect failed"})
            models.append(_fallback_model(item))

    models.sort(key=lambda m: m["slug"])
    return {
        "schema_version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "source": "te model list + te model inspect (free read-only TE CLI)",
        "total": total,
        "count": len(models),
        "complete": len(failed) == 0 and total == len(models),
        "failed_inspects": failed,
        "models": models,
    }


def refresh_catalog(
    output: Optional[str] = None,
    te_bin: Optional[str] = None,
    timeout: int = COMMAND_TIMEOUT,
    workers: int = 8,
) -> Dict[str, Any]:
    """Fetch the live catalog and write it to ``output`` (default bundled path)."""
    payload = fetch_catalog(te_bin=te_bin, timeout=timeout, workers=workers)
    dest = output or DEFAULT_CATALOG_PATH
    from .auto_update import write_json_atomic  # local import keeps modules acyclic

    write_json_atomic(dest, payload)
    payload = dict(payload)
    payload["_output"] = dest
    payload["_size_bytes"] = os.path.getsize(dest)
    return payload
