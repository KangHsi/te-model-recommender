"""Automatic catalog freshness check used before ``recommend``.

The check is deliberately light and read-only: it runs only the free,
public ``te model list -l 100 --json --non-interactive`` command and compares
the result with the catalog snapshot that is currently loaded.  If the live
listing differs from the snapshot (new/removed models or changed metadata) the
existing refresh pipeline (``catalog_refresh.fetch_catalog``, which uses
``te model inspect``) regenerates the snapshot and writes it atomically to the
user cache directory (``$XDG_CACHE_HOME/te-model-recommender/catalog.json``).

Design constraints:

* **fail-open** — a missing ``te`` binary, a timeout, a network error, a
  malformed payload or an unwritable cache never blocks a recommendation; the
  currently loaded snapshot is used and a short hint is written to stderr.
* **no secrets** — only public model metadata is read and persisted; error
  messages go through ``catalog_refresh._sanitize`` which drops lines that
  look like token/secret assignments.
* **opt-out** — ``--no-auto-update`` or ``RECOMMENDER_AUTO_UPDATE=0`` disables
  the check; an explicit ``--catalog PATH`` is treated as a fixed user snapshot
  and skips the check.
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from .catalog import DEFAULT_CATALOG_PATH, Catalog, load_catalog

# Check only runs the cheap list command; keep it short so a hanging network
# never delays a recommendation for long.
AUTO_UPDATE_CHECK_TIMEOUT = 15
# The inspect fan-out during an automatic refresh reuses the same bounded
# timeout as the check (one inspect per model, run concurrently).
AUTO_UPDATE_WORKERS = 8
AUTO_UPDATE_ENV = "RECOMMENDER_AUTO_UPDATE"
CACHE_DIR_ENV = "TE_MODEL_RECOMMENDER_CACHE_DIR"
CATALOG_ENV = "TE_MODEL_RECOMMENDER_CATALOG"
CATALOG_FILENAME = "catalog.json"

AUTO_UPDATE_ENV_VALUES = {"1": True, "true": True, "yes": True, "on": True,
                          "0": False, "false": False, "no": False, "off": False}


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------


def env_auto_update_enabled() -> bool:
    """Read ``RECOMMENDER_AUTO_UPDATE``; unset/empty means enabled (default)."""
    raw = os.environ.get(AUTO_UPDATE_ENV)
    if raw is None or not str(raw).strip():
        return True
    low = str(raw).strip().lower()
    if low in AUTO_UPDATE_ENV_VALUES:
        return AUTO_UPDATE_ENV_VALUES[low]
    return True


def resolve_auto_update(enabled: Optional[bool]) -> bool:
    """CLI flag wins over the environment variable; default is enabled."""
    if enabled is not None:
        return bool(enabled)
    return env_auto_update_enabled()


def cache_dir(env: Optional[Dict[str, str]] = None) -> str:
    """Directory holding the user-level refreshed catalog snapshot."""
    environ = os.environ if env is None else env
    override = (environ.get(CACHE_DIR_ENV) or "").strip()
    if override:
        return os.path.expanduser(override)
    xdg = (environ.get("XDG_CACHE_HOME") or "").strip()
    if xdg:
        return os.path.join(os.path.expanduser(xdg), "te-model-recommender")
    home = (environ.get("HOME") or "").strip() or os.path.expanduser("~")
    return os.path.join(os.path.expanduser(home), ".cache", "te-model-recommender")


def cache_catalog_path(env: Optional[Dict[str, str]] = None) -> str:
    return os.path.join(cache_dir(env), CATALOG_FILENAME)


def explicit_catalog_path() -> Optional[str]:
    """The user-pinned snapshot path, if any (``TE_MODEL_RECOMMENDER_CATALOG``)."""
    raw = (os.environ.get(CATALOG_ENV) or "").strip()
    return os.path.expanduser(raw) if raw else None


# ---------------------------------------------------------------------------
# Catalog selection (cache first, bundled fallback, explicit path wins)
# ---------------------------------------------------------------------------


def load_catalog_with_source(path: Optional[str] = None) -> Tuple[Catalog, str]:
    """Load the catalog and report where it came from.

    Source values: ``"explicit"`` (``path`` argument), ``"env"``
    (``TE_MODEL_RECOMMENDER_CATALOG``), ``"cache"`` (user cache) or
    ``"bundled"`` (package snapshot).  An unreadable cache entry is ignored and
    the bundled snapshot is used instead.
    """
    if path:
        return load_catalog(os.path.expanduser(path)), "explicit"
    env_path = explicit_catalog_path()
    if env_path:
        return load_catalog(env_path), "env"
    cached = cache_catalog_path()
    if os.path.isfile(cached):
        try:
            return load_catalog(cached), "cache"
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return load_catalog(DEFAULT_CATALOG_PATH), "bundled"


# ---------------------------------------------------------------------------
# Live list + stable comparison digest
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    return str(value or "").strip()


def _modalities(value: Any) -> List[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return sorted({str(v).strip().lower() for v in value if str(v).strip()})


def _stable_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise one ``te model list`` item for comparison.

    Only fields visible in the list payload are included.  ``summary`` is
    normalised to ``None`` when empty so ``None`` and ``""`` compare equal.
    """
    vendor = item.get("vendor") or {}
    return {
        "slug": _text(item.get("slug")),
        "display_name": _text(item.get("display_name")),
        "vendor": {
            "slug": _text(vendor.get("slug") if isinstance(vendor, dict) else ""),
            "name": _text(vendor.get("name") if isinstance(vendor, dict) else ""),
        },
        "summary": _text(item.get("summary")) or None,
        "input_modalities": _modalities(item.get("input_modalities")),
        "output_modalities": _modalities(item.get("output_modalities")),
        "provider_count": int(item.get("provider_count") or 0),
        "released_at": _text(item.get("released_at")) or None,
    }


def _stable_snapshot(model: Dict[str, Any]) -> Dict[str, Any]:
    vendor = model.get("vendor") or {}
    return {
        "slug": _text(model.get("slug")),
        "display_name": _text(model.get("display_name")),
        "vendor": {
            "slug": _text(vendor.get("slug") if isinstance(vendor, dict) else ""),
            "name": _text(vendor.get("name") if isinstance(vendor, dict) else ""),
        },
        "summary": _text(model.get("summary")) or None,
        "input_modalities": _modalities(model.get("input_modalities")),
        "output_modalities": _modalities(model.get("output_modalities")),
        "provider_count": int(model.get("provider_count") or 0),
        "released_at": _text(model.get("released_at")) or None,
    }


def _digest(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {e["slug"]: e for e in sorted(entries, key=lambda e: e["slug"]) if e["slug"]}


def list_items_from_payload(listing: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Validate a ``te model list`` payload and return its items."""
    if not isinstance(listing, dict):
        raise ValueError("te model list payload is not a JSON object")
    items = listing.get("items")
    if not isinstance(items, list):
        raise ValueError("te model list payload has no 'items' list")
    out = [it for it in items if isinstance(it, dict) and _text(it.get("slug"))]
    if not out:
        raise ValueError("te model list returned no usable items")
    return out


def diff_catalog_items(
    snapshot_models: List[Dict[str, Any]],
    list_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare a catalog snapshot with live ``te model list`` items."""
    old = _digest([_stable_snapshot(m) for m in snapshot_models if isinstance(m, dict)])
    new = _digest([_stable_item(i) for i in list_items])
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed: List[str] = []
    for slug in sorted(set(old) & set(new)):
        if old[slug] != new[slug]:
            changed.append(slug)
    return {
        "changed": bool(added or removed or changed),
        "added": added,
        "removed": removed,
        "changed_models": changed,
        "snapshot_count": len(old),
        "live_count": len(new),
    }


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------


def write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    """Write ``payload`` as JSON via a temp file in the same dir + os.replace."""
    destination = os.path.abspath(os.path.expanduser(path))
    directory = os.path.dirname(destination)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".catalog.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        # mkstemp creates 0600 files; the snapshot only holds public metadata,
        # so give the final file the usual umask-based permissions.
        umask = os.umask(0)
        os.umask(umask)
        try:
            os.chmod(tmp, 0o666 & ~umask)
        except OSError:
            pass
        os.replace(tmp, destination)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Public API used by the CLI
# ---------------------------------------------------------------------------


def _fallback_status(source: str, enabled: bool, reason: str) -> Dict[str, Any]:
    return {
        "checked": False,
        "updated": False,
        "up_to_date": False,
        "source": source,
        "enabled": enabled,
        "reason": reason,
    }


def auto_update_catalog(
    catalog: Catalog,
    source: str,
    *,
    enabled: bool = True,
    te_bin: Optional[str] = None,
    check_timeout: int = AUTO_UPDATE_CHECK_TIMEOUT,
    inspect_timeout: Optional[int] = None,
    workers: int = AUTO_UPDATE_WORKERS,
) -> Tuple[Catalog, Dict[str, Any]]:
    """Check TE for catalog updates and refresh the cache when needed.

    Returns ``(catalog, status)``.  ``catalog`` is the caller's catalog unless
    an update was fetched and applied, in which case it is the freshly written
    cache snapshot.  Never raises: any failure is reported in ``status``.
    """
    if not enabled:
        return catalog, _fallback_status(source, False, "disabled")
    if source == "explicit":
        # an explicit --catalog PATH is a fixed user snapshot: never refresh it
        return catalog, _fallback_status(source, True, "explicit_catalog")

    from . import catalog_refresh  # local import keeps import graph acyclic

    if inspect_timeout is None:
        # the inspect fan-out shares the (light, bounded) check timeout by default
        inspect_timeout = max(1, int(check_timeout))
    started = time.monotonic()
    try:
        listing = catalog_refresh.run_te(
            ["model", "list", "-l", "100"], te_bin=te_bin, timeout=check_timeout
        )
        items = list_items_from_payload(listing)
    except Exception as exc:  # TeCliError, ValueError, OSError … -> fail-open
        reason = "live_check_failed"
        if isinstance(exc, catalog_refresh.TeCliError) and (
                "not found" in str(exc) or "failed to execute TE CLI" in str(exc)):
            reason = "te_unavailable"
        status = _fallback_status(source, True, reason)
        status["detail"] = catalog_refresh._sanitize(str(exc))[:200]
        status["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        return catalog, status

    diff = diff_catalog_items(catalog.models, items)
    if not diff["changed"]:
        status = _fallback_status(source, True, "up_to_date")
        status.update({"checked": True, "up_to_date": True, "live_count": diff["live_count"],
                       "elapsed_ms": int((time.monotonic() - started) * 1000)})
        return catalog, status

    # Something changed: reuse the refresh pipeline (list + concurrent inspect).
    try:
        payload = catalog_refresh.fetch_catalog(
            te_bin=te_bin, timeout=inspect_timeout, workers=workers
        )
        if not payload.get("models"):
            raise ValueError("refresh produced no models")
        if not payload.get("complete"):
            # an incomplete snapshot (failed inspects / count mismatch) is never
            # cached: keep using the current snapshot and report the failure
            failed = [f.get("slug") for f in (payload.get("failed_inspects") or [])]
            raise ValueError("incomplete refresh: %d failed inspect(s) %s" % (
                len(failed), ", ".join(str(s) for s in failed[:5])))
        payload = dict(payload)
        payload["fetched_at"] = datetime.datetime.now(datetime.timezone.utc).replace(
            microsecond=0).isoformat()
        dest = cache_catalog_path()
        write_json_atomic(dest, payload)
        new_catalog = Catalog(payload, source=dest)
    except Exception as exc:  # fail-open: keep using the current snapshot
        status = _fallback_status(source, True, "refresh_failed")
        status.update({"checked": True, "diff": diff,
                       "detail": catalog_refresh._sanitize(str(exc))[:200],
                       "elapsed_ms": int((time.monotonic() - started) * 1000)})
        return catalog, status

    status = _fallback_status(source, True, "updated")
    status.update({
        "checked": True,
        "updated": True,
        "up_to_date": False,
        "cache_path": dest,
        "added": diff["added"],
        "removed": diff["removed"],
        "changed_models": diff["changed_models"],
        "live_count": diff["live_count"],
        "previous_count": diff["snapshot_count"],
        "catalog_size": len(new_catalog),
        "elapsed_ms": int((time.monotonic() - started) * 1000),
    })
    return new_catalog, status


def format_status_hint(status: Dict[str, Any]) -> Optional[str]:
    """Short human-readable hint for stderr / human output (never contains secrets)."""
    reason = status.get("reason")
    if reason == "updated":
        added = status.get("added") or []
        return ("Catalog updated from TE: %d -> %d models (%d new); cached at %s" % (
            status.get("previous_count", 0), status.get("catalog_size", 0), len(added),
            status.get("cache_path")))
    if reason == "te_unavailable":
        return "Could not check TE for catalog updates (te CLI not available); using the %s snapshot." % (
            status.get("source") or "local")
    if reason == "refresh_failed":
        return "TE catalog update failed; continuing with the current snapshot."
    if reason == "live_check_failed":
        return "Could not check TE for catalog updates; continuing with the current snapshot."
    return None
