"""Command-line interface for te_model_recommender.

Usage::

    python3 -m te_model_recommender recommend "<prompt>" [--top-k 3] [--json]
    python3 -m te_model_recommender catalog list [--json]
    python3 -m te_model_recommender catalog refresh [--output PATH]

``recommend`` calls the user's own OpenAI-compatible LLM endpoint (configured
via flags or environment variables); see ``--help`` and the README.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .auto_update import (
    auto_update_catalog,
    format_status_hint,
    load_catalog_with_source,
    resolve_auto_update,
)
from .catalog import OUTPUT_DOMAINS, load_catalog
from .catalog_refresh import TeCliError, refresh_catalog
from .llm_client import ChatClient, LLMConfig, LLMConfigurationError, LLMConfigValueError, LLMError
from .pipeline import PipelineError, recommend_llm


def _fmt_intent(intent: Dict[str, Any]) -> str:
    """One-line human summary of the LLM-extracted intent."""
    parts = ["output_modality=%s" % intent.get("output_modality"), "task=%s" % intent.get("task")]
    constraints = intent.get("constraints") or {}
    if constraints.get("duration_seconds") is not None:
        parts.append("duration=%ss" % constraints["duration_seconds"])
    if constraints.get("resolution"):
        parts.append("resolution=%s" % constraints["resolution"])
    if constraints.get("aspect_ratio"):
        parts.append("aspect_ratio=%s" % constraints["aspect_ratio"])
    if constraints.get("output_format"):
        parts.append("output_format=%s" % constraints["output_format"])
    if constraints.get("input_media"):
        parts.append("input_media=%s" % ",".join(str(x) for x in constraints["input_media"]))
    if constraints.get("needs_audio"):
        parts.append("needs_audio")
    if constraints.get("long_context"):
        parts.append("long_context")
    prefs = intent.get("preferences") or {}
    for key in ("cost", "speed", "quality"):
        if prefs.get(key):
            parts.append("%s=%s" % (key, prefs[key]))
    if prefs.get("explicit_models"):
        parts.append("mentions=%s" % ",".join(str(x) for x in prefs["explicit_models"]))
    if intent.get("summary"):
        parts.append("summary=%s" % intent["summary"])
    return " ".join(parts)


def _fmt_catalog_status(result: Dict[str, Any]) -> str:
    """One-line catalog status for the human output."""
    status = result.get("catalog_update") or {}
    source = status.get("source") or "bundled"
    if status.get("reason") == "updated":
        added = len(status.get("added") or [])
        return "Catalog: %d models (source=%s; updated from TE, %d new models)" % (
            result["catalog_size"], source, added)
    if status.get("reason") == "up_to_date":
        return "Catalog: %d models (source=%s; up to date with TE)" % (result["catalog_size"], source)
    if status.get("reason") == "disabled":
        return "Catalog: %d models (source=%s; auto-update disabled)" % (result["catalog_size"], source)
    if status.get("reason") == "explicit_catalog":
        return "Catalog: %d models (source=%s; custom catalog, auto-update skipped)" % (
            result["catalog_size"], source)
    if status.get("reason") in ("te_unavailable", "live_check_failed", "refresh_failed"):
        return "Catalog: %d models (source=%s; TE update check unavailable)" % (
            result["catalog_size"], source)
    return "Catalog: %d models (source=%s)" % (result["catalog_size"], source)


def _print_human_recommend(result: Dict[str, Any]) -> None:
    intent = result.get("intent") or {}
    print("Prompt: %s" % result["prompt"])
    print("Intent: %s" % _fmt_intent(intent))
    llm_info = result.get("llm") or {}
    llm_line = "LLM: %s @ %s" % (llm_info.get("model"), llm_info.get("base_url"))
    if llm_info.get("reasoning_effort"):
        llm_line += " (reasoning_effort=%s)" % llm_info["reasoning_effort"]
    print(llm_line)
    print(_fmt_catalog_status(result))
    status = result.get("catalog_update") or {}
    hint = format_status_hint(status)
    if hint and status.get("reason") in ("updated", "te_unavailable", "live_check_failed", "refresh_failed"):
        print("Hint: %s" % hint)
    for note in result.get("notes") or []:
        print("Note: %s" % note)
    print()
    for rec in result["recommendations"]:
        print("%d. `%s` (%s) — %.2f/10 — %s" % (
            rec["rank"], rec["slug"], rec["display_name"], rec["score"], rec["reason"]))
    if not result["recommendations"]:
        print("(no recommendations)")


def _print_human_catalog(catalog: Any) -> None:
    stats = catalog.stats()
    print("Catalog: %d models (complete=%s, generated_at=%s, source=%s)" % (
        stats["catalog_size"], stats["complete"], stats["generated_at"], catalog.source))
    counts = stats["output_modalities"]
    print("Output modalities: %s" % ", ".join(
        "%s=%d" % (k, v) for k, v in counts.items()))
    if stats.get("failed_inspects"):
        print("WARNING: %d model inspect(s) failed:" % len(stats["failed_inspects"]))
        for f in stats["failed_inspects"]:
            print("  - %s: %s" % (f.get("slug"), f.get("error")))
    print()
    for domain in catalog.output_modalities():
        models = catalog.models_by_output(domain)
        if not models:
            continue
        print("[%s] %d" % (domain, len(models)))
        for m in sorted(models, key=lambda x: x["slug"]):
            print("  - %-36s %-24s %-12s" % (
                m["slug"], m.get("display_name") or "", (m.get("vendor") or {}).get("slug") or ""))
        print()


def _cmd_recommend(args: argparse.Namespace) -> int:
    try:
        catalog, source = load_catalog_with_source(args.catalog)
    except (OSError, ValueError) as exc:
        print("error: could not load catalog: %s" % exc, file=sys.stderr)
        return 2
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("error: prompt is empty", file=sys.stderr)
        return 2
    try:
        config = LLMConfig.from_env(
            model=args.llm_model,
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            timeout=args.llm_timeout,
            reasoning_effort=args.llm_reasoning_effort,
        )
    except LLMConfigValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    # Before recommending: check TE (free, read-only) and refresh the user
    # cache when the catalog changed.  Fail-open, never blocks recommend.
    auto_enabled = resolve_auto_update(args.auto_update)
    catalog, update_status = auto_update_catalog(
        catalog, source, enabled=auto_enabled, te_bin=args.te_bin,
        check_timeout=args.auto_update_timeout)
    hint = format_status_hint(update_status)
    if hint:
        # short, non-secret hint on stderr; never blocks the recommendation
        print("note: %s" % hint, file=sys.stderr)
    client = ChatClient(config)
    try:
        result = recommend_llm(prompt, catalog, client, top_k=args.top_k)
    except LLMConfigurationError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    except (LLMError, PipelineError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    result["catalog_update"] = update_status
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_human_recommend(result)
    return 0


def _cmd_catalog_list(args: argparse.Namespace) -> int:
    # ``catalog list`` is a read-only view of the snapshot currently in effect
    # (user cache if present, else bundled).  It never triggers a TE update;
    # use ``recommend`` (auto-update) or ``catalog refresh`` for that.
    try:
        catalog, source = load_catalog_with_source(args.catalog)
    except (OSError, ValueError) as exc:
        print("error: could not load catalog: %s" % exc, file=sys.stderr)
        return 2
    stats = catalog.stats()
    if args.json:
        models = []
        for m in sorted(catalog.models, key=lambda x: x["slug"]):
            models.append({
                "slug": m["slug"],
                "display_name": m.get("display_name"),
                "vendor": (m.get("vendor") or {}).get("slug"),
                "output_modalities": m.get("output_modalities") or [],
                "input_modalities": m.get("input_modalities") or [],
                "released_at": m.get("released_at"),
                "provider_count": m.get("provider_count"),
            })
        payload = {
            "catalog_size": stats["catalog_size"],
            "generated_at": stats["generated_at"],
            "complete": stats["complete"],
            "output_modalities": stats["output_modalities"],
            "catalog_source": source,
            "models": models,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_human_catalog(catalog)
    return 0


def _cmd_catalog_refresh(args: argparse.Namespace) -> int:
    try:
        payload = refresh_catalog(output=args.output, te_bin=args.te_bin, timeout=args.timeout, workers=args.workers)
    except TeCliError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    counts: Dict[str, int] = {}
    for m in payload["models"]:
        for mod in m.get("output_modalities") or []:
            counts[mod] = counts.get(mod, 0) + 1
    ordered_counts = {d: counts.get(d, 0) for d in list(OUTPUT_DOMAINS) + sorted(set(counts) - set(OUTPUT_DOMAINS))}
    counts = ordered_counts
    summary = {
        "output": payload["_output"],
        "size_bytes": payload["_size_bytes"],
        "count": payload["count"],
        "total": payload["total"],
        "complete": payload["complete"],
        "failed_inspects": payload["failed_inspects"],
        "output_modalities": counts,
        "generated_at": payload["generated_at"],
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("Refreshed catalog -> %s (%.0f KB)" % (summary["output"], summary["size_bytes"] / 1024.0))
        print("Models: %d / total %d, complete=%s" % (summary["count"], summary["total"], summary["complete"]))
        print("Output modalities: %s" % ", ".join("%s=%d" % (k, v) for k, v in counts.items()))
        if summary["failed_inspects"]:
            print("WARNING: incomplete snapshot; failed inspects:")
            for f in summary["failed_inspects"]:
                print("  - %s: %s" % (f.get("slug"), f.get("error")))
    return 0 if payload["complete"] else 3


def _add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model name (default: env RECOMMENDER_LLM_MODEL / OPENAI_MODEL, else %s)"
        % "gpt-4o-mini",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="OpenAI-compatible base URL (default: env RECOMMENDER_LLM_BASE_URL / OPENAI_BASE_URL, else https://api.openai.com/v1)",
    )
    parser.add_argument(
        "--llm-api-key",
        default=None,
        help="API key for the LLM endpoint (default: env RECOMMENDER_LLM_API_KEY / OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=None,
        help="per-request timeout in seconds (default: env RECOMMENDER_LLM_TIMEOUT, else 60)",
    )
    parser.add_argument(
        "--llm-reasoning-effort",
        default=None,
        metavar="LEVEL",
        help="reasoning effort sent as reasoning_effort to the LLM: low | medium | high "
             "(or off to omit the field); default: env RECOMMENDER_LLM_REASONING_EFFORT / "
             "OPENAI_REASONING_EFFORT, else not sent",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="te-model-recommend",
        description="Recommend TokenEase (TE) models for a prompt using your own LLM, with reasons.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("--catalog", default=None, help="path to a catalog snapshot JSON (default: bundled)")
    sub = parser.add_subparsers(dest="command")

    p_rec = sub.add_parser("recommend", help="recommend models for a prompt (uses your LLM endpoint)")
    p_rec.add_argument("prompt", nargs="+", help="user prompt (Chinese or English)")
    p_rec.add_argument("--top-k", type=int, default=3, help="number of recommendations (1-10, default 3)")
    p_rec.add_argument("--json", action="store_true", help="emit structured JSON")
    p_rec.add_argument(
        "--auto-update", dest="auto_update", action="store_true", default=None,
        help="check TE for catalog updates before recommending and refresh the user cache "
             "when changed (default: on; env RECOMMENDER_AUTO_UPDATE=0/1)",
    )
    p_rec.add_argument(
        "--no-auto-update", dest="auto_update", action="store_false",
        help="skip the TE catalog update check before recommending",
    )
    p_rec.add_argument(
        "--auto-update-timeout", type=int, default=15, metavar="SECONDS",
        help="timeout for the lightweight `te model list` update check (default 15)",
    )
    p_rec.add_argument(
        "--te-bin", default=None,
        help="path to the te CLI binary (default: env TE_BIN, then default install path, then PATH)",
    )
    _add_llm_arguments(p_rec)
    p_rec.set_defaults(func=_cmd_recommend)

    p_cat = sub.add_parser("catalog", help="inspect or refresh the catalog snapshot")
    cat_sub = p_cat.add_subparsers(dest="catalog_command")

    p_list = cat_sub.add_parser("list", help="list all catalog models by output modality")
    p_list.add_argument("--json", action="store_true", help="emit structured JSON")
    p_list.set_defaults(func=_cmd_catalog_list)

    p_ref = cat_sub.add_parser("refresh", help="refresh the catalog snapshot via the te CLI (read-only, free commands)")
    p_ref.add_argument("--output", default=None, help="output path (default: bundled te_model_recommender/data/catalog.json)")
    p_ref.add_argument("--te-bin", default=None, help="path to the te CLI binary")
    p_ref.add_argument("--timeout", type=int, default=60, help="per-command timeout in seconds")
    p_ref.add_argument("--workers", type=int, default=8, help="concurrent inspect workers")
    p_ref.add_argument("--json", action="store_true", help="emit a JSON summary")
    p_ref.set_defaults(func=_cmd_catalog_refresh)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    if args.command == "catalog" and not getattr(args, "catalog_command", None):
        parser.parse_args(["catalog", "--help"])
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
