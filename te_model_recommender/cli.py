"""Command-line interface for te_model_recommender.

Usage::

    python3 -m te_model_recommender recommend "<prompt>" [--top-k 3] [--json]
    python3 -m te_model_recommender catalog list [--json]
    python3 -m te_model_recommender catalog refresh [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .catalog import OUTPUT_DOMAINS, load_catalog
from .catalog_refresh import TeCliError, refresh_catalog
from .engine import recommend


def _print_human_recommend(result: Dict[str, Any]) -> None:
    intent = result["intent"]
    print("Prompt: %s" % result["prompt"])
    print("Intent: output_modality=%s task=%s" % (intent.get("output_modality"), intent.get("task")), end="")
    extras = []
    if intent.get("duration_seconds") is not None:
        extras.append("duration=%ss" % intent["duration_seconds"])
    if intent.get("resolution"):
        extras.append("resolution=%s" % intent["resolution"])
    if intent.get("aspect_ratio"):
        extras.append("aspect_ratio=%s" % intent["aspect_ratio"])
    if intent.get("input_media"):
        extras.append("input_media=%s" % ",".join(intent["input_media"]))
    if intent.get("needs_audio"):
        extras.append("needs_audio")
    if intent.get("long_context"):
        extras.append("long_context")
    if intent.get("needs_tool_calling"):
        extras.append("tool_calling")
    if intent.get("needs_reasoning"):
        extras.append("reasoning")
    if intent.get("needs_coding"):
        extras.append("coding")
    if intent.get("needs_vision_input"):
        extras.append("vision_input")
    if intent.get("needs_file_input"):
        extras.append("file_input")
    if intent.get("mentioned_models"):
        extras.append("model=%s" % ",".join(intent["mentioned_models"]))
    if intent.get("mentioned_vendors"):
        extras.append("vendor=%s" % ",".join(intent["mentioned_vendors"]))
    if extras:
        print("  " + " ".join(extras))
    else:
        print()
    if result.get("relaxed_constraints"):
        print("Relaxed: %s" % "; ".join(result["relaxed_constraints"]))
    print("Catalog: %d models" % result["catalog_size"])
    print()
    for rec in result["recommendations"]:
        print("%d. `%s` (%s) — %.2f/10 — %s" % (
            rec["rank"], rec["slug"], rec["display_name"], rec["score"], rec["reason"]))
    if result.get("notes") and not result.get("relaxed_constraints"):
        pass


def _print_human_catalog(catalog: Any) -> None:
    stats = catalog.stats()
    print("Catalog: %d models (complete=%s, generated_at=%s)" % (
        stats["catalog_size"], stats["complete"], stats["generated_at"]))
    print("Output modalities: %s" % ", ".join(
        "%s=%d" % (k, stats["output_modalities"].get(k, 0)) for k in OUTPUT_DOMAINS))
    if stats.get("failed_inspects"):
        print("WARNING: %d model inspect(s) failed:" % len(stats["failed_inspects"]))
        for f in stats["failed_inspects"]:
            print("  - %s: %s" % (f.get("slug"), f.get("error")))
    print()
    for domain in OUTPUT_DOMAINS:
        models = catalog.models_by_output(domain)
        if not models:
            continue
        print("[%s] %d" % (domain, len(models)))
        for m in sorted(models, key=lambda x: x["slug"]):
            print("  - %-36s %-24s %-12s" % (
                m["slug"], m.get("display_name") or "", (m.get("vendor") or {}).get("slug") or ""))
        print()


def _cmd_recommend(args: argparse.Namespace) -> int:
    catalog = load_catalog(args.catalog)
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("error: prompt is empty", file=sys.stderr)
        return 2
    result = recommend(prompt, catalog, top_k=args.top_k)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_human_recommend(result)
    return 0


def _cmd_catalog_list(args: argparse.Namespace) -> int:
    catalog = load_catalog(args.catalog)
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
    counts: Dict[str, int] = {d: 0 for d in OUTPUT_DOMAINS}
    for m in payload["models"]:
        for mod in m.get("output_modalities") or []:
            counts[mod] = counts.get(mod, 0) + 1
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
        print("Output modalities: %s" % ", ".join("%s=%d" % (k, counts.get(k, 0)) for k in OUTPUT_DOMAINS))
        if summary["failed_inspects"]:
            print("WARNING: incomplete snapshot; failed inspects:")
            for f in summary["failed_inspects"]:
                print("  - %s: %s" % (f.get("slug"), f.get("error")))
    return 0 if payload["complete"] else 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="te-model-recommend",
        description="Recommend TokenEase (TE) models for a prompt, with reasons.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("--catalog", default=None, help="path to a catalog snapshot JSON (default: bundled)")
    sub = parser.add_subparsers(dest="command")

    p_rec = sub.add_parser("recommend", help="recommend models for a prompt")
    p_rec.add_argument("prompt", nargs="+", help="user prompt (Chinese or English)")
    p_rec.add_argument("--top-k", type=int, default=3, help="number of recommendations (1-10, default 3)")
    p_rec.add_argument("--json", action="store_true", help="emit structured JSON")
    p_rec.set_defaults(func=_cmd_recommend)

    p_cat = sub.add_parser("catalog", help="inspect or refresh the bundled catalog")
    cat_sub = p_cat.add_subparsers(dest="catalog_command")

    p_list = cat_sub.add_parser("list", help="list all catalog models by output modality")
    p_list.add_argument("--json", action="store_true", help="emit structured JSON")
    p_list.set_defaults(func=_cmd_catalog_list)

    p_ref = cat_sub.add_parser("refresh", help="refresh the catalog snapshot via the free TE CLI")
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
