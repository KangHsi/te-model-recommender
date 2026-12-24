"""CLI smoke tests: recommend --json, catalog list --json, catalog refresh."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

from base import ROOT, CatalogTestCase

CLI = [sys.executable, "-m", "te_model_recommender"]


def run_cli(*args, cwd=ROOT):
    proc = subprocess.run(CLI + list(args), capture_output=True, text=True, cwd=cwd)
    return proc


class CliSmokeTest(CatalogTestCase):
    def test_recommend_human(self):
        proc = run_cli("recommend", "写一段Python代码，帮我debug")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("`", proc.stdout)
        self.assertIn("—", proc.stdout)
        self.assertIn("/10", proc.stdout)

    def test_recommend_json(self):
        proc = run_cli("recommend", "生成一个9:16竖屏口播视频，30秒，带配音", "--top-k", "3", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        for key in ("prompt", "intent", "catalog_size", "recommendations"):
            self.assertIn(key, data)
        self.assertEqual(data["catalog_size"], 40)
        self.assertEqual(data["intent"]["output_modality"], "video")
        self.assertEqual(len(data["recommendations"]), 3)
        for rec in data["recommendations"]:
            self.assertEqual(set(rec.keys()), {"rank", "slug", "display_name", "vendor", "output_modalities", "score", "reason"})
        # the JSON must be stable across calls
        proc2 = run_cli("recommend", "生成一个9:16竖屏口播视频，30秒，带配音", "--top-k", "3", "--json")
        self.assertEqual(json.loads(proc.stdout), json.loads(proc2.stdout))

    def test_recommend_top_k(self):
        proc = run_cli("recommend", "写一段Python代码", "--top-k", "1", "--json")
        self.assertEqual(len(json.loads(proc.stdout)["recommendations"]), 1)
        proc = run_cli("recommend", "写一段Python代码", "--top-k", "10", "--json")
        self.assertEqual(len(json.loads(proc.stdout)["recommendations"]), 10)

    def test_catalog_list_json(self):
        proc = run_cli("catalog", "list", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_size"], 40)
        self.assertEqual(len(data["models"]), 40)
        counts = data["output_modalities"]
        self.assertEqual(counts["text"], 19)
        self.assertEqual(counts["video"], 11)
        self.assertEqual(counts["image"], 4)
        self.assertEqual(counts["audio"], 4)
        self.assertEqual(counts["embedding"], 2)

    def test_catalog_list_human(self):
        proc = run_cli("catalog", "list")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[text] 19", proc.stdout)
        self.assertIn("[video] 11", proc.stdout)
        self.assertIn("[image] 4", proc.stdout)
        self.assertIn("[audio] 4", proc.stdout)
        self.assertIn("[embedding] 2", proc.stdout)

    def test_catalog_refresh_with_mock_te(self):
        """catalog refresh works with a fake `te` binary (no network)."""
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = os.path.join(tmp, "te")
            out_path = os.path.join(tmp, "catalog.json")
            mock = r'''#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
if args[:3] == ["model", "list", "-l"]:
    print(json.dumps({"total": 2, "items": [
        {"slug": "mock/one", "display_name": "Mock One", "vendor": {"slug": "mock", "name": "Mock"},
         "summary": "mock text model", "input_modalities": ["text"], "output_modalities": ["text"],
         "provider_count": 1, "released_at": "2025-01-01"},
        {"slug": "mock/two", "display_name": "Mock Two", "vendor": {"slug": "mock", "name": "Mock"},
         "summary": "mock video model", "input_modalities": ["text"], "output_modalities": ["video"],
         "provider_count": 1, "released_at": "2025-02-01"},
    ]}))
elif args[:2] == ["model", "inspect"]:
    slug = args[2]
    if slug == "mock/two":
        sys.stderr.write("boom\n"); sys.exit(4)
    print(json.dumps({
        "slug": "mock/one", "display_name": "Mock One", "vendor": {"slug": "mock", "name": "Mock"},
        "summary": "mock text model", "description": "Mock text model", "input_modalities": ["text"],
        "output_modalities": ["text"], "context_length": 128000, "max_output_tokens": 8192,
        "supports_tool_calling": True, "supports_reasoning": False, "supports_streaming": True,
        "released_at": "2025-01-01", "supported_protocols": ["openai_chat"],
        "recommended_coding_agents": ["codex"], "providers": [
            {"slug": "std", "display_name": "Standard", "is_default": True, "pricing_mode": "per_million_tokens",
             "pricing_detail": {"prompt_per_1m": "1", "completion_per_1m": "2", "currency": "USD"}, "badges": []}],
        "generation": {"op_task_types": {}},
    }))
else:
    sys.exit(2)
'''
            with open(bin_path, "w") as fh:
                fh.write(mock)
            os.chmod(bin_path, 0o755)
            proc = run_cli("catalog", "refresh", "--output", out_path, "--te-bin", bin_path, "--json")
            # incomplete snapshot -> exit code 3, still a valid JSON summary
            self.assertEqual(proc.returncode, 3, proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["count"], 2)
            self.assertEqual(summary["total"], 2)
            self.assertFalse(summary["complete"])
            self.assertEqual(len(summary["failed_inspects"]), 1)
            self.assertEqual(summary["failed_inspects"][0]["slug"], "mock/two")
            with open(out_path) as fh:
                payload = json.load(fh)
            self.assertEqual([m["slug"] for m in payload["models"]], ["mock/one", "mock/two"])
            # the failed model is kept (not silently dropped) and marked
            two = [m for m in payload["models"] if m["slug"] == "mock/two"][0]
            self.assertTrue(two.get("_inspect_failed"))
            self.assertEqual(two["output_modalities"], ["video"])

            # the temp catalog can be used for recommendations (--catalog)
            rec = run_cli("--catalog", out_path, "recommend", "写一段Python代码", "--json")
            self.assertEqual(rec.returncode, 0, rec.stderr)
            data = json.loads(rec.stdout)
            self.assertEqual(data["catalog_size"], 2)

    def test_version_and_help(self):
        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("0.1.0", proc.stdout)
        proc = run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("recommend", proc.stdout)
        self.assertIn("catalog", proc.stdout)


if __name__ == "__main__":
    unittest.main()
