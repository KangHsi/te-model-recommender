"""Automatic catalog update before `recommend` (all offline, mock `te` scripts).

Covered:

* te model list unchanged  -> no refresh, bundled snapshot used, no cache write
* te model list changed    -> refresh (list + inspect) writes the user cache atomically
                              and the same recommendation uses the new catalog
* te missing / failing / timeout / malformed JSON -> fail-open, old snapshot used
* explicit --catalog / TE_MODEL_RECOMMENDER_CATALOG -> auto-update skipped
* --no-auto-update and RECOMMENDER_AUTO_UPDATE=0 -> disabled, CLI flag wins
* cache is preferred over the bundled snapshot on the next run
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest

from base import ROOT
from mock_llm import MockOpenAIServer, two_stage_handler

from te_model_recommender import auto_update as au

CLI = [sys.executable, "-m", "te_model_recommender"]

ENV_NAMES = (
    "RECOMMENDER_LLM_MODEL", "OPENAI_MODEL", "RECOMMENDER_LLM_BASE_URL", "OPENAI_BASE_URL",
    "RECOMMENDER_LLM_API_KEY", "OPENAI_API_KEY", "RECOMMENDER_LLM_TIMEOUT",
    "RECOMMENDER_LLM_REASONING_EFFORT", "OPENAI_REASONING_EFFORT",
    "TE_BIN", "TE_MODEL_RECOMMENDER_CATALOG", "TE_MODEL_RECOMMENDER_CACHE_DIR",
    "RECOMMENDER_AUTO_UPDATE", "XDG_CACHE_HOME", "HOME",
)

# A mock `te` binary: `model list` returns the items in $MOCK_TE_DATA, `model
# inspect <slug>` returns the inspect payload from the same file.  It records
# every invocation to $MOCK_TE_LOG so tests can assert which commands ran.
MOCK_TE = r'''#!/usr/bin/env python3
import json, os, sys, time
args = [a for a in sys.argv[1:] if a not in ("--json", "--non-interactive")]
log = os.environ.get("MOCK_TE_LOG")
if log:
    with open(log, "a") as fh:
        fh.write(" ".join(args) + "\n")
data = json.load(open(os.environ.get("MOCK_TE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "te_model_recommender", "data", "catalog.json")))
mode = os.environ.get("MOCK_TE_MODE", "ok")
if args[:2] == ["model", "list"]:
    if mode == "list-sleep":
        time.sleep(float(os.environ.get("MOCK_TE_SLEEP", "5")))
    if mode == "fail":
        sys.stderr.write("network unreachable: token=should-not-leak\n")
        sys.exit(3)
    if mode == "badjson":
        print("not json at all")
        sys.exit(0)
    print(json.dumps({"total": len(data["items"]), "page": 1, "page_size": 100,
                      "items": data["items"]}))
elif args[:2] == ["model", "inspect"]:
    slug = args[2]
    if mode == "inspect-fail":
        sys.stderr.write("inspect boom\n")
        sys.exit(4)
    if mode == "inspect-sleep":
        time.sleep(float(os.environ.get("MOCK_TE_SLEEP", "5")))
    payload = data["inspects"].get(slug)
    if payload is None:
        sys.stderr.write("unknown model\n")
        sys.exit(4)
    print(json.dumps(payload))
else:
    sys.stderr.write("unexpected args: %r\n" % args)
    sys.exit(2)
'''

VIDEO_INTENT = {"output_modality": "video", "task": "text2video",
                "constraints": {"duration_seconds": 5}, "preferences": {}, "summary": "s"}
VIDEO_RANKING = {"recommendations": [
    {"slug": "mock/video", "score": 9.0, "reason": "ok"},
]}
FILE_INTENT = {"output_modality": "file", "task": "three_d_generation",
               "constraints": {}, "preferences": {}, "summary": "3d"}
FILE_RANKING = {"recommendations": [
    {"slug": "mock/seed3d", "score": 9.0, "reason": "3D"},
]}


def _load(path):
    with open(path) as fh:
        return json.load(fh)


def _read(path):
    with open(path) as fh:
        return fh.read()


def _list_item(slug, display_name, summary, outputs, inputs=("text",), provider_count=1,
               vendor_slug="mock", vendor_name="Mock", released_at="2025-01-01"):
    return {"slug": slug, "display_name": display_name, "summary": summary,
            "vendor": {"slug": vendor_slug, "name": vendor_name},
            "input_modalities": list(inputs), "output_modalities": list(outputs),
            "provider_count": provider_count, "released_at": released_at}


def _inspect(slug, display_name, summary, outputs, inputs=("text",), description="",
             pricing_mode="rate_card", ops=None):
    return {
        "slug": slug, "display_name": display_name, "summary": summary,
        "description": description, "vendor": {"slug": "mock", "name": "Mock"},
        "input_modalities": list(inputs), "output_modalities": list(outputs),
        "released_at": "2025-01-01",
        "providers": [{"slug": "std", "display_name": "Standard", "is_default": True,
                       "pricing_mode": pricing_mode, "pricing_detail": {"currency": "USD"},
                       "badges": []}],
        "generation": {"op_task_types": ops or {}},
    }


def _bundled_tiny_catalog():
    """A 2-model snapshot matching the 'unchanged' mock te data."""
    models = [
        {"slug": "mock/one", "display_name": "Mock One",
         "vendor": {"slug": "mock", "name": "Mock"}, "summary": "mock text model",
         "description": "", "input_modalities": ["text"], "output_modalities": ["text"],
         "released_at": "2025-01-01", "provider_count": 1,
         "providers": [{"slug": "std", "display_name": "Standard", "is_default": True,
                        "pricing_mode": "per_million_tokens",
                        "pricing_detail": {"prompt_per_1m": "1", "completion_per_1m": "2"},
                        "badges": []}],
         "generation": {}},
        {"slug": "mock/two", "display_name": "Mock Two",
         "vendor": {"slug": "mock", "name": "Mock"}, "summary": "mock video model",
         "description": "", "input_modalities": ["text"], "output_modalities": ["video"],
         "released_at": "2025-01-01", "provider_count": 1,
         "providers": [{"slug": "std", "display_name": "Standard", "is_default": True,
                        "pricing_mode": "formula", "pricing_detail": {"currency": "USD"},
                        "badges": []}],
         "generation": {}},
        {"slug": "mock/video", "display_name": "Mock Video",
         "vendor": {"slug": "mock", "name": "Mock"}, "summary": "mock video model",
         "description": "", "input_modalities": ["text"], "output_modalities": ["video"],
         "released_at": "2025-01-01", "provider_count": 1,
         "providers": [{"slug": "std", "display_name": "Standard", "is_default": True,
                        "pricing_mode": "formula", "pricing_detail": {"currency": "USD"},
                        "badges": []}],
         "generation": {}},
    ]
    return {
        "schema_version": 1, "generated_at": "2026-01-01T00:00:00+00:00",
        "source": "test", "total": 3, "count": 3, "complete": True,
        "failed_inspects": [], "models": models,
    }


def _unchanged_data():
    return {
        "items": [
            _list_item("mock/one", "Mock One", "mock text model", ["text"]),
            _list_item("mock/two", "Mock Two", "mock video model", ["video"]),
            _list_item("mock/video", "Mock Video", "mock video model", ["video"]),
        ],
        "inspects": {
            "mock/one": _inspect("mock/one", "Mock One", "mock text model", ["text"],
                                 pricing_mode="per_million_tokens"),
            "mock/two": _inspect("mock/two", "Mock Two", "mock video model", ["video"],
                                 pricing_mode="formula"),
            "mock/video": _inspect("mock/video", "Mock Video", "mock video model", ["video"],
                                   pricing_mode="formula"),
        },
    }


def _changed_data():
    """Live catalog added a 3D file model (summary null) and dropped none."""
    data = _unchanged_data()
    data["items"].append(_list_item("mock/seed3d", "Mock 3D", None, ["file"],
                                    inputs=("image",), provider_count=1))
    data["inspects"]["mock/seed3d"] = _inspect(
        "mock/seed3d", "Mock 3D", None, ["file"], inputs=("image",), pricing_mode="formula")
    return data


class AutoUpdateTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="tmr-au-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.te_bin = os.path.join(self.tmp, "te")
        with open(self.te_bin, "w") as fh:
            fh.write(MOCK_TE)
        os.chmod(self.te_bin, 0o755)
        self.cache_dir = os.path.join(self.tmp, "cache")
        self.cache_file = os.path.join(self.cache_dir, "catalog.json")
        self.log = os.path.join(self.tmp, "te.log")
        self.data_path = os.path.join(self.tmp, "data.json")
        self.bundled = os.path.join(self.tmp, "bundled.json")
        with open(self.bundled, "w") as fh:
            json.dump(_bundled_tiny_catalog(), fh)
        self.write_data(_unchanged_data())

    def write_data(self, data):
        with open(self.data_path, "w") as fh:
            json.dump(data, fh)

    def calls(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as fh:
            return [line.strip() for line in fh if line.strip()]

    def env(self, **extra):
        env = dict(os.environ)
        for name in ENV_NAMES:
            env.pop(name, None)
        env.update({
            "HOME": self.tmp,
            "XDG_CACHE_HOME": os.path.join(self.tmp, "xdg-cache"),
            "TE_MODEL_RECOMMENDER_CACHE_DIR": self.cache_dir,
            "TE_BIN": self.te_bin,
            "MOCK_TE_DATA": self.data_path,
            "MOCK_TE_LOG": self.log,
        })
        env.update(extra)
        return env

    def run_cli(self, *args, env=None, cwd=ROOT):
        return subprocess.run(CLI + list(args), capture_output=True, text=True,
                              cwd=cwd, env=env or self.env())

    def recommend(self, prompt, server, *extra, env=None):
        args = ["--catalog", self.bundled, "recommend", prompt, "--json",
                "--llm-base-url", server.base_url, "--llm-api-key", "sk-test"] + list(extra)
        return self.run_cli(*args, env=env)


class RecommendAutoUpdateCliTest(AutoUpdateTestBase):
    def test_up_to_date_rerun_does_not_refresh(self):
        """te list matches the snapshot -> no inspect calls, no cache file, bundled used."""
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            # the bundled snapshot is passed via TE_MODEL_RECOMMENDER_CATALOG so the
            # auto-update path is exercised (explicit --catalog would skip it)
            env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled)
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_size"], 3)
        status = data["catalog_update"]
        self.assertEqual(status["reason"], "up_to_date")
        self.assertTrue(status["checked"])
        self.assertFalse(status["updated"])
        self.assertFalse(os.path.exists(self.cache_file))
        self.assertEqual(self.calls(), ["model list -l 100"])  # no inspect calls
        self.assertEqual(proc.stderr.strip(), "")  # no hint noise when up to date

    def test_changed_list_triggers_refresh_and_uses_cache(self):
        """New model in te list -> inspect refresh, cache written, this run uses it."""
        self.write_data(_changed_data())
        with MockOpenAIServer(two_stage_handler(FILE_INTENT, FILE_RANKING)) as server:
            env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled)
            proc = self.run_cli("recommend", "根据图片生成3D模型", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        status = data["catalog_update"]
        self.assertEqual(status["reason"], "updated")
        self.assertTrue(status["updated"])
        self.assertEqual(status["source"], "env")
        self.assertEqual(status["cache_path"], self.cache_file)
        self.assertEqual(status["added"], ["mock/seed3d"])
        self.assertEqual(status["previous_count"], 3)
        self.assertEqual(status["catalog_size"], 4)
        # the same recommendation already uses the refreshed 3-model catalog
        self.assertEqual(data["catalog_size"], 4)
        self.assertEqual([r["slug"] for r in data["recommendations"]], ["mock/seed3d"])
        self.assertIn("Catalog updated from TE: 3 -> 4 models (1 new)", proc.stderr)
        # refresh ran in the default inspect (list + one inspect per model)
        calls = self.calls()
        # first the light check, then the refresh pipeline (list + one inspect per model)
        self.assertEqual(calls[:2], ["model list -l 100", "model list -l 100"])
        self.assertEqual(sorted(calls[2:]), ["model inspect mock/one", "model inspect mock/seed3d",
                                             "model inspect mock/two", "model inspect mock/video"])
        # cache written atomically: valid JSON, no temp files left, 3 models
        self.assertTrue(os.path.isfile(self.cache_file))
        self.assertEqual([f for f in os.listdir(self.cache_dir) if f.endswith(".tmp")], [])
        cached = _load(self.cache_file)
        self.assertEqual(cached["count"], 4)
        self.assertEqual(cached["complete"], True)
        self.assertEqual(cached["failed_inspects"], [])
        self.assertEqual([m["slug"] for m in cached["models"]],
                         ["mock/one", "mock/seed3d", "mock/two", "mock/video"])
        mode = stat.S_IMODE(os.stat(self.cache_file).st_mode)
        self.assertTrue(mode & stat.S_IRUSR and mode & stat.S_IWUSR)
        # the cache file never contains the "token" line from a failing te call
        self.assertNotIn("should-not-leak", _read(self.cache_file))
        # the 3D model with a null summary is usable: card has empty summary
        ranking_payload = json.loads(server.requests[1]["messages"][1]["content"])
        self.assertEqual([c["slug"] for c in ranking_payload["candidates"]], ["mock/seed3d"])
        card = ranking_payload["candidates"][0]
        self.assertEqual(card["summary"], "")
        self.assertEqual(card["output_modalities"], ["file"])
        self.assertEqual(card["input_modalities"], ["image"])

    def test_next_run_prefers_cache(self):
        """After the cache exists it wins over the bundled snapshot; the check is a no-op."""
        self.write_data(_changed_data())
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled)
            first = self.run_cli("recommend", "生成视频", "--json",
                                 "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                 env=env)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(json.loads(first.stdout)["catalog_size"], 4)
            os.remove(self.log)
            # second run without the env catalog path: cache is loaded and is up to date
            second = self.run_cli("recommend", "生成视频", "--json",
                                  "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                  env=self.env())
        self.assertEqual(second.returncode, 0, second.stderr)
        data = json.loads(second.stdout)
        self.assertEqual(data["catalog_size"], 4)
        self.assertEqual(data["catalog_update"]["reason"], "up_to_date")
        self.assertEqual(data["catalog_update"]["source"], "cache")
        self.assertEqual(self.calls(), ["model list -l 100"])  # only the light check

    def test_explicit_catalog_skips_auto_update(self):
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.recommend("生成视频", server)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        status = data["catalog_update"]
        self.assertEqual(status["reason"], "explicit_catalog")
        self.assertEqual(status["source"], "explicit")
        self.assertFalse(status["checked"])
        self.assertFalse(status["updated"])
        self.assertEqual(self.calls(), [])  # te never invoked
        self.assertFalse(os.path.exists(self.cache_file))

    def test_env_catalog_path_is_checked_but_never_overwritten(self):
        """TE_MODEL_RECOMMENDER_CATALOG points to a custom snapshot: it is the
        baseline for the check, updates go to the user cache, that file stays put."""
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled)
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["catalog_update"]["reason"], "up_to_date")
            self.assertEqual(data["catalog_update"]["source"], "env")
            self.assertEqual(self.calls(), ["model list -l 100"])
            self.assertFalse(os.path.exists(self.cache_file))
            # changed live catalog: the env snapshot is the baseline, cache gets the update
            self.write_data(_changed_data())
            os.remove(self.log)
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_update"]["reason"], "updated")
        self.assertEqual(data["catalog_update"]["source"], "env")
        self.assertEqual(data["catalog_size"], 4)
        self.assertTrue(os.path.isfile(self.cache_file))
        with open(self.bundled) as fh:
            self.assertEqual(json.load(fh)["count"], 3)  # user file unchanged

    def test_no_auto_update_flag_disables_check(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled)
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json", "--no-auto-update",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_update"]["reason"], "disabled")
        self.assertFalse(data["catalog_update"]["enabled"])
        self.assertEqual(self.calls(), [])

    def test_env_auto_update_off_and_cli_precedence(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, RECOMMENDER_AUTO_UPDATE="0")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["catalog_update"]["reason"], "disabled")
            self.assertEqual(self.calls(), [])
            # --auto-update wins over RECOMMENDER_AUTO_UPDATE=0
            proc = self.run_cli("recommend", "生成视频", "--json", "--auto-update",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["catalog_update"]["reason"], "up_to_date")
        self.assertEqual(self.calls(), ["model list -l 100"])
        # and RECOMMENDER_AUTO_UPDATE=1 enables it when the flag is absent
        os.remove(self.log)
        env1 = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, RECOMMENDER_AUTO_UPDATE="1")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env1)
        self.assertEqual(json.loads(proc.stdout)["catalog_update"]["reason"], "up_to_date")

    def test_te_missing_fails_open(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled,
                       TE_BIN=os.path.join(self.tmp, "does-not-exist"))
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        status = data["catalog_update"]
        self.assertEqual(status["reason"], "te_unavailable")
        self.assertFalse(status["updated"])
        self.assertEqual(data["catalog_size"], 3)  # old snapshot still used
        self.assertEqual([r["slug"] for r in data["recommendations"]], ["mock/video"])
        self.assertIn("te CLI not available", proc.stderr)
        self.assertFalse(os.path.exists(self.cache_file))

    def test_te_list_failure_fails_open_without_leaking(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, MOCK_TE_MODE="fail")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        status = json.loads(proc.stdout)["catalog_update"]
        self.assertEqual(status["reason"], "live_check_failed")
        self.assertNotIn("should-not-leak", proc.stderr)
        self.assertNotIn("should-not-leak", proc.stdout)
        self.assertFalse(os.path.exists(self.cache_file))

    def test_te_bad_json_fails_open(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, MOCK_TE_MODE="badjson")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["catalog_update"]["reason"], "live_check_failed")

    def test_te_timeout_fails_open_fast(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, MOCK_TE_MODE="list-sleep",
                       MOCK_TE_SLEEP="2")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--auto-update-timeout", "1",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_update"]["reason"], "live_check_failed")
        self.assertEqual(data["catalog_size"], 3)
        self.assertLess(data["catalog_update"]["elapsed_ms"], 5000)

    def test_inspect_failure_during_refresh_fails_open(self):
        """A changed list whose inspect fan-out fails: the fallback record keeps the
        recommendation working, and an incomplete snapshot is never cached."""
        self.write_data(_changed_data())
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, MOCK_TE_MODE="inspect-fail")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        status = data["catalog_update"]
        # every inspect failed -> list fallback records, complete=false -> no cache
        self.assertEqual(status["reason"], "refresh_failed")
        self.assertTrue(status["checked"])
        self.assertEqual(data["catalog_size"], 3)  # old snapshot still used
        self.assertIn("TE catalog update failed", proc.stderr)
        self.assertFalse(os.path.exists(self.cache_file))
        # diff made it into the status so the reason is actionable
        self.assertEqual(status["diff"]["added"], ["mock/seed3d"])

    def test_inspect_timeout_during_refresh_falls_back_to_list_records(self):
        """A hanging inspect is bounded by the same timeout: the recommendation
        still runs with list-only fallback records and the incomplete snapshot is
        not written to the cache."""
        self.write_data(_changed_data())
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled, MOCK_TE_MODE="inspect-sleep",
                       MOCK_TE_SLEEP="3")
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            start = time.monotonic()
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--auto-update-timeout", "1",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
            elapsed = time.monotonic() - start
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_update"]["reason"], "refresh_failed")
        self.assertIn("incomplete refresh", data["catalog_update"]["detail"])
        self.assertEqual(data["catalog_size"], 3)  # old snapshot still used
        self.assertEqual(data["recommendations"][0]["slug"], "mock/video")
        self.assertLess(elapsed, 6.0)  # bounded by --auto-update-timeout (1s per inspect)
        self.assertFalse(os.path.exists(self.cache_file))  # incomplete -> not cached
        self.assertIn("TE catalog update failed", proc.stderr)

    def test_unwritable_cache_fails_open(self):
        self.write_data(_changed_data())
        # cache dir path is a file -> writing the cache raises OSError
        blocker = os.path.join(self.tmp, "not-a-dir")
        with open(blocker, "w") as fh:
            fh.write("x")
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled,
                       TE_MODEL_RECOMMENDER_CACHE_DIR=blocker)
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频", "--json",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_update"]["reason"], "refresh_failed")
        self.assertEqual(data["catalog_size"], 3)  # old snapshot still used

    def test_corrupt_cache_falls_back_to_bundled(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self.cache_file, "w") as fh:
            fh.write("{not json")
        env = self.env()
        proc = self.run_cli("catalog", "list", "--json", env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_source"], "bundled")
        self.assertEqual(data["catalog_size"], 47)

    def test_human_output_shows_catalog_status(self):
        env = self.env(TE_MODEL_RECOMMENDER_CATALOG=self.bundled)
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = self.run_cli("recommend", "生成视频",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Catalog: 3 models (source=env; up to date with TE)", proc.stdout)
            self.write_data(_changed_data())
            os.remove(self.log)
            proc = self.run_cli("recommend", "生成视频",
                                "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                                env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Catalog: 4 models (source=env; updated from TE, 1 new models)", proc.stdout)
        self.assertIn("Hint: Catalog updated from TE: 3 -> 4 models (1 new)", proc.stdout)

    def test_recommend_help_lists_auto_update_flags(self):
        proc = self.run_cli("recommend", "--help")
        self.assertEqual(proc.returncode, 0)
        for flag in ("--auto-update", "--no-auto-update", "--auto-update-timeout"):
            self.assertIn(flag, proc.stdout)


class AutoUpdateUnitTest(unittest.TestCase):
    def test_diff_detects_added_removed_and_metadata_changes(self):
        old = [{"slug": "a/one", "display_name": "One", "vendor": {"slug": "a", "name": "A"},
                "summary": "", "input_modalities": ["text"], "output_modalities": ["text"],
                "provider_count": 1, "released_at": "2025-01-01"},
               {"slug": "a/two", "display_name": "Two", "vendor": {"slug": "a", "name": "A"},
                "summary": "two", "input_modalities": ["text"], "output_modalities": ["video"],
                "provider_count": 1, "released_at": "2025-01-01"}]
        same = [{"slug": "a/one", "display_name": "One", "vendor": {"slug": "a", "name": "A"},
                 "summary": None, "input_modalities": ["text"], "output_modalities": ["text"],
                 "provider_count": 1, "released_at": "2025-01-01"},
                {"slug": "a/two", "display_name": "Two", "vendor": {"slug": "a", "name": "A"},
                 "summary": "two", "input_modalities": ["text"], "output_modalities": ["video"],
                 "provider_count": 1, "released_at": "2025-01-01"}]
        diff = au.diff_catalog_items(old, same)
        self.assertFalse(diff["changed"])  # None vs "" for summary is not a change
        self.assertEqual(diff["added"], [])
        self.assertEqual(diff["removed"], [])
        self.assertEqual(diff["changed_models"], [])

        modified = json.loads(json.dumps(same))
        modified[1]["provider_count"] = 2
        modified[1]["output_modalities"] = ["video", "file"]
        modified.append({"slug": "a/three", "display_name": "Three", "vendor": {"slug": "a", "name": "A"},
                         "summary": None, "input_modalities": ["image"], "output_modalities": ["file"],
                         "provider_count": 1, "released_at": "2025-03-01"})
        modified = [m for m in modified if m["slug"] != "a/one"]
        diff = au.diff_catalog_items(old, modified)
        self.assertTrue(diff["changed"])
        self.assertEqual(diff["added"], ["a/three"])
        self.assertEqual(diff["removed"], ["a/one"])
        self.assertEqual(diff["changed_models"], ["a/two"])

    def test_env_helpers(self):
        old = os.environ.pop("RECOMMENDER_AUTO_UPDATE", None)
        self.addCleanup(lambda: os.environ.__setitem__("RECOMMENDER_AUTO_UPDATE", old) if old else None)
        os.environ["RECOMMENDER_AUTO_UPDATE"] = "0"
        self.assertFalse(au.env_auto_update_enabled())
        self.assertFalse(au.resolve_auto_update(None))
        self.assertTrue(au.resolve_auto_update(True))  # CLI wins
        os.environ["RECOMMENDER_AUTO_UPDATE"] = "1"
        self.assertTrue(au.env_auto_update_enabled())
        os.environ.pop("RECOMMENDER_AUTO_UPDATE", None)
        self.assertTrue(au.env_auto_update_enabled())  # default on
        # cache dir: explicit env > XDG_CACHE_HOME > ~/.cache
        self.assertEqual(au.cache_dir({"TE_MODEL_RECOMMENDER_CACHE_DIR": "/tmp/x"}),
                         "/tmp/x")
        self.assertEqual(au.cache_dir({"XDG_CACHE_HOME": "/tmp/xdg"}),
                         os.path.join("/tmp/xdg", "te-model-recommender"))
        self.assertEqual(au.cache_dir({"HOME": "/tmp/home"}),
                         os.path.join("/tmp/home", ".cache", "te-model-recommender"))
        self.assertEqual(au.cache_catalog_path({"HOME": "/tmp/home"}),
                         os.path.join("/tmp/home", ".cache", "te-model-recommender", "catalog.json"))

    def test_write_json_atomic_no_partial_file_and_no_tmp_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "catalog.json")
            au.write_json_atomic(path, {"count": 1, "models": []})
            self.assertEqual(_load(path), {"count": 1, "models": []})
            au.write_json_atomic(path, {"count": 2, "models": []})  # overwrite works
            self.assertEqual(_load(path)["count"], 2)
            self.assertEqual([f for f in os.listdir(os.path.dirname(path))
                              if f.startswith(".") or f.endswith(".tmp")], [])

    def test_format_status_hint(self):
        self.assertIsNone(au.format_status_hint({"reason": "up_to_date"}))
        self.assertIsNone(au.format_status_hint({"reason": "disabled"}))
        self.assertIn("Catalog updated from TE: 40 -> 47 models (7 new)",
                      au.format_status_hint({"reason": "updated", "previous_count": 40,
                                              "catalog_size": 47, "added": ["a"] * 7,
                                              "cache_path": "/tmp/c.json"}))
        self.assertIn("te CLI not available",
                      au.format_status_hint({"reason": "te_unavailable", "source": "bundled"}))
        self.assertIn("update failed", au.format_status_hint({"reason": "refresh_failed"}))

    def test_load_catalog_with_source_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundled = _bundled_tiny_catalog()
            explicit = dict(bundled, count=99, models=bundled["models"][:1])
            p = os.path.join(tmp, "explicit.json")
            with open(p, "w") as fh:
                json.dump(explicit, fh)
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            with open(os.path.join(cache, "catalog.json"), "w") as fh:
                json.dump(dict(bundled, count=7), fh)
            saved = {k: os.environ.pop(k, None) for k in
                     ("TE_MODEL_RECOMMENDER_CATALOG", "TE_MODEL_RECOMMENDER_CACHE_DIR")}
            try:
                os.environ["TE_MODEL_RECOMMENDER_CACHE_DIR"] = cache
                cat, source = au.load_catalog_with_source()
                self.assertEqual((source, len(cat)), ("cache", 3))
                os.environ["TE_MODEL_RECOMMENDER_CATALOG"] = p
                cat, source = au.load_catalog_with_source()
                self.assertEqual((source, len(cat)), ("env", 1))
                cat, source = au.load_catalog_with_source(p)
                self.assertEqual((source, len(cat)), ("explicit", 1))
            finally:
                for k, v in saved.items():
                    os.environ.pop(k, None)
                    if v is not None:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
