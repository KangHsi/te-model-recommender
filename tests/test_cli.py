"""CLI tests: recommend (mock LLM endpoint), catalog list, catalog refresh."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

from base import ROOT, CatalogTestCase
from mock_llm import MockOpenAIServer, chat_reply, two_stage_handler

CLI = [sys.executable, "-m", "te_model_recommender"]
LLM_ENV_NAMES = (
    "RECOMMENDER_LLM_MODEL", "OPENAI_MODEL", "RECOMMENDER_LLM_BASE_URL", "OPENAI_BASE_URL",
    "RECOMMENDER_LLM_API_KEY", "OPENAI_API_KEY", "RECOMMENDER_LLM_TIMEOUT",
    "RECOMMENDER_LLM_REASONING_EFFORT", "OPENAI_REASONING_EFFORT",
    # never let a real te CLI or a real cache interfere with the tests
    "TE_BIN", "TE_MODEL_RECOMMENDER_CATALOG", "TE_MODEL_RECOMMENDER_CACHE_DIR",
    "RECOMMENDER_AUTO_UPDATE",
)


def isolated_env(env=None, tmp=None):
    """Base environment for CLI tests: no real te binary, no real user cache."""
    full_env = dict(os.environ)
    for name in LLM_ENV_NAMES:
        full_env.pop(name, None)
    if tmp:
        # a missing te binary and a throwaway cache dir keep tests offline and
        # never depend on the machine's real TE state
        full_env["TE_BIN"] = os.path.join(tmp, "no-such-te-binary")
        full_env["TE_MODEL_RECOMMENDER_CACHE_DIR"] = os.path.join(tmp, "cache")
    if env:
        full_env.update(env)
    return full_env


def run_cli(*args, cwd=ROOT, env=None):
    tmp = tempfile.mkdtemp(prefix="tmr-test-")
    try:
        full_env = isolated_env(env, tmp=tmp)
        return subprocess.run(CLI + list(args), capture_output=True, text=True, cwd=cwd, env=full_env)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def run_cli_json(*args, env=None):
    proc = run_cli(*args, "--json", env=env)
    return proc, (json.loads(proc.stdout) if proc.returncode == 0 and proc.stdout.strip() else None)


VIDEO_INTENT = {
    "output_modality": "video", "task": "text2video",
    "constraints": {"duration_seconds": 30, "aspect_ratio": "9:16", "needs_audio": True},
    "preferences": {"cost": "balanced"}, "summary": "30s 9:16 talking-head video with audio",
}
VIDEO_RANKING = {"recommendations": [
    {"slug": "bytedance/seedance-2-5", "score": 9.2, "reason": "支持 30 秒、9:16 与原生音频生成；价档标准。"},
    {"slug": "bytedance/seedance-2-6", "score": 8.6, "reason": "支持 30 秒、9:16 与原生音频。"},
    {"slug": "pixverse/pixverse-v7", "score": 8.1, "reason": "支持 3–60 秒、9:16 与音频选项。"},
]}
CODE_INTENT = {"output_modality": "text", "task": "coding",
               "constraints": {"long_context": True, "long_context_tokens": 1000000},
               "preferences": {"quality": "max"}, "summary": "debug Python code with an agent"}
CODE_RANKING = {"recommendations": [
    {"slug": "deepseek/deepseek-v4.1-flash", "score": 9.0, "reason": "上下文 1.05M；支持 tool calling；适配 5 种 coding agent；价格低。"},
    {"slug": "zhipu/glm-5.3-flash", "score": 8.6, "reason": "上下文 1.05M；支持 tool calling 与 reasoning；适配 5 种 coding agent。"},
]}


class RecommendCliTest(CatalogTestCase):
    def test_recommend_json_with_mock_llm(self):
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            proc = run_cli("recommend", "生成一个9:16竖屏口播视频，30秒，带配音", "--top-k", "3", "--json",
                           "--llm-model", "mock-llm", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk-test")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            for key in ("prompt", "intent", "catalog_size", "recommendations", "llm"):
                self.assertIn(key, data)
            self.assertEqual(data["catalog_size"], 47)
            self.assertEqual(data["intent"]["output_modality"], "video")
            self.assertEqual(data["intent"]["constraints"]["duration_seconds"], 30)
            self.assertEqual(len(data["recommendations"]), 3)
            self.assertEqual([r["rank"] for r in data["recommendations"]], [1, 2, 3])
            self.assertEqual(data["recommendations"][0]["slug"], "bytedance/seedance-2-5")
            self.assertEqual(data["recommendations"][0]["display_name"], "Seedance 2.5")
            self.assertEqual(data["recommendations"][0]["vendor"], "ByteDance Seed")
            for rec in data["recommendations"]:
                self.assertEqual(set(rec.keys()), {"rank", "slug", "display_name", "vendor",
                                                   "output_modalities", "score", "reason"})
            self.assertEqual(data["llm"]["model"], "mock-llm")
            self.assertEqual(data["llm"]["pipeline"], "two-stage")
            self.assertNotIn("sk-test", proc.stdout)
            self.assertNotIn("sk-test", proc.stderr)
            # two calls: intent then ranking
            self.assertEqual(len(server.requests), 2)
            self.assertEqual(server.requests[0]["model"], "mock-llm")
            self.assertEqual(server.headers[0].get("Authorization"), "Bearer sk-test")
            ranking_payload = json.loads(server.requests[1]["messages"][1]["content"])
            self.assertEqual(len(ranking_payload["candidates"]), 14)
            self.assertEqual(ranking_payload["prompt"], "生成一个9:16竖屏口播视频，30秒，带配音")
            self.assertEqual(ranking_payload["top_k"], 3)
            # output is stable across identical runs (catalog_update.elapsed_ms is
            # a timing field, so it is excluded from the determinism check)
            proc2 = run_cli("recommend", "生成一个9:16竖屏口播视频，30秒，带配音", "--top-k", "3", "--json",
                            "--llm-model", "mock-llm", "--llm-base-url", server.base_url,
                            "--llm-api-key", "sk-test")
            first, second = json.loads(proc.stdout), json.loads(proc2.stdout)
            # timing + temp-path fields are per-run; everything else is stable
            for run in (first, second):
                for key in ("elapsed_ms", "detail"):
                    run["catalog_update"].pop(key, None)
            self.assertEqual(first, second)

    def test_recommend_human_output_with_mock_llm(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            proc = run_cli("recommend", "写一段Python代码，帮我debug这个报错", "--top-k", "2",
                           "--llm-model", "mock-llm", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk-test")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Intent: output_modality=text task=coding", proc.stdout)
            self.assertIn("LLM: mock-llm @", proc.stdout)
            self.assertIn("1. `deepseek/deepseek-v4.1-flash` (Deepseek V4.1 Flash) — 9.00/10", proc.stdout)
            self.assertIn("2. `zhipu/glm-5.3-flash`", proc.stdout)
            self.assertIn("/10 —", proc.stdout)

    def test_recommend_env_configuration(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            env = {
                "RECOMMENDER_LLM_MODEL": "env-llm",
                "RECOMMENDER_LLM_BASE_URL": server.base_url,
                "RECOMMENDER_LLM_API_KEY": "sk-env",
            }
            proc, data = run_cli_json("recommend", "写一段Python代码", env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(data["llm"]["model"], "env-llm")
            self.assertEqual(server.requests[0]["model"], "env-llm")
            self.assertEqual(server.headers[0].get("Authorization"), "Bearer sk-env")

    def test_flag_overrides_env(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            env = {
                "RECOMMENDER_LLM_MODEL": "env-llm",
                "RECOMMENDER_LLM_BASE_URL": "http://127.0.0.1:1/v1",
                "RECOMMENDER_LLM_API_KEY": "sk-env",
            }
            proc, data = run_cli_json("recommend", "写一段Python代码", "--llm-model", "flag-llm",
                                      "--llm-base-url", server.base_url, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(data["llm"]["model"], "flag-llm")
            self.assertEqual(server.requests[0]["model"], "flag-llm")
            # key still from env
            self.assertEqual(server.headers[0].get("Authorization"), "Bearer sk-env")

    def test_openai_fallback_env(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            env = {"OPENAI_MODEL": "openai-env-llm", "OPENAI_BASE_URL": server.base_url,
                   "OPENAI_API_KEY": "sk-openai"}
            proc, data = run_cli_json("recommend", "写一段Python代码", env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(data["llm"]["model"], "openai-env-llm")
            self.assertEqual(server.headers[0].get("Authorization"), "Bearer sk-openai")

    def test_missing_api_key_clear_error(self):
        proc = run_cli("recommend", "写一段Python代码", "--json")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("No LLM API key configured", proc.stderr)
        self.assertIn("--llm-api-key", proc.stderr)
        self.assertIn("OPENAI_API_KEY", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_http_error_clear_error(self):
        with MockOpenAIServer(lambda body, i: (401, {"error": {"message": "invalid api key"}})) as server:
            proc = run_cli("recommend", "写一段Python代码", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk-bad", "--llm-timeout", "5")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("HTTP 401", proc.stderr)

    def test_invalid_llm_json_clear_error(self):
        with MockOpenAIServer(lambda body, i: chat_reply("not json at all")) as server:
            proc = run_cli("recommend", "写一段Python代码", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk", "--llm-timeout", "5")
            self.assertEqual(proc.returncode, 1)
            self.assertIn("error:", proc.stderr)

    def test_top_k_option(self):
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, VIDEO_RANKING)) as server:
            args = ["recommend", "生成视频", "--llm-base-url", server.base_url, "--llm-api-key", "sk"]
            proc, data = run_cli_json(*args, "--top-k", "1")
            self.assertEqual(len(data["recommendations"]), 1)
            proc, data = run_cli_json(*args, "--top-k", "10")
            self.assertEqual(len(data["recommendations"]), 3)  # only 3 returned by the mock LLM

    def test_unknown_slug_is_ignored_with_note(self):
        ranking = {"recommendations": [
            {"slug": "not/a-real-model", "score": 10, "reason": "nope"},
            {"slug": "bytedance/seedance-2-5", "score": 9.0, "reason": "ok"},
        ]}
        with MockOpenAIServer(two_stage_handler(VIDEO_INTENT, ranking)) as server:
            proc, data = run_cli_json("recommend", "生成视频", "--llm-base-url", server.base_url,
                                      "--llm-api-key", "sk")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual([r["slug"] for r in data["recommendations"]], ["bytedance/seedance-2-5"])
            self.assertTrue(any("not/a-real-model" in n for n in data["notes"]))
            self.assertEqual(data["validation"]["dropped_unknown_slugs"], ["not/a-real-model"])

    def test_recommend_json_reports_reasoning_effort(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            proc = run_cli("recommend", "写一段Python代码", "--json", "--llm-model", "mock-llm",
                           "--llm-base-url", server.base_url, "--llm-api-key", "sk",
                           "--llm-reasoning-effort", "high")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["llm"]["reasoning_effort"], "high")
            # both LLM calls (intent and ranking) carry reasoning_effort
            self.assertEqual(len(server.requests), 2)
            for body in server.requests:
                self.assertEqual(body.get("reasoning_effort"), "high")

    def test_recommend_without_reasoning_effort_omits_field(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            proc = run_cli("recommend", "写一段Python代码", "--json", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertIsNone(data["llm"]["reasoning_effort"])
            for body in server.requests:
                self.assertNotIn("reasoning_effort", body)

    def test_reasoning_effort_env_precedence(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            base_env = {"RECOMMENDER_LLM_BASE_URL": server.base_url, "RECOMMENDER_LLM_API_KEY": "sk"}
            # RECOMMENDER_LLM_REASONING_EFFORT
            proc, data = run_cli_json("recommend", "写一段Python代码",
                                      env=dict(base_env, RECOMMENDER_LLM_REASONING_EFFORT="low"))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(data["llm"]["reasoning_effort"], "low")
            self.assertEqual(server.requests[-1].get("reasoning_effort"), "low")
            # OPENAI_REASONING_EFFORT fallback
            proc, data = run_cli_json("recommend", "写一段Python代码",
                                      env=dict(base_env, OPENAI_REASONING_EFFORT="medium"))
            self.assertEqual(data["llm"]["reasoning_effort"], "medium")
            self.assertEqual(server.requests[-1].get("reasoning_effort"), "medium")
            # flag overrides env
            proc, data = run_cli_json("recommend", "写一段Python代码", "--llm-reasoning-effort", "high",
                                      env=dict(base_env, RECOMMENDER_LLM_REASONING_EFFORT="low",
                                               OPENAI_REASONING_EFFORT="low"))
            self.assertEqual(data["llm"]["reasoning_effort"], "high")
            self.assertEqual(server.requests[-1].get("reasoning_effort"), "high")
            # explicit "off" disables the field even when env is set
            proc, data = run_cli_json("recommend", "写一段Python代码", "--llm-reasoning-effort", "off",
                                      env=dict(base_env, RECOMMENDER_LLM_REASONING_EFFORT="high"))
            self.assertIsNone(data["llm"]["reasoning_effort"])
            self.assertNotIn("reasoning_effort", server.requests[-1])

    def test_invalid_reasoning_effort_errors_with_exit_code_2(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            proc = run_cli("recommend", "写一段Python代码", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk", "--llm-reasoning-effort", "extreme")
            self.assertEqual(proc.returncode, 2)
            self.assertIn("Invalid reasoning effort", proc.stderr)
            self.assertIn("--llm-reasoning-effort", proc.stderr)
            self.assertIn("low", proc.stderr)
            self.assertEqual(proc.stdout, "")
            self.assertEqual(len(server.requests), 0)
            # invalid value from the environment is also a clear error
            proc = run_cli("recommend", "写一段Python代码", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk",
                           env={"RECOMMENDER_LLM_REASONING_EFFORT": "super"})
            self.assertEqual(proc.returncode, 2)
            self.assertIn("Invalid reasoning effort", proc.stderr)

    def test_recommend_human_shows_reasoning_effort(self):
        with MockOpenAIServer(two_stage_handler(CODE_INTENT, CODE_RANKING)) as server:
            proc = run_cli("recommend", "写一段Python代码", "--llm-base-url", server.base_url,
                           "--llm-api-key", "sk", "--llm-model", "mock-llm",
                           "--llm-reasoning-effort", "high")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("LLM: mock-llm @", proc.stdout)
            self.assertIn("(reasoning_effort=high)", proc.stdout)

    def test_recommend_help_lists_reasoning_effort(self):
        proc = run_cli("recommend", "--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--llm-reasoning-effort", proc.stdout)

    def test_empty_prompt_errors(self):
        proc = run_cli("recommend", "   ", "--llm-api-key", "sk")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("prompt is empty", proc.stderr)


class CatalogCliTest(CatalogTestCase):
    def test_catalog_list_json(self):
        proc = run_cli("catalog", "list", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["catalog_size"], 47)
        self.assertEqual(len(data["models"]), 47)
        counts = data["output_modalities"]
        self.assertEqual(counts["text"], 19)
        self.assertEqual(counts["video"], 14)
        self.assertEqual(counts["image"], 7)
        self.assertEqual(counts["audio"], 4)
        self.assertEqual(counts["embedding"], 2)
        self.assertEqual(counts["file"], 1)
        self.assertEqual(sum(counts.values()), 47)

    def test_catalog_list_human(self):
        proc = run_cli("catalog", "list")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[text] 19", proc.stdout)
        self.assertIn("[video] 14", proc.stdout)
        self.assertIn("[image] 7", proc.stdout)
        self.assertIn("[audio] 4", proc.stdout)
        self.assertIn("[embedding] 2", proc.stdout)
        self.assertIn("[file] 1", proc.stdout)
        self.assertIn("Output modalities: text=19, image=7, video=14, audio=4, embedding=2, file=1",
                      proc.stdout)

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
            two = [m for m in payload["models"] if m["slug"] == "mock/two"][0]
            self.assertTrue(two.get("_inspect_failed"))
            self.assertEqual(two["output_modalities"], ["video"])

            # the temp catalog can be used for recommendations (--catalog)
            intent_obj = {"output_modality": "text", "task": "coding", "constraints": {},
                          "preferences": {}, "summary": "code"}
            ranking_obj = {"recommendations": [
                {"slug": "mock/one", "score": 8.5, "reason": "mock text model"},
            ]}
            with MockOpenAIServer(two_stage_handler(intent_obj, ranking_obj)) as server:
                proc = run_cli("--catalog", out_path, "recommend", "写一段Python代码", "--json",
                               "--llm-base-url", server.base_url, "--llm-api-key", "sk")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                data = json.loads(proc.stdout)
                self.assertEqual(data["catalog_size"], 2)
                payload2 = json.loads(server.requests[1]["messages"][1]["content"])
                self.assertEqual([c["slug"] for c in payload2["candidates"]], ["mock/one"])

    def test_version_and_help(self):
        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("0.3.0", proc.stdout)
        proc = run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("recommend", proc.stdout)
        self.assertIn("catalog", proc.stdout)
        proc = run_cli("recommend", "--help")
        self.assertEqual(proc.returncode, 0)
        for flag in ("--llm-model", "--llm-base-url", "--llm-api-key", "--llm-timeout", "--top-k", "--json"):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main()
