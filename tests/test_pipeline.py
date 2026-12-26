"""Two-stage LLM pipeline: intent, candidate cards, ranking, anti-hallucination."""

import json
import os
import unittest
from unittest import mock

from base import CatalogTestCase
from mock_llm import MockOpenAIServer, chat_reply, two_stage_handler

from te_model_recommender.llm_client import ChatClient, LLMConfig, LLMError
from te_model_recommender.pipeline import (
    PipelineError,
    allowed_modalities,
    extract_intent,
    normalize_intent,
    rank_candidates,
    recommend_llm,
    reconcile_recommendations,
)


def make_client(server, model="test-model"):
    return ChatClient(LLMConfig(model=model, base_url=server.base_url, api_key="sk-test", timeout=5))


class IntentNormalizationTest(CatalogTestCase):
    def test_normalizes_defaults_and_alternate_keys(self):
        intent = normalize_intent({
            "output_modality": "VIDEO",
            "task": "first_last_frame",
            "constraints": {"duration": 4, "resolution": "4K", "aspect_ratio": "9:16",
                            "input_media": "image", "needs_audio": "true", "camera_motion": "slow"},
            "preferences": {"cost": "cheap", "explicit_models": "Seedance 2.5"},
            "summary": "4s first/last frame video",
            "confidence": 0.9,
        })
        self.assertEqual(intent["output_modality"], "video")
        self.assertEqual(intent["task"], "first_last_frame")
        c = intent["constraints"]
        self.assertEqual(c["duration_seconds"], 4)
        self.assertEqual(c["resolution"], "4K")
        self.assertEqual(c["aspect_ratio"], "9:16")
        self.assertEqual(c["input_media"], ["image"])
        self.assertTrue(c["needs_audio"])
        self.assertFalse(c["long_context"])
        self.assertEqual(c["other"], ["camera_motion=slow"])
        self.assertEqual(intent["preferences"]["cost"], "cheap")
        self.assertEqual(intent["preferences"]["explicit_models"], ["Seedance 2.5"])
        self.assertEqual(intent["extra"], {"confidence": 0.9})

    def test_invalid_modality_raises(self):
        with self.assertRaises(PipelineError):
            normalize_intent({"output_modality": "hologram"})
        with self.assertRaises(PipelineError):
            normalize_intent("not a dict")
        with self.assertRaises(PipelineError):
            normalize_intent({"task": "coding"})

    def test_file_modality_is_accepted(self):
        intent = normalize_intent({"output_modality": "FILE", "task": "three_d_generation"})
        self.assertEqual(intent["output_modality"], "file")
        # unknown modalities stay rejected even with a catalog
        with self.assertRaises(PipelineError):
            normalize_intent({"output_modality": "hologram"}, allowed_modalities=("text", "file"))

    def test_catalog_modalities_are_accepted_dynamically(self):
        allowed = allowed_modalities(self.catalog)
        for modality in ("text", "image", "video", "audio", "embedding", "file"):
            self.assertIn(modality, allowed)
        # a modality that exists in a catalog (known or new) is accepted when allowed
        intent = normalize_intent({"output_modality": "hologram"}, allowed_modalities=("text", "hologram"))
        self.assertEqual(intent["output_modality"], "hologram")
        with self.assertRaises(PipelineError):
            normalize_intent({"output_modality": "hologram"}, allowed_modalities=("text", "file"))


class IntentExtractionTest(CatalogTestCase):
    def test_intent_request_shape(self):
        intent_obj = {"output_modality": "text", "task": "coding",
                      "constraints": {}, "preferences": {}, "summary": "code"}
        with MockOpenAIServer(lambda body, i: chat_reply(json.dumps(intent_obj))) as server:
            client = make_client(server)
            intent = extract_intent(client, "写一段 Python 代码")
            self.assertEqual(intent["output_modality"], "text")
            self.assertEqual(len(server.requests), 1)
            body = server.requests[0]
            self.assertEqual(body["model"], "test-model")
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(body["messages"][0]["role"], "system")
            self.assertEqual(body["messages"][1]["role"], "user")
            self.assertIn("写一段 Python 代码", body["messages"][1]["content"])
            self.assertIn("output_modality", body["messages"][0]["content"])
            self.assertIn("video script", body["messages"][0]["content"])  # hard-negative guidance
            self.assertIn("output_modality", body["messages"][0]["content"])
            self.assertIn("Chinese and English", body["messages"][0]["content"])

    def test_intent_retries_once_on_bad_json(self):
        intent_obj = {"output_modality": "audio", "task": "tts",
                      "constraints": {}, "preferences": {}, "summary": "tts"}
        replies = iter(["oops not json", json.dumps(intent_obj)])

        def handler(body, i):
            return chat_reply(next(replies))

        with MockOpenAIServer(handler) as server:
            client = make_client(server)
            intent = extract_intent(client, "把这段文字转成语音")
            self.assertEqual(intent["output_modality"], "audio")
            self.assertEqual(len(server.requests), 2)

    def test_intent_fenced_json(self):
        intent_obj = {"output_modality": "image", "task": "text2image",
                      "constraints": {"resolution": "4K"}, "preferences": {}, "summary": "poster"}
        content = "```json\n%s\n```" % json.dumps(intent_obj)
        with MockOpenAIServer(lambda body, i: chat_reply(content)) as server:
            intent = extract_intent(make_client(server), "设计一张 4K 海报")
            self.assertEqual(intent["output_modality"], "image")
            self.assertEqual(intent["constraints"]["resolution"], "4K")

    def test_intent_modality_retry_on_invalid_modality(self):
        bad = {"output_modality": "picture", "task": "x"}
        good = {"output_modality": "image", "task": "text2image"}
        replies = iter([json.dumps(bad), json.dumps(good)])
        with MockOpenAIServer(lambda body, i: chat_reply(next(replies))) as server:
            intent = extract_intent(make_client(server), "generate an image")
            self.assertEqual(intent["output_modality"], "image")
            self.assertEqual(len(server.requests), 2)

    def test_intent_invalid_twice_raises(self):
        with MockOpenAIServer(lambda body, i: chat_reply('{"output_modality": "nope"}')) as server:
            with self.assertRaises(PipelineError):
                extract_intent(make_client(server), "x")


class ReconcileTest(CatalogTestCase):
    def test_unknown_slugs_dropped_and_catalog_facts_filled(self):
        candidates = self.catalog.models_by_output("video")
        raw = {"recommendations": [
            {"slug": "made-up/model", "score": 9.9, "reason": "fake"},
            {"slug": "bytedance/seedance-2-5", "score": 9.2, "reason": "reason",
             "display_name": "WRONG NAME", "vendor": "Wrong", "output_modalities": ["text"]},
            {"slug": "google/veo-3.1", "score": "8.5", "reason": "second"},
        ]}
        recs, meta = reconcile_recommendations(raw, candidates, top_k=5)
        self.assertEqual([r["slug"] for r in recs], ["bytedance/seedance-2-5", "google/veo-3.1"])
        self.assertEqual(meta["dropped_unknown_slugs"], ["made-up/model"])
        top = recs[0]
        model = self.catalog.get("bytedance/seedance-2-5")
        self.assertEqual(top["display_name"], model["display_name"])
        self.assertEqual(top["vendor"], model["vendor"]["name"])
        self.assertEqual(top["output_modalities"], model["output_modalities"])
        self.assertEqual(top["score"], 9.2)
        self.assertEqual([r["rank"] for r in recs], [1, 2])
        self.assertEqual(recs[1]["score"], 8.5)

    def test_duplicates_merged_keeps_best_score_and_longest_reason(self):
        candidates = self.catalog.models_by_output("text")
        raw = {"recommendations": [
            {"slug": "deepseek/deepseek-v4.1-flash", "score": 6.0, "reason": "short"},
            {"slug": "deepseek/deepseek-v4.1-flash", "score": 8.0, "reason": "a much longer reason text"},
            {"slug": "zhipu/glm-5.3-flash", "score": 7.0, "reason": "z"},
        ]}
        recs, meta = reconcile_recommendations(raw, candidates, top_k=5)
        self.assertEqual(meta["duplicates_merged"], 1)
        self.assertEqual([r["slug"] for r in recs], ["deepseek/deepseek-v4.1-flash", "zhipu/glm-5.3-flash"])
        self.assertEqual(recs[0]["score"], 8.0)
        self.assertEqual(recs[0]["reason"], "a much longer reason text")

    def test_ties_broken_by_slug(self):
        candidates = self.catalog.models_by_output("text")
        raw = {"recommendations": [
            {"slug": "zhipu/glm-5.4", "score": 7.0, "reason": "b"},
            {"slug": "anthropic/claude-haiku-5-5", "score": 7.0, "reason": "a"},
            {"slug": "deepseek/deepseek-v4.1-flash", "score": 7.0, "reason": "c"},
        ]}
        recs, _ = reconcile_recommendations(raw, candidates, top_k=10)
        self.assertEqual([r["slug"] for r in recs], [
            "anthropic/claude-haiku-5-5", "deepseek/deepseek-v4.1-flash", "zhipu/glm-5.4",
        ])

    def test_top_k_truncation_and_score_clamping(self):
        candidates = self.catalog.models_by_output("text")
        raw = {"recommendations": [
            {"slug": "zhipu/glm-5.4", "score": 12, "reason": "over"},
            {"slug": "anthropic/claude-haiku-5-5", "score": -3, "reason": "under"},
            {"slug": "deepseek/deepseek-v4.1-flash", "score": 5.555, "reason": "mid"},
            {"slug": "zhipu/glm-5.3-flash", "score": 5.1, "reason": "mid2"},
        ]}
        recs, _ = reconcile_recommendations(raw, candidates, top_k=2)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["slug"], "zhipu/glm-5.4")
        self.assertEqual(recs[0]["score"], 10.0)
        self.assertEqual(recs[1]["score"], 5.55)
        # negative clamped too
        recs_all, _ = reconcile_recommendations(raw, candidates, top_k=10)
        under = [r for r in recs_all if r["slug"] == "anthropic/claude-haiku-5-5"][0]
        self.assertEqual(under["score"], 0.0)

    def test_invalid_entries_ignored_and_shape_errors(self):
        candidates = self.catalog.models_by_output("embedding")
        raw = {"recommendations": [
            "garbage", {"slug": "", "score": 3}, {"slug": "openai/text-embedding-3-small", "score": "bad"},
        ]}
        recs, meta = reconcile_recommendations(raw, candidates, top_k=3)
        self.assertEqual([r["slug"] for r in recs], ["openai/text-embedding-3-small"])
        self.assertEqual(recs[0]["score"], 0.0)
        self.assertEqual(meta["invalid_entries"], 2)
        self.assertEqual(meta["missing_scores"], 1)
        with self.assertRaises(PipelineError):
            reconcile_recommendations({"nope": 1}, candidates, 3)
        with self.assertRaises(PipelineError):
            reconcile_recommendations("str", candidates, 3)

    def test_accepts_bare_list(self):
        candidates = self.catalog.models_by_output("embedding")
        recs, _ = reconcile_recommendations(
            [{"slug": "openai/text-embedding-3-large", "score": 8, "reason": "ok"}], candidates, 3)
        self.assertEqual(recs[0]["slug"], "openai/text-embedding-3-large")


class RankCandidatesTest(CatalogTestCase):
    def test_ranking_request_cards_only_for_modality(self):
        intent = {"output_modality": "image", "task": "text2image", "constraints": {}, "preferences": {}, "summary": "poster"}
        ranking = {"recommendations": [{"slug": "google/nano-banana-2.1", "score": 8.0, "reason": "ok"}]}
        with MockOpenAIServer(two_stage_handler(intent, ranking)) as server:
            client = make_client(server)
            candidates = self.catalog.models_by_output("image")
            recs, _ = rank_candidates(client, "设计一张4K海报", intent, candidates, 3)
            self.assertEqual(recs[0]["slug"], "google/nano-banana-2.1")
            body = server.requests[0]
            self.assertEqual(body["messages"][0]["role"], "system")
            self.assertEqual(body["messages"][1]["role"], "user")
            payload = json.loads(body["messages"][1]["content"])
            self.assertEqual(payload["prompt"], "设计一张4K海报")
            self.assertEqual(payload["intent"], intent)
            self.assertEqual(payload["top_k"], 3)
            slugs = [c["slug"] for c in payload["candidates"]]
            self.assertEqual(set(slugs), {m["slug"] for m in candidates})
            # no model from another output modality leaks in
            for card in payload["candidates"]:
                self.assertIn("image", card["output_modalities"])
            self.assertEqual(len(slugs), 7)
            # temperature for ranking
            self.assertGreater(body["temperature"], 0.0)

    def test_ranking_retries_when_all_slugs_unknown(self):
        intent = {"output_modality": "embedding", "task": "embedding"}
        replies = iter([
            json.dumps({"recommendations": [{"slug": "bogus/one", "score": 9, "reason": "x"}]}),
            json.dumps({"recommendations": [{"slug": "openai/text-embedding-3-small", "score": 9, "reason": "good"}]}),
        ])
        with MockOpenAIServer(lambda body, i: chat_reply(next(replies))) as server:
            client = make_client(server)
            recs, _ = rank_candidates(client, "文本向量", intent,
                                      self.catalog.models_by_output("embedding"), 3)
            self.assertEqual(recs[0]["slug"], "openai/text-embedding-3-small")
            self.assertEqual(len(server.requests), 2)

    def test_ranking_raises_after_two_empty_attempts(self):
        intent = {"output_modality": "embedding", "task": "embedding"}
        with MockOpenAIServer(lambda body, i: chat_reply(json.dumps({"recommendations": []}))) as server:
            client = make_client(server)
            with self.assertRaises(PipelineError):
                rank_candidates(client, "文本向量", intent, self.catalog.models_by_output("embedding"), 3)
            self.assertEqual(len(server.requests), 2)

    def test_ranking_empty_candidates_short_circuits(self):
        with MockOpenAIServer(lambda body, i: chat_reply("{}")) as server:
            recs, _ = rank_candidates(make_client(server), "x", {"output_modality": "embedding"}, [], 3)
            self.assertEqual(recs, [])
            self.assertEqual(len(server.requests), 0)


class EndToEndTest(CatalogTestCase):
    def _two_stage(self, intent, ranking):
        server = MockOpenAIServer(two_stage_handler(intent, ranking))
        server.start()
        self.addCleanup(server.stop)
        return server, make_client(server, model="my-llm")

    def test_two_stage_flow_and_output_shape(self):
        intent = {"output_modality": "video", "task": "text2video",
                  "constraints": {"duration_seconds": 30, "aspect_ratio": "9:16", "needs_audio": True},
                  "preferences": {"cost": "balanced"}, "summary": "30s 9:16 talking-head video"}
        ranking = {"recommendations": [
            {"slug": "bytedance/seedance-2-5", "score": 9.2, "reason": "支持 30 秒、9:16 与原生音频生成。"},
            {"slug": "unknown/x", "score": 9.9, "reason": "nope"},
            {"slug": "pixverse/pixverse-v7", "score": 8.4, "reason": "支持 3–60 秒与音频。"},
        ]}
        server, client = self._two_stage(intent, ranking)
        result = recommend_llm("生成一个9:16竖屏口播视频，30秒，带配音", self.catalog, client, top_k=3)
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(result["prompt"], "生成一个9:16竖屏口播视频，30秒，带配音")
        self.assertEqual(result["intent"]["output_modality"], "video")
        self.assertEqual(result["intent"]["constraints"]["duration_seconds"], 30)
        self.assertEqual(result["catalog_size"], 47)
        self.assertEqual(result["llm"], {"model": "my-llm", "base_url": server.base_url,
                                         "timeout": 5.0, "reasoning_effort": None,
                                         "pipeline": "two-stage"})
        self.assertNotIn("sk-test", json.dumps(result))
        slugs = [r["slug"] for r in result["recommendations"]]
        self.assertEqual(slugs, ["bytedance/seedance-2-5", "pixverse/pixverse-v7"])
        self.assertEqual(result["validation"]["dropped_unknown_slugs"], ["unknown/x"])
        self.assertIn("ignored unknown slugs: unknown/x", result["notes"][0])
        for rec in result["recommendations"]:
            self.assertEqual(set(rec.keys()), {"rank", "slug", "display_name", "vendor",
                                               "output_modalities", "score", "reason"})
        # second call carried only the video candidates
        payload2 = json.loads(server.requests[1]["messages"][1]["content"])
        self.assertEqual(len(payload2["candidates"]), 14)
        self.assertTrue(all("video" in c["output_modalities"] for c in payload2["candidates"]))
        self.assertEqual(payload2["intent"]["output_modality"], "video")

    def test_six_modalities_cover_all_47_models(self):
        """Each modality's ranking call receives exactly the models of that modality;
        summed over the six domains every catalog model is reachable."""
        intents = {
            "text": {"output_modality": "text", "task": "general"},
            "image": {"output_modality": "image", "task": "text2image"},
            "video": {"output_modality": "video", "task": "text2video"},
            "audio": {"output_modality": "audio", "task": "tts"},
            "embedding": {"output_modality": "embedding", "task": "embedding"},
            "file": {"output_modality": "file", "task": "three_d_generation"},
        }
        expected = {"text": 19, "image": 7, "video": 14, "audio": 4, "embedding": 2, "file": 1}
        seen = set()
        for modality, intent in intents.items():
            candidates = self.catalog.models_by_output(modality)
            ranking = {"recommendations": [{"slug": candidates[0]["slug"], "score": 5.0, "reason": "ok"}]}
            server, client = self._two_stage(intent, ranking)
            result = recommend_llm("prompt " + modality, self.catalog, client, top_k=3)
            payload2 = json.loads(server.requests[1]["messages"][1]["content"])
            slugs = {c["slug"] for c in payload2["candidates"]}
            self.assertEqual(len(slugs), expected[modality], modality)
            self.assertEqual(slugs, {m["slug"] for m in candidates})
            seen |= slugs
            self.assertEqual(result["intent"]["output_modality"], modality)
        self.assertEqual(len(seen), 47)

    def test_file_modality_recommendation_reaches_seed3d(self):
        intent = {"output_modality": "file", "task": "three_d_generation",
                  "constraints": {}, "preferences": {}, "summary": "3D model from an image"}
        ranking = {"recommendations": [
            {"slug": "bytedance/seed3d-3-0", "score": 9.1, "reason": "支持从图片生成 3D 模型文件。"},
        ]}
        server, client = self._two_stage(intent, ranking)
        result = recommend_llm("根据这张图片生成一个 3D 模型文件", self.catalog, client, top_k=3)
        self.assertEqual(result["intent"]["output_modality"], "file")
        payload2 = json.loads(server.requests[1]["messages"][1]["content"])
        self.assertEqual([c["slug"] for c in payload2["candidates"]], ["bytedance/seed3d-3-0"])
        rec = result["recommendations"][0]
        self.assertEqual(rec["slug"], "bytedance/seed3d-3-0")
        self.assertEqual(rec["display_name"], "Seed 3D 3.0")
        self.assertEqual(rec["output_modalities"], ["file"])
        # the intent prompt mentions the file modality
        system = server.requests[0]["messages"][0]["content"]
        self.assertIn('"file"', system)
        self.assertIn("3D", system)

    def test_hard_negatives_and_bilingual_prompts(self):
        cases = [
            ("帮我写一个视频脚本，分镜文案，30秒", "text", {"needs_audio": False}),
            ("写一个海报文案，广告语，要有冲击力", "text", {}),
            ("分析这张图片里有什么，读这份PDF并总结", "text", {"input_media": ["image"]}),
            ("把这段文字转成语音", "audio", {}),
            ("write a video script for a 30 second ad", "text", {}),
            ("generate a 5 second video at 1080p with audio", "video", {"duration_seconds": 5, "needs_audio": True}),
        ]
        for prompt, modality, extra in cases:
            constraints = {"duration_seconds": None, "input_media": [], "needs_audio": False}
            constraints.update(extra)
            intent = {"output_modality": modality, "task": "detected", "constraints": constraints,
                      "preferences": {}, "summary": "s"}
            candidates = self.catalog.models_by_output(modality)
            ranking = {"recommendations": [{"slug": candidates[0]["slug"], "score": 8.0, "reason": "ok"}]}
            server, client = self._two_stage(intent, ranking)
            result = recommend_llm(prompt, self.catalog, client, top_k=3)
            self.assertEqual(result["intent"]["output_modality"], modality, prompt)
            self.assertEqual(result["intent"]["constraints"]["duration_seconds"],
                             constraints["duration_seconds"], prompt)
            self.assertEqual(result["intent"]["constraints"]["needs_audio"],
                             constraints["needs_audio"], prompt)
            payload2 = json.loads(server.requests[1]["messages"][1]["content"])
            self.assertEqual({c["slug"] for c in payload2["candidates"]},
                             {m["slug"] for m in candidates}, prompt)

    def test_top_k_clamped(self):
        intent = {"output_modality": "embedding", "task": "embedding"}
        ranking = {"recommendations": [
            {"slug": "openai/text-embedding-3-small", "score": 8, "reason": "a"},
            {"slug": "openai/text-embedding-3-large", "score": 7, "reason": "b"},
        ]}
        _, client = self._two_stage(intent, ranking)
        result = recommend_llm("文本向量", self.catalog, client, top_k=0)
        self.assertEqual(len(result["recommendations"]), 1)
        _, client2 = self._two_stage(intent, ranking)
        result = recommend_llm("文本向量", self.catalog, client2, top_k=50)
        self.assertEqual(len(result["recommendations"]), 2)

    def test_llm_http_error_propagates(self):
        def handler(body, i):
            if i == 0:
                return chat_reply(json.dumps({"output_modality": "text", "task": "general"}))
            return (500, {"error": {"message": "boom"}})

        with MockOpenAIServer(handler) as server:
            with self.assertRaises(LLMError) as ctx:
                recommend_llm("写一段文字", self.catalog, make_client(server), top_k=3)
            self.assertIn("500", str(ctx.exception))

    def test_missing_key_raises_configuration_error(self):
        client = ChatClient(LLMConfig(model="m", base_url="http://127.0.0.1:1/v1", api_key=None))
        from te_model_recommender.llm_client import LLMConfigurationError
        with self.assertRaises(LLMConfigurationError):
            recommend_llm("hi", self.catalog, client, top_k=3)

    def test_fenced_and_prose_llm_replies_accepted_end_to_end(self):
        intent = {"output_modality": "audio", "task": "tts"}
        ranking = {"recommendations": [{"slug": "elevenlabs/eleven-v4", "score": 9.0, "reason": "support TTS"}]}
        handler = two_stage_handler(intent, ranking, stage1_prefix="Here is the intent: ",
                                    stage2_prefix="```json\n")
        handler_orig = handler

        def handler2(body, i):
            res = handler_orig(body, i)
            content = res["choices"][0]["message"]["content"]
            if i == 1:
                content = content + "\n```"
            return chat_reply(content)

        with MockOpenAIServer(handler2) as server:
            result = recommend_llm("text to speech", self.catalog, make_client(server), top_k=3)
            self.assertEqual(result["intent"]["output_modality"], "audio")
            self.assertEqual(result["recommendations"][0]["slug"], "elevenlabs/eleven-v4")

    def test_llm_structured_output_is_not_trusted(self):
        intent = {"output_modality": "encoding" if False else "embedding", "task": "embedding"}
        ranking = {"recommendations": [
            {"slug": "openai/text-embedding-3-large", "score": 7.0, "reason": "r",
             "display_name": "HALLUCINATED", "vendor": "Nope", "output_modalities": ["video"], "rank": 99},
        ]}
        _, client = self._two_stage(intent, ranking)
        result = recommend_llm("embedding", self.catalog, client, top_k=3)
        rec = result["recommendations"][0]
        model = self.catalog.get("openai/text-embedding-3-large")
        self.assertEqual(rec["display_name"], model["display_name"])
        self.assertEqual(rec["vendor"], model["vendor"]["name"])
        self.assertEqual(rec["output_modalities"], ["embedding"])
        self.assertEqual(rec["rank"], 1)


class EnvironmentConfigTest(CatalogTestCase):
    def test_recommend_env_fallback_via_pipeline_config(self):
        # LLMConfig.from_env is used by the CLI; verify the fallback chain here
        env = {"RECOMMENDER_LLM_MODEL": "x", "OPENAI_MODEL": "y"}
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = LLMConfig.from_env()
            self.assertEqual(cfg.model, "x")
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "y"}, clear=False):
            os.environ.pop("RECOMMENDER_LLM_MODEL", None)
            cfg = LLMConfig.from_env()
            self.assertEqual(cfg.model, "y")


if __name__ == "__main__":
    unittest.main()
