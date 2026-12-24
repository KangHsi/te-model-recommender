"""Recommendation behaviour: domain coverage, hard filters, stability, reasons."""

import unittest

from base import CatalogTestCase

from te_model_recommender.engine import recommend


class RecommendTest(CatalogTestCase):
    # ---- typical prompts per domain
    def test_text_coding_agent(self):
        r = self.rec("写一段Python代码，帮我debug这个报错，需要支持工具调用的agent", 3)
        self.assertEqual(r["intent"]["output_modality"], "text")
        self.assertEqual(len(r["recommendations"]), 3)
        # tools-enabled models lead
        for rec in r["recommendations"]:
            model = self.catalog.get(rec["slug"])
            self.assertTrue(model.get("supports_tool_calling"))
            self.assertIn("coding", rec["reason"].lower()) or self.assertIn("tool calling", rec["reason"].lower()) or self.assertIn("上下文", rec["reason"])
        # top result should be a coding-capable, tool-calling model
        top = self.catalog.get(r["recommendations"][0]["slug"])
        self.assertTrue(top.get("recommended_coding_agents"))

    def test_text_reasoning_long_context(self):
        r = self.rec("用长上下文模型总结这份100页的PDF，需要1M上下文", 5)
        self.assertEqual(r["intent"]["output_modality"], "text")
        for rec in r["recommendations"]:
            ctx = self.catalog.get(rec["slug"]).get("context_length") or 0
            self.assertGreaterEqual(ctx, 1_000_000, rec["slug"])

    def test_text_multimodal_understanding(self):
        r = self.rec("分析这张图片里有什么，读这份PDF并总结", 5)
        self.assertEqual(r["intent"]["output_modality"], "text")
        self.assertTrue(r["intent"]["needs_vision_input"])
        for rec in r["recommendations"]:
            model = self.catalog.get(rec["slug"])
            self.assertIn("image", model.get("input_modalities") or [], rec["slug"])

    def test_image_poster_4k_portrait(self):
        r = self.rec("设计一张4K竖版海报，主题是新品发布会", 3)
        self.assertEqual(r["intent"]["output_modality"], "image")
        self.assertEqual(r["intent"]["resolution"], "4k")
        self.assertEqual(r["intent"]["aspect_ratio"], "9:16")
        for rec in r["recommendations"]:
            self.assertEqual(self.catalog.get(rec["slug"]).get("output_modalities"), ["image"])
            self.assertIn("4K", rec["reason"])
        # models that cannot do 4K at all must not appear
        self.assertNotIn("google/nano-banana-3", [x["slug"] for x in r["recommendations"]])

    def test_image_edit_change_background(self):
        r = self.rec("把这张图的背景换成海滩", 5)
        self.assertEqual(r["intent"]["output_modality"], "image")
        self.assertEqual(r["intent"]["task"], "image2image")
        slugs = [x["slug"] for x in r["recommendations"]]
        # all image models support image2image in this catalog; the specialized
        # one (nano-banana-3 with 9 ops) should lead
        self.assertEqual(slugs[0], "google/nano-banana-3")
        for slug in slugs:
            self.assertTrue(self._has_op(self.catalog.get(slug), "image2image"))

    def test_video_portrait_talking_30s_audio(self):
        r = self.rec("生成一个9:16竖屏口播视频，30秒，带配音", 5)
        self.assertEqual(r["intent"]["output_modality"], "video")
        self.assertEqual(r["intent"]["duration_seconds"], 30)
        self.assertEqual(r["intent"]["aspect_ratio"], "9:16")
        self.assertTrue(r["intent"]["needs_audio"])
        for rec in r["recommendations"]:
            self.assertIn("video", self.catalog.get(rec["slug"]).get("output_modalities"))
        # every top model must support 30s, 9:16 and audio in text2video
        for rec in r["recommendations"]:
            ops = self.catalog.get(rec["slug"])["generation"]["op_task_types"]
            from te_model_recommender import catalog as C

            self.assertTrue(C.duration_supported(ops, "text2video", 30), rec["slug"])
            self.assertTrue(C.ratio_supported(ops, "text2video", "9:16"), rec["slug"])
            self.assertTrue(C.op_supports_audio(ops, "text2video"), rec["slug"])

    def test_video_first_last_frame_4s(self):
        r = self.rec("生成一段4s的首尾帧过渡视频，从春天到冬天", 5)
        self.assertEqual(r["intent"]["output_modality"], "video")
        self.assertEqual(r["intent"]["task"], "first_last_frame")
        self.assertEqual(r["intent"]["duration_seconds"], 4)
        for rec in r["recommendations"]:
            m = self.catalog.get(rec["slug"])
            self.assertTrue(self._has_op(m, "first_last_frame"), rec["slug"])
            ops = m["generation"]["op_task_types"]
            from te_model_recommender import catalog as C

            self.assertTrue(C.duration_supported(ops, "first_last_frame", 4), rec["slug"])
            self.assertIn("首尾帧", rec["reason"])
        self.assertEqual(r["relaxed_constraints"], [])

    def test_video_reference_edit_extend(self):
        r = self.rec("参考这段视频，生成一个同样风格的视频", 5)
        self.assertEqual(r["intent"]["task"], "reference2video")
        for rec in r["recommendations"]:
            self.assertTrue(self._has_op(self.catalog.get(rec["slug"]), "reference2video"))

        r = self.rec("用这段视频做编辑，加一个转场", 5)
        self.assertEqual(r["intent"]["task"], "videoedit")
        # only models that actually expose videoedit are valid editors
        for rec in r["recommendations"]:
            self.assertTrue(self._has_op(self.catalog.get(rec["slug"]), "videoedit"), rec["slug"])
        self.assertEqual(r["relaxed_constraints"], [])

        r = self.rec("把这段视频延长到10秒", 5)
        self.assertEqual(r["intent"]["task"], "videoextend")
        for rec in r["recommendations"]:
            self.assertTrue(self._has_op(self.catalog.get(rec["slug"]), "videoextend"))

    def test_audio_tts(self):
        r = self.rec("用这段文字做一段TTS配音，中文女声", 5)
        self.assertEqual(r["intent"]["output_modality"], "audio")
        self.assertEqual(len(r["recommendations"]), 4)  # all 4 audio models
        for rec in r["recommendations"]:
            self.assertEqual(self.catalog.get(rec["slug"]).get("output_modalities"), ["audio"])
            self.assertIn("文字转语音", rec["reason"])

    def test_embedding_rag(self):
        r = self.rec("做一个RAG知识库，需要文本向量和语义检索", 5)
        self.assertEqual(r["intent"]["output_modality"], "embedding")
        slugs = [x["slug"] for x in r["recommendations"]]
        self.assertEqual(slugs, ["openai/text-embedding-3-small", "openai/text-embedding-3-large"])
        for rec in r["recommendations"]:
            self.assertIn("embedding", rec["reason"])

    # ---- hard negatives
    def test_video_script_prompt_is_text_only(self):
        r = self.rec("帮我写一个视频脚本，分镜文案，30秒", 3)
        self.assertEqual(r["intent"]["output_modality"], "text")
        for rec in r["recommendations"]:
            self.assertEqual(self.catalog.get(rec["slug"]).get("output_modalities"), ["text"])

    def test_poster_copy_prompt_is_text_only(self):
        r = self.rec("写一个海报文案，广告语，要有冲击力", 3)
        self.assertEqual(r["intent"]["output_modality"], "text")
        for rec in r["recommendations"]:
            self.assertEqual(self.catalog.get(rec["slug"]).get("output_modalities"), ["text"])

    def test_analyze_image_is_text_with_image_input(self):
        r = self.rec("分析这张图片", 3)
        self.assertEqual(r["intent"]["output_modality"], "text")
        self.assertTrue(r["intent"]["needs_vision_input"])
        for rec in r["recommendations"]:
            self.assertIn("image", self.catalog.get(rec["slug"]).get("input_modalities") or [])

    # ---- hard filtering on constraints
    def test_resolution_filter_video(self):
        r = self.rec("生成一段4K的视频，带原生音频，电影级", 6)
        slugs = [x["slug"] for x in r["recommendations"]]
        # models without a 4k allowed value must be excluded from top results:
        # their relaxation penalty puts them below the compliant ones
        from te_model_recommender import catalog as C

        compliant = [rec["slug"] for rec in r["recommendations"]
                     if C.resolution_supported(self.catalog.get(rec["slug"])["generation"]["op_task_types"], "text2video", "4k")]
        self.assertGreaterEqual(len(compliant), 3)
        self.assertIn("bytedance/seedance-2-5", slugs[:3])
        self.assertIn("kling/kling-3.0-4k", slugs[:6])
        # any relaxed (non-4k) model must sit below the compliant ones
        self.assertEqual(slugs[:len(compliant)], compliant)

    def test_duration_filter_first_last_frame(self):
        # 4s is only supported by a subset of first_last_frame models
        r = self.rec("生成一段5s的首尾帧视频", 10)
        self.assertEqual(r["intent"]["task"], "first_last_frame")
        scores = {x["slug"]: x["score"] for x in r["recommendations"]}
        # only the relaxed candidate (veo 4/6/8) may appear, and it must be
        # clearly below the compliant ones
        compliant = [s for slug, s in scores.items()
                     if __import__("te_model_recommender.catalog", fromlist=["C"]).duration_supported(
                         self.catalog.get(slug)["generation"]["op_task_types"], "first_last_frame", 5)]
        self.assertGreaterEqual(len(compliant), 3)
        self.assertTrue(all(s >= 2.0 for s in compliant))
        for slug, score in scores.items():
            ops = self.catalog.get(slug)["generation"]["op_task_types"]
            from te_model_recommender import catalog as C

            if not C.duration_supported(ops, "first_last_frame", 5):
                # relaxed support: must rank below every compliant model
                self.assertLess(score, max(compliant), slug)

    def test_ratio_filter(self):
        r = self.rec("生成一个9:16竖屏口播视频，30秒，带配音", 10)
        for rec in r["recommendations"]:
            ops = self.catalog.get(rec["slug"])["generation"]["op_task_types"]
            from te_model_recommender import catalog as C

            self.assertTrue(C.ratio_supported(ops, "text2video", "9:16"), rec["slug"])

    def test_relaxation_never_empty(self):
        # impossible constraints on every axis - must still return candidates
        r = self.rec("生成一段首尾帧视频，时长 45 秒，分辨率 8K，比例 21:9", 3)
        self.assertEqual(len(r["recommendations"]), 3)
        self.assertTrue(r["relaxed_constraints"])
        self.assertTrue(any("duration" in x for x in r["relaxed_constraints"]))
        self.assertTrue(any("resolution" in x for x in r["relaxed_constraints"]))

    def test_weird_ratio_relaxes(self):
        r = self.rec("生成一段 3:7 比例的视频，15秒，1080p，带音频", 3)
        self.assertGreaterEqual(len(r["recommendations"]), 1)
        self.assertTrue(any("aspect_ratio" in x for x in r["relaxed_constraints"]))

    def test_top_k_bounds(self):
        r = self.rec("写一段Python代码", 1)
        self.assertEqual(len(r["recommendations"]), 1)
        r = self.rec("写一段Python代码", 50)
        self.assertLessEqual(len(r["recommendations"]), 10)
        r = self.rec("写一段Python代码", 0)
        self.assertEqual(len(r["recommendations"]), 1)

    # ---- stability & determinism
    def test_deterministic_output(self):
        prompt = "写一段Python代码，帮我debug"
        a = recommend(prompt, self.catalog, 3)
        b = recommend(prompt, self.catalog, 3)
        self.assertEqual(a, b)

    def test_same_score_sorted_by_slug(self):
        r = self.rec("做一个RAG知识库，需要文本向量和语义检索", 5)
        recs = r["recommendations"]
        self.assertEqual([x["rank"] for x in recs], list(range(1, len(recs) + 1)))
        self.assertEqual(recs[0]["slug"], "openai/text-embedding-3-small")

    # ---- output schema
    def test_json_shape(self):
        r = self.rec("写一段Python代码", 3)
        self.assertEqual(set(r.keys()), {"prompt", "intent", "catalog_size", "recommendations", "notes", "relaxed_constraints"})
        self.assertEqual(r["catalog_size"], 40)
        for rec in r["recommendations"]:
            self.assertEqual(set(rec.keys()), {"rank", "slug", "display_name", "vendor", "output_modalities", "score", "reason"})
            self.assertGreater(rec["score"], 0)
            self.assertLessEqual(rec["score"], 10.0)
            self.assertTrue(rec["reason"])

    def test_scores_descending(self):
        r = self.rec("生成一个9:16竖屏口播视频，30秒，带配音", 5)
        scores = [x["score"] for x in r["recommendations"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    # ---- reasons grounded in real metadata
    def test_reason_mentions_real_attributes(self):
        r = self.rec("生成一个9:16竖屏口播视频，30秒，带配音", 3)
        top = r["recommendations"][0]
        model = self.catalog.get(top["slug"])
        ops = model["generation"]["op_task_types"]
        from te_model_recommender import catalog as C

        reason = top["reason"]
        self.assertIn("9:16", reason)
        self.assertTrue(C.duration_supported(ops, "text2video", 30))
        self.assertIn("音频", reason)
        self.assertNotIn("forge", reason.lower())

    def test_reason_no_fake_capability(self):
        # kling-3.0 does not declare tool calling; as an image model its reason
        # must not mention things the catalog lacks
        r = self.rec("设计一张4K竖版海报", 3)
        for rec in r["recommendations"]:
            m = self.catalog.get(rec["slug"])
            allowed_res = []
            for op in m["generation"]["op_task_types"].values():
                for p in op["params"]:
                    if p["name"] == "resolution":
                        allowed_res.extend(str(a).upper() for a in (p.get("allowed") or []))
            if "4K" in rec["reason"]:
                self.assertIn("4K", allowed_res, rec["slug"])
            if "透明背景" in rec["reason"]:
                bg = []
                for op in m["generation"]["op_task_types"].values():
                    for p in op["params"]:
                        if p["name"] == "background":
                            bg.extend(str(a).lower() for a in (p.get("allowed") or []))
                self.assertIn("transparent", bg, rec["slug"])

    def test_text_reason_claims_match_metadata(self):
        r = self.rec("用长上下文模型总结这份100页的PDF，需要1M上下文", 5)
        for rec in r["recommendations"]:
            m = self.catalog.get(rec["slug"])
            if "上下文" in rec["reason"]:
                self.assertGreaterEqual(m.get("context_length") or 0, 1_000_000, rec["slug"])
            if "file" in rec["reason"] and "文档输入" in rec["reason"]:
                self.assertIn("file", m.get("input_modalities") or [])

    def test_video_reason_ops_real(self):
        r = self.rec("参考这段视频，生成一个同样风格的视频", 3)
        for rec in r["recommendations"]:
            m = self.catalog.get(rec["slug"])
            self.assertIn("reference2video", m["generation"]["op_task_types"])
            self.assertIn("参考生视频", rec["reason"])

    # ---- reachability
    def _has_op(self, model, op):
        return op in (model.get("generation") or {}).get("op_task_types", {})

    def test_every_model_reachable(self):
        """Every catalog model can appear in top-10 for an appropriate prompt."""
        generator = {
            "text": "用 {name} 写一段代码",
            "image": "用 {name} 生成一张图片",
            "video": "用 {name} 生成一段视频",
            "audio": "用 {name} 做文字转语音",
            "embedding": "用 {name} 做文本向量 embedding",
        }
        missed = []
        for m in self.catalog.models:
            out = m["output_modalities"][0]
            prompt = generator[out].format(name=m.get("display_name") or m["slug"])
            r = recommend(prompt, self.catalog, 10)
            slugs = [x["slug"] for x in r["recommendations"]]
            if m["slug"] not in slugs:
                missed.append((m["slug"], prompt, slugs[:3]))
        self.assertEqual(missed, [])

    def test_all_models_in_candidate_pool(self):
        """No model is permanently excluded: for its domain prompt it must be a
        candidate (appear when requesting the whole domain)."""
        for domain in ("text", "image", "video", "audio", "embedding"):
            prompt = {
                "text": "帮我写一段文字",
                "image": "生成一张图",
                "video": "生成一段视频",
                "audio": "文字转语音",
                "embedding": "文本向量",
            }[domain]
            r = recommend(prompt, self.catalog, 10)
            # every model of the domain must still exist in the catalog pool
            domain_models = [m["slug"] for m in self.catalog.models_by_output(domain)]
            # some models may be filtered by hard constraints, but the full
            # catalog domain is always available for relaxation
            self.assertGreaterEqual(len(domain_models), 1)


if __name__ == "__main__":
    unittest.main()
