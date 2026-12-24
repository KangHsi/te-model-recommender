"""Intent parsing: Chinese / English prompts, hard negatives, constraints."""

import unittest

from base import CatalogTestCase

from te_model_recommender.intent import parse_intent


class IntentParsingTest(CatalogTestCase):
    # ---- output domains
    def test_coding_agent_text(self):
        i = parse_intent("写一段Python代码，帮我debug这个报错，需要支持工具调用的agent", self.catalog)
        self.assertEqual(i.output_modality, "text")
        self.assertEqual(i.task, "coding")
        self.assertTrue(i.needs_coding)
        self.assertTrue(i.needs_tool_calling)
        self.assertFalse(i.needs_vision_input)

    def test_reasoning_text(self):
        i = parse_intent("想要一个推理能力最强的模型，解决数学题", self.catalog)
        self.assertEqual(i.output_modality, "text")
        self.assertEqual(i.task, "reasoning")
        self.assertTrue(i.needs_reasoning)
        self.assertTrue(i.preference_quality)

    def test_long_context_text(self):
        i = parse_intent("用长上下文模型总结这份100页的PDF，需要1M上下文", self.catalog)
        self.assertEqual(i.output_modality, "text")
        self.assertTrue(i.long_context)
        self.assertTrue(i.needs_file_input)

    def test_multimodal_understanding(self):
        i = parse_intent("分析这张图片里有什么，读这份PDF并总结", self.catalog)
        self.assertEqual(i.output_modality, "text")
        self.assertEqual(i.task, "multimodal_understanding")
        self.assertTrue(i.needs_vision_input)
        self.assertTrue(i.needs_file_input)

    def test_image_text2image(self):
        i = parse_intent("设计一张4K竖版海报，主题是新品发布会", self.catalog)
        self.assertEqual(i.output_modality, "image")
        self.assertEqual(i.task, "text2image")
        self.assertEqual(i.resolution, "4k")
        self.assertEqual(i.aspect_ratio, "9:16")

    def test_image2image(self):
        i = parse_intent("把这张图的背景换成海滩", self.catalog)
        self.assertEqual(i.output_modality, "image")
        self.assertEqual(i.task, "image2image")
        self.assertIn("image", i.input_media)

    def test_video_text2video_with_constraints(self):
        i = parse_intent("生成一个9:16竖屏口播视频，30秒，带配音", self.catalog)
        self.assertEqual(i.output_modality, "video")
        self.assertEqual(i.task, "text2video")
        self.assertEqual(i.duration_seconds, 30)
        self.assertEqual(i.aspect_ratio, "9:16")
        self.assertTrue(i.needs_audio)

    def test_first_last_frame(self):
        i = parse_intent("生成一段4s的首尾帧过渡视频，从春天到冬天", self.catalog)
        self.assertEqual(i.output_modality, "video")
        self.assertEqual(i.task, "first_last_frame")
        self.assertEqual(i.duration_seconds, 4)
        self.assertIn("first_frame", i.input_media)
        self.assertIn("last_frame", i.input_media)

    def test_reference_video(self):
        i = parse_intent("参考这段视频，生成一个同样风格的视频", self.catalog)
        self.assertEqual(i.output_modality, "video")
        self.assertEqual(i.task, "reference2video")
        self.assertIn("video", i.input_media)

    def test_video_edit(self):
        i = parse_intent("用这段视频做编辑，加一个转场", self.catalog)
        self.assertEqual(i.output_modality, "video")
        self.assertEqual(i.task, "videoedit")
        self.assertIn("video", i.input_media)

    def test_video_extend(self):
        i = parse_intent("把这段视频延长到10秒", self.catalog)
        self.assertEqual(i.output_modality, "video")
        self.assertEqual(i.task, "videoextend")
        self.assertEqual(i.duration_seconds, 10)

    def test_tts(self):
        i = parse_intent("用这段文字做一段TTS配音，中文女声", self.catalog)
        self.assertEqual(i.output_modality, "audio")
        self.assertEqual(i.task, "tts")

    def test_tts_chinese_phrase(self):
        i = parse_intent("把这段文字转成语音", self.catalog)
        self.assertEqual(i.output_modality, "audio")
        self.assertEqual(i.task, "tts")

    def test_embedding_rag(self):
        i = parse_intent("做一个RAG知识库，需要文本向量和语义检索", self.catalog)
        self.assertEqual(i.output_modality, "embedding")
        self.assertEqual(i.task, "embedding")

    # ---- hard negatives
    def test_video_script_is_text(self):
        i = parse_intent("帮我写一个视频脚本，分镜文案，30秒", self.catalog)
        self.assertEqual(i.output_modality, "text")
        self.assertNotEqual(i.task, "videoedit")

    def test_poster_copy_is_text(self):
        i = parse_intent("写一个海报文案，广告语，要有冲击力", self.catalog)
        self.assertEqual(i.output_modality, "text")

    def test_analyze_image_is_text_with_image_input(self):
        i = parse_intent("分析这张图片", self.catalog)
        self.assertEqual(i.output_modality, "text")
        self.assertTrue(i.needs_vision_input)

    def test_english_prompts(self):
        i = parse_intent("write a video script for a 30 second ad", self.catalog)
        self.assertEqual(i.output_modality, "text")
        i = parse_intent("generate an image of a cat, 16:9, 4K", self.catalog)
        self.assertEqual(i.output_modality, "image")
        self.assertEqual(i.aspect_ratio, "16:9")
        self.assertEqual(i.resolution, "4k")
        i = parse_intent("generate a 5 second video at 1080p with audio", self.catalog)
        self.assertEqual(i.output_modality, "video")
        self.assertEqual(i.duration_seconds, 5)
        self.assertEqual(i.resolution, "1080p")
        self.assertTrue(i.needs_audio)

    # ---- constraints & preferences
    def test_duration_formats(self):
        cases = {
            "生成一段4s的视频": 4,
            "生成一段5 秒的视频": 5,
            "生成一段30 seconds video": 30,
            "生成一段30秒的视频": 30,
            "a video of 2.5 seconds": 2.5,
        }
        for prompt, expected in cases.items():
            self.assertEqual(parse_intent(prompt, self.catalog).duration_seconds, expected, prompt)

    def test_resolution_ratio_formats(self):
        i = parse_intent("生成 720p 横屏 16:9 视频", self.catalog)
        self.assertEqual(i.resolution, "720p")
        self.assertEqual(i.aspect_ratio, "16:9")
        i = parse_intent("4K 竖屏海报", self.catalog)
        self.assertEqual(i.resolution, "4k")
        self.assertEqual(i.aspect_ratio, "9:16")
        i = parse_intent("square image 1:1", self.catalog)
        self.assertEqual(i.aspect_ratio, "1:1")

    def test_preferences(self):
        i = parse_intent("推荐最便宜的大模型来翻译英文", self.catalog)
        self.assertTrue(i.preference_cost)
        i = parse_intent("想要一个推理能力最强的模型，解决数学题", self.catalog)
        self.assertTrue(i.preference_quality)
        i = parse_intent("fast low latency model for chat", self.catalog)
        self.assertTrue(i.preference_speed)

    def test_model_and_vendor_mentions(self):
        i = parse_intent("用GPT-6.2做代码助手", self.catalog)
        self.assertIn("openai/gpt-6.2-astra", i.mentioned_models)
        self.assertIn("openai/gpt-6.2-sol", i.mentioned_models)
        i = parse_intent("用 Claude Opus 5.5 写代码", self.catalog)
        self.assertEqual(i.mentioned_models, ["anthropic/claude-opus-5-5"])
        i = parse_intent("用 Seedance 2.5 生成视频", self.catalog)
        self.assertEqual(i.mentioned_models, ["bytedance/seedance-2-5"])
        i = parse_intent("用 DeepSeek 写代码", self.catalog)
        self.assertEqual(i.mentioned_vendors, ["deepseek"])

    def test_long_context_tokens(self):
        i = parse_intent("需要1M上下文的模型", self.catalog)
        self.assertTrue(i.long_context)
        self.assertEqual(i.long_context_tokens, 1_000_000)
        i = parse_intent("long context 200k document", self.catalog)
        self.assertEqual(i.long_context_tokens, 200_000)


if __name__ == "__main__":
    unittest.main()
