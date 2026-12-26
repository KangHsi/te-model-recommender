"""Capability cards: factual, compact, and covering every catalog model."""

import json
import unittest

from base import CatalogTestCase

from te_model_recommender.cards import build_card, build_cards, candidate_models


class CardsTest(CatalogTestCase):
    def test_cards_only_reference_catalog_facts(self):
        card = build_card(self.catalog.get("google/veo-3.1"))
        self.assertEqual(card["slug"], "google/veo-3.1")
        self.assertEqual(card["display_name"], "Veo 3.1")
        self.assertEqual(card["vendor"], "Google")
        self.assertNotIn("supports_tool_calling", card)  # veo has no LLM flags
        self.assertNotIn("context_length", card)
        self.assertIn("ops", card)
        self.assertIn("ops", card)
        self.assertIn("first_last_frame", card["ops"])
        params = " | ".join(card["ops"]["first_last_frame"]["params"])
        self.assertIn("duration", params)
        self.assertIn("aspect_ratio", params)
        self.assertIn("resolution", params)
        self.assertIn("generate_audio", params)
        self.assertIn("first_frame_url", params)
        self.assertIn("last_frame_url", params)
        # veo uses formula pricing, so the pricing summary names the mode
        self.assertIn("formula", card["pricing"])

    def test_card_duration_and_resolution_values(self):
        card = build_card(self.catalog.get("google/veo-3.1"))
        params = card["ops"]["text2video"]["params"]
        duration = [p for p in params if p.startswith("duration ")][0]
        self.assertIn("4", duration)
        self.assertIn("8", duration)
        resolution = [p for p in params if p.startswith("resolution ")][0]
        self.assertIn("4k", resolution.lower())
        ratio = [p for p in params if p.startswith("aspect_ratio ")][0]
        self.assertIn("9:16", ratio)

    def test_card_text_model_has_llm_fields(self):
        card = build_card(self.catalog.get("anthropic/claude-opus-5-5"))
        self.assertEqual(card["context_length"], 200000)
        self.assertEqual(card["max_output_tokens"], 128000)
        self.assertTrue(card["supports_tool_calling"])
        self.assertTrue(card["supports_reasoning"])
        self.assertTrue(card["recommended_coding_agents"])
        self.assertIn("input / $", card["pricing"])
        self.assertNotIn("ops", card)

    def test_card_is_compact(self):
        payload = json.dumps(build_cards(self.catalog.models), ensure_ascii=False)
        # all 47 cards together should stay well under a megabyte
        self.assertLess(len(payload), 900_000)

    def test_cards_cover_every_catalog_model(self):
        seen = set()
        for card in build_cards(self.catalog.models):
            seen.add(card["slug"])
        self.assertEqual(seen, set(self.catalog.slugs()))

    def test_candidate_models_cover_all_output_modalities(self):
        total = 0
        expected = {"text": 19, "image": 7, "video": 14, "audio": 4, "embedding": 2, "file": 1}
        for domain in ("text", "image", "video", "audio", "embedding", "file"):
            models = candidate_models(self.catalog, domain)
            total += len(models)
            self.assertEqual(len(models), expected[domain], domain)
            for m in models:
                self.assertIn(domain, m["output_modalities"])
        self.assertEqual(total, 47)

    def test_card_for_file_modality_and_null_summary_models(self):
        for slug in ("bytedance/seed3d-3-0", "midjourney/midjourney", "minimax/minimax-h3",
                     "minimax/minimax-h3-max", "az8/oxygen", "bytedance/seedream-5-0-pro",
                     "bytedance/seedream-5-5"):
            card = build_card(self.catalog.get(slug))
            self.assertEqual(card["slug"], slug)
            self.assertTrue(card["display_name"])
            self.assertIn("summary", card)
            self.assertIn("description", card)
            self.assertIsInstance(card["summary"], str)
            self.assertIsInstance(card["description"], str)
            self.assertTrue(card["pricing"])
            # JSON serialisable (null summaries never break the ranking payload)
            json.dumps(card, ensure_ascii=False)

    def test_file_modality_candidate_is_seed3d(self):
        models = candidate_models(self.catalog, "file")
        self.assertEqual([m["slug"] for m in models], ["bytedance/seed3d-3-0"])
        card = build_card(models[0])
        self.assertEqual(card["output_modalities"], ["file"])
        self.assertEqual(card["input_modalities"], ["image"])
        self.assertEqual(card["provider_count"], 1)
        self.assertIn("formula", card["pricing"])

    def test_unknown_modality_returns_empty(self):
        self.assertEqual(candidate_models(self.catalog, "hologram"), [])


if __name__ == "__main__":
    unittest.main()
