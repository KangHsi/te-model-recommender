"""Catalog coverage: every live TE model must be present and classified."""

import json
import os
import unittest

from base import ROOT, CatalogTestCase


class CatalogCoverageTest(CatalogTestCase):
    def test_catalog_size_is_40(self):
        # the bundled snapshot is the live TE catalog (40 models at time of
        # refresh); if TE adds models this assertion documents the snapshot.
        self.assertEqual(len(self.catalog), 40)

    def test_output_modality_counts(self):
        counts = self.catalog.output_counts()
        self.assertEqual(counts["text"], 19)
        self.assertEqual(counts["video"], 11)
        self.assertEqual(counts["image"], 4)
        self.assertEqual(counts["audio"], 4)
        self.assertEqual(counts["embedding"], 2)
        self.assertEqual(sum(counts[d] for d in ("text", "video", "image", "audio", "embedding")), 40)

    def test_all_models_have_required_fields(self):
        for m in self.catalog.models:
            self.assertTrue(m.get("slug"), m)
            self.assertTrue(m.get("display_name"), m)
            self.assertTrue(m.get("vendor", {}).get("slug"), m)
            self.assertTrue(m.get("output_modalities"), m)
            self.assertTrue(m.get("providers") is not None, m)
            self.assertTrue(m.get("provider_count", 0) >= 1, m)

    def test_snapshot_is_complete_and_has_no_failed_inspects(self):
        self.assertTrue(self.catalog.complete)
        self.assertEqual(self.catalog.failed_inspects, [])
        self.assertEqual(self.catalog.total_from_list, len(self.catalog))

    def test_known_slugs_present(self):
        slugs = set(self.catalog.slugs())
        for slug in (
            "google/veo-3.1", "bytedance/seedance-2-5", "bytedance/seedance-2-6",
            "anthropic/claude-opus-5-5", "openai/gpt-6.2-astra", "google/nano-banana-3",
            "minimax/speech-2.8-turbo", "openai/text-embedding-3-large",
        ):
            self.assertIn(slug, slugs)

    def test_generation_ops_are_kept(self):
        veo = self.catalog.get("google/veo-3.1")
        self.assertTrue(has_op(veo, "first_last_frame"))
        params = {p["name"]: p for p in veo["generation"]["op_task_types"]["first_last_frame"]["params"]}
        self.assertEqual(params["duration"]["allowed"], [4, 6, 8])
        self.assertIn("aspect_ratio", params)
        self.assertIn("resolution", params)

    def test_no_secrets_in_snapshot(self):
        raw = json.dumps(self.catalog.payload)
        for needle in ("api_key", "apiKey", "Authorization", "Bearer ", "sk-"):
            self.assertNotIn(needle, raw)


def has_op(model, op):
    return op in ((model.get("generation") or {}).get("op_task_types") or {})


if __name__ == "__main__":
    unittest.main()
