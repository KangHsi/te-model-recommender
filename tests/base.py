"""Shared helpers for the test suite (stdlib unittest only)."""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from te_model_recommender.catalog import load_catalog  # noqa: E402


class CatalogTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()

    def assertDomain(self, intent, modality):
        self.assertEqual(intent["output_modality"], modality)

    def rec(self, prompt, top_k=3):
        from te_model_recommender.engine import recommend

        return recommend(prompt, self.catalog, top_k=top_k)

    def top_slugs(self, prompt, top_k=3):
        return [r["slug"] for r in self.rec(prompt, top_k)["recommendations"]]


def has_op(model, op):
    return op in ((model.get("generation") or {}).get("op_task_types") or {})
