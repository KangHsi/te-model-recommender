"""Shared helpers for the test suite (stdlib unittest only)."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class CatalogTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from te_model_recommender.catalog import load_catalog

        cls.catalog = load_catalog()


def has_op(model, op):
    return op in ((model.get("generation") or {}).get("op_task_types") or {})
