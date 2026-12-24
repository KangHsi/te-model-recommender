"""te_model_recommender — standalone prompt-based recommender for TokenEase (TE) models.

The package never talks to the TE backend directly; it reads a bundled
catalog snapshot (``data/catalog.json``) that mirrors ``te model list`` and
``te model inspect`` output and can be refreshed with the free, read-only
``te`` CLI commands through ``python3 -m te_model_recommender catalog refresh``.
"""

__version__ = "0.1.0"

from .catalog import Catalog, load_catalog  # noqa: F401
from .engine import recommend  # noqa: F401
from .intent import parse_intent  # noqa: F401

__all__ = ["Catalog", "load_catalog", "parse_intent", "recommend", "__version__"]
