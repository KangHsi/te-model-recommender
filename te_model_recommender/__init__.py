"""te_model_recommender — prompt-based recommender for TokenEase (TE) models.

The recommender asks the user's own OpenAI-compatible LLM to (1) extract the
intent of the prompt and (2) rank and explain the matching models, guided by a
bundled catalog snapshot (``data/catalog.json``) that mirrors the read-only
``te model list`` / ``te model inspect`` output.  The snapshot can be updated
with ``python3 -m te_model_recommender catalog refresh``.
"""

__version__ = "0.2.0"

from .catalog import Catalog, load_catalog  # noqa: F401
from .llm_client import ChatClient, LLMConfig  # noqa: F401
from .pipeline import recommend_llm  # noqa: F401

__all__ = ["Catalog", "ChatClient", "LLMConfig", "load_catalog", "recommend_llm", "__version__"]
