"""te_model_recommender — prompt-based recommender for TokenEase (TE) models.

The recommender asks the user's own OpenAI-compatible LLM to (1) extract the
intent of the prompt and (2) rank and explain the matching models, guided by a
bundled catalog snapshot (``data/catalog.json``) that mirrors the read-only
``te model list`` / ``te model inspect`` output.  Before each recommendation a
light, fail-open check compares the snapshot with the free read-only
``te model list`` output and refreshes a user cache when TE's catalog changed
(``auto_update.py``).  The bundled snapshot can be updated with
``python3 -m te_model_recommender catalog refresh``.
"""

__version__ = "0.3.0"

from .catalog import Catalog, load_catalog  # noqa: F401
from .llm_client import ChatClient, LLMConfig  # noqa: F401
from .pipeline import recommend_llm  # noqa: F401

__all__ = ["Catalog", "ChatClient", "LLMConfig", "load_catalog", "recommend_llm", "__version__"]
