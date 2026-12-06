from ..config import Settings
from .base import MODES, Hit, SearchIndex

__all__ = ["MODES", "Hit", "SearchIndex", "make_index"]


def make_index(settings: Settings) -> SearchIndex:
    if settings.search_backend == "azure_search":
        from .azure_search import AzureSearchIndex

        return AzureSearchIndex(settings)
    from .memory import MemoryIndex

    return MemoryIndex(settings.index_path)
