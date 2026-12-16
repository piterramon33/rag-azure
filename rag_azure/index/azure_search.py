"""Azure AI Search backend: one index with a searchable text field and an HNSW vector field.

    vector   -> vector query only
    keyword  -> BM25 full-text query only
    hybrid   -> both in one request; the service fuses them with RRF, and the
                vector query's `weight` sets how much the vector side counts

The clients are injectable so the adapter is tested without a search service.
"""
import hashlib

from ..chunk import Chunk
from ..config import Settings
from .base import Hit, check_mode

VECTOR_FIELD = "vector"
PROFILE = "hnsw-profile"
ALGORITHM = "hnsw"
UPLOAD_BATCH = 500
CANDIDATES = 50


def doc_key(chunk: Chunk) -> str:
    """Document keys only allow letters, digits, '_', '-' and '=', so hash the chunk id."""
    return hashlib.sha1(chunk.id.encode()).hexdigest()


def build_index(name: str, dim: int):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SimpleField(name="source", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="page", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="n", type=SearchFieldDataType.Int32),
        SearchField(
            name=VECTOR_FIELD,
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=dim,
            vector_search_profile_name=PROFILE,
        ),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name=ALGORITHM)],
        profiles=[VectorSearchProfile(name=PROFILE, algorithm_configuration_name=ALGORITHM)],
    )
    return SearchIndex(name=name, fields=fields, vector_search=vector_search)


class AzureSearchIndex:
    def __init__(self, settings: Settings, index_client=None, search_client=None):
        self._name = settings.azure_search_index
        if index_client is None or search_client is None:
            if not (settings.azure_search_endpoint and settings.azure_search_api_key):
                raise RuntimeError("Set AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY (see .env.example).")
            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents import SearchClient
            from azure.search.documents.indexes import SearchIndexClient

            cred = AzureKeyCredential(settings.azure_search_api_key)
            index_client = SearchIndexClient(settings.azure_search_endpoint, cred)
            search_client = SearchClient(settings.azure_search_endpoint, self._name, cred)
        self._index_client = index_client
        self._search_client = search_client

    def reset(self, dim: int) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self._index_client.delete_index(self._name)
        except ResourceNotFoundError:
            pass
        self._index_client.create_index(build_index(self._name, dim))

    def add(self, chunks: list[Chunk], vecs: list[list[float]]) -> None:
        docs = [
            {
                "id": doc_key(c),
                "content": c.text,
                "source": c.source,
                "page": c.page or 0,
                "n": c.n,
                VECTOR_FIELD: v,
            }
            for c, v in zip(chunks, vecs)
        ]
        for i in range(0, len(docs), UPLOAD_BATCH):
            results = self._search_client.upload_documents(documents=docs[i : i + UPLOAD_BATCH])
            failed = [r.key for r in results if not r.succeeded]
            if failed:
                raise RuntimeError(f"Azure AI Search rejected {len(failed)} documents, first key: {failed[0]}")

    def count(self) -> int:
        return self._search_client.get_document_count()

    def search(
        self, text: str, vec: list[float], k: int = 5, mode: str = "hybrid", vector_weight: float = 1.0
    ) -> list[Hit]:
        check_mode(mode)
        vector_queries = None
        if mode != "keyword":
            from azure.search.documents.models import VectorizedQuery

            extra = {"weight": vector_weight} if mode == "hybrid" and vector_weight != 1.0 else {}
            vector_queries = [
                VectorizedQuery(vector=vec, k_nearest_neighbors=max(CANDIDATES, k), fields=VECTOR_FIELD, **extra)
            ]
        results = self._search_client.search(
            search_text=text if mode != "vector" else None,
            vector_queries=vector_queries,
            select=["content", "source", "page", "n"],
            top=k,
        )
        return [
            Hit(Chunk(r["content"], r["source"], r["page"] or None, r["n"]), r["@search.score"])
            for r in results
        ]
