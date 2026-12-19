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
        SimpleField(name="fingerprint", type=SearchFieldDataType.String),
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

    def add(self, chunks: list[Chunk], vecs: list[list[float]], fingerprints: dict[str, str] | None = None) -> None:
        docs = [
            {
                "id": doc_key(c),
                "content": c.text,
                "source": c.source,
                "page": c.page or 0,
                "n": c.n,
                "fingerprint": None,
                VECTOR_FIELD: v,
            }
            for c, v in zip(chunks, vecs)
        ]
        # One chunk per file carries the fingerprint and goes up after all the others, so an
        # upload that dies halfway leaves the file unmarked and the next ingestion redoes it.
        last = {d["source"]: d for d in docs}
        for source, d in last.items():
            d["fingerprint"] = (fingerprints or {}).get(source)
        marked = {d["id"] for d in last.values()}
        self._upload([d for d in docs if d["id"] not in marked])
        self._upload(list(last.values()))

    def _upload(self, docs: list[dict]) -> None:
        for i in range(0, len(docs), UPLOAD_BATCH):
            results = self._search_client.upload_documents(documents=docs[i : i + UPLOAD_BATCH])
            failed = [r.key for r in results if not r.succeeded]
            if failed:
                raise RuntimeError(f"Azure AI Search rejected {len(failed)} documents, first key: {failed[0]}")

    def fingerprints(self) -> dict[str, str]:
        from azure.core.exceptions import HttpResponseError

        found: dict[str, str] = {}
        try:
            for r in self._search_client.search(search_text="*", select=["source", "fingerprint"]):
                found[r["source"]] = r.get("fingerprint") or found.get(r["source"], "")
        except HttpResponseError as e:
            # 404: no index yet. 400: built before the fingerprint field existed. Either way the
            # caller rebuilds. Anything else (auth, throttling) must not trigger a rebuild.
            if e.status_code in (400, 404):
                return {}
            raise
        return found

    def delete_sources(self, sources: list[str]) -> None:
        for source in sources:
            quoted = source.replace("'", "''")  # OData string literal
            rows = self._search_client.search(search_text="*", filter=f"source eq '{quoted}'", select=["id"])
            keys = [{"id": r["id"]} for r in rows]
            for i in range(0, len(keys), UPLOAD_BATCH):
                results = self._search_client.delete_documents(documents=keys[i : i + UPLOAD_BATCH])
                failed = [r.key for r in results if not r.succeeded]
                if failed:
                    raise RuntimeError(f"Azure AI Search kept {len(failed)} documents of {source}")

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
