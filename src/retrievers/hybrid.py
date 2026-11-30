"""Wariant C: Hybrid (RRF) - TODO.

Plan wg dokumentu: 50 kandydatów z BM25 i z FAISS, fuzja RRF (k_rrf=60) po id MED-xxx,
zwracane top-10. Zostanie zbudowany na instancjach retrieverów z hubu (kompozycja),
więc nie będzie duplikował indeksów.
"""
from retrievers.base import BaseRetriever


class HybridRetriever(BaseRetriever):
    method = "hybrid"
    implemented = False

    def build(self, documents):
        raise NotImplementedError("Wariant C (Hybrid/RRF) nie jest jeszcze zaimplementowany.")

    def search(self, query, k=10):
        raise NotImplementedError("Wariant C (Hybrid/RRF) nie jest jeszcze zaimplementowany.")