"""Wariant B: FAISS (dense retrieval) - TODO.

Plan wg dokumentu: BAAI/bge-base-en-v1.5 (768d, normalize_embeddings=True), prefiks zapytań
"Represent this sentence for searching relevant passages: ", indeks IndexFlatL2
(EUCLIDEAN_DISTANCE), relevance_score_fn = max(0, 1 - d/sqrt(2)).
"""
from retrievers.base import BaseRetriever


class FaissRetriever(BaseRetriever):
    method = "faiss"
    implemented = False

    def build(self, documents):
        raise NotImplementedError("Wariant B (FAISS) nie jest jeszcze zaimplementowany.")

    def search(self, query, k=10):
        raise NotImplementedError("Wariant B (FAISS) nie jest jeszcze zaimplementowany.")