"""Jeden punkt wejścia: te same dane, wszystkie metody retrievalu."""
from __future__ import annotations

import time

from evaluation import EvalResult, evaluate
from data import NFCorpusData
from retrievers import REGISTRY, get_class, implemented_methods
from retrievers.base import BaseRetriever, SearchResult


class RetrievalHub:
    def __init__(self, data: NFCorpusData):
        self.data = data
        self._cache: dict[tuple, BaseRetriever] = {}
        self._build_times: dict[BaseRetriever, float] = {}

    def get(self, method: str, **params) -> BaseRetriever:
        """Zwraca zbudowany retriever (indeks budowany raz na dane+parametry)."""
        key = (method, tuple(sorted(params.items())))
        if key not in self._cache:
            cls = get_class(method)
            if not cls.implemented:
                raise NotImplementedError(f"Metoda '{method}' nie jest jeszcze zaimplementowana.")
            retriever = cls.create(self, **params)
            t0 = time.perf_counter()
            retriever.build(self.data.documents)
            self._build_times[retriever] = time.perf_counter() - t0
            self._cache[key] = retriever
        return self._cache[key]

    def search(self, method: str, query: str, k: int = 10, **params) -> list[SearchResult]:
        return self.get(method, **params).search(query, k)

    def evaluate(self, method: str, split: str = "test", k: int = 10, **params) -> EvalResult:
        retriever = self.get(method, **params)
        result = evaluate(retriever, self.data.eval_queries(split), self.data.qrels[split], split, k)
        result.build_time_s = self._build_times[retriever]
        return result

    @staticmethod
    def available() -> list[str]:
        return implemented_methods()

    @staticmethod
    def planned() -> list[str]:
        return [m for m in REGISTRY if m not in implemented_methods()]