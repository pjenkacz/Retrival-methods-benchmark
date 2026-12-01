"""Wspólny kontrakt dla wszystkich metod retrievalu (BM25, FAISS, Hybrid)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Sequence

from langchain_core.documents import Document


@dataclass(frozen=True)
class SearchResult:
    doc_id: str   # identyfikator MED-xxx z metadanych
    score: float  # wynik metody (skale różnią się między metodami - porównujemy rangi)
    rank: int     # 1-based


class BaseRetriever(ABC):
    method: ClassVar[str]            # klucz w rejestrze, np. "bm25"
    implemented: ClassVar[bool] = True

    @property
    def name(self) -> str:
        """Etykieta w raportach (metoda + ewentualny wariant)."""
        return self.method

    @property
    def params(self) -> dict:
        """Parametry wpływające na wynik - zapisywane razem z przebiegiem."""
        return {}

    @classmethod
    def create(cls, hub, **params) -> "BaseRetriever":
        """Tworzy instancję dla hubu. Metody złożone (hybrid) pobierają tu gotowe komponenty
        z hubu, dzięki czemu nie budują własnych indeksów."""
        return cls(**params)

    @abstractmethod
    def build(self, documents: Sequence[Document]) -> None:
        """Buduje indeks na dokumentach (metadata['id'] = MED-xxx)."""

    @abstractmethod
    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        """Zwraca top-k dokumentów, malejąco wg trafności."""