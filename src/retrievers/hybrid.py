"""Wariant C: Hybrid - Reciprocal Rank Fusion (RRF) rankingów BM25 i FAISS.

Konfiguracja (rozdz. 3.3 KM1, wartości w config.HybridConfig):
  * z każdej metody pobieramy `candidates` (50) dokumentów
  * fuzja RRF z k_rrf = 60 po identyfikatorze MED-xxx
  * po fuzji zwracamy top-k (10)

Wzór (wagi w = 1 dają klasyczne RRF):
    RRF(d) = sum_r  w_r / (k_rrf + rank_r(d)),   rank liczony od 1

Komponenty NIE są budowane tutaj: hub podaje te same instancje, które ocenia samodzielnie
(create()), więc hybryda używa identycznych indeksów i parametrów co warianty A i B.
"""
from __future__ import annotations

from typing import Sequence

from config import DenseConfig, HybridConfig
from retrievers.base import BaseRetriever, SearchResult


def rrf_fuse(rankings: Sequence[Sequence[SearchResult]], k_rrf: float,
             weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Łączy rankingi metodą RRF. Zwraca [(doc_id, wynik)] malejąco, deterministycznie.

    Decyzje, które łatwo zrobić źle:
      * liczy się POZYCJA na liście (od 1), nie surowy wynik metody - skale BM25 i FAISS
        są nieporównywalne, a przycięte wyniki FAISS mają remisy na 0
      * dokument nieobecny w rankingu dostaje z niego 0 (bez sztucznej "kary" za brak)
      * łączymy po doc_id (MED-xxx), nie po treści - korpus ma 40 duplikatów treści
      * duplikat id w jednym rankingu liczony raz (pierwsza, najlepsza pozycja)
      * remisy RRF są częste (np. pozycja 3 tylko w BM25 i pozycja 3 tylko w FAISS);
        rozstrzygamy je po najlepszej pojedynczej pozycji, potem po id - bez polegania
        na kolejności zbiorów/słowników, która może się różnić między uruchomieniami
    """
    if k_rrf <= 0:
        raise ValueError("k_rrf musi być > 0")
    weights = [1.0] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings):
        raise ValueError(f"{len(weights)} wag dla {len(rankings)} rankingów")

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking, weight in zip(rankings, weights):
        seen: set[str] = set()
        # pozycja z kolejności listy (kontrakt: malejąco wg trafności), nie z pola rank
        for position, result in enumerate(ranking, start=1):
            if result.doc_id in seen:
                continue
            seen.add(result.doc_id)
            scores[result.doc_id] = scores.get(result.doc_id, 0.0) + weight / (k_rrf + position)
            best_rank[result.doc_id] = min(best_rank.get(result.doc_id, position), position)

    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))


class HybridRetriever(BaseRetriever):
    method = "hybrid"

    def __init__(self, retrievers: Sequence[BaseRetriever], k_rrf: float | None = None,
                 candidates: int | None = None, weights: Sequence[float] | None = None):
        cfg = HybridConfig()
        self.retrievers = list(retrievers)
        self.k_rrf = cfg.k_rrf if k_rrf is None else k_rrf
        self.candidates = cfg.candidates if candidates is None else candidates
        self.weights = tuple(cfg.weights if weights is None else weights)
        if self.k_rrf <= 0 or self.candidates < 1:
            raise ValueError("k_rrf musi być > 0, a candidates >= 1")
        if len(self.weights) != len(self.retrievers):
            raise ValueError(f"{len(self.weights)} wag dla {len(self.retrievers)} komponentów")

    @classmethod
    def create(cls, hub, k_rrf: float | None = None, candidates: int | None = None,
               weights: Sequence[float] | None = None, bm25_preprocessing: str | None = None,
               dense_model: str | None = None, dense_use_prefix: bool | None = None,
               dense_device: str | None = None) -> "HybridRetriever":
        cfg, dense_cfg = HybridConfig(), DenseConfig()
        # Klucze muszą być TE SAME co w main.variants(), inaczej hub zbuduje drugą instancję
        # (drugi model w pamięci, drugi indeks BM25) zamiast użyć tej już ocenionej.
        bm25 = hub.get("bm25", preprocessing=bm25_preprocessing or cfg.bm25_preprocessing)
        dense = hub.get(
            "faiss",
            model_name=dense_model or dense_cfg.model_name,
            use_prefix=cfg.dense_use_prefix if dense_use_prefix is None else dense_use_prefix,
            device=dense_device or dense_cfg.device,
        )
        return cls([bm25, dense], k_rrf=k_rrf, candidates=candidates, weights=weights)

    @property
    def name(self) -> str:
        name = f"hybrid-k{self.k_rrf:g}-c{self.candidates}"
        if any(w != 1.0 for w in self.weights):
            name += "-w" + "-".join(f"{w:g}" for w in self.weights)
        return name

    @property
    def params(self) -> dict:
        return {
            "k_rrf": self.k_rrf,
            "candidates": self.candidates,
            "weights": list(self.weights),
            "components": [{"name": r.name, **r.params} for r in self.retrievers],
        }

    def build(self, documents) -> None:
        """Nic do zbudowania: komponenty przychodzą zbudowane z hubu (czas budowy ~0)."""

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        if self.candidates < k:
            # przy candidates < k lista po fuzji może być krótsza niż k -> zaniżone metryki
            raise ValueError(f"candidates ({self.candidates}) musi być >= k ({k})")
        # komponenty pytamy o `candidates`, NIE o k - inaczej fuzja widzi tylko ich top-10
        rankings = [r.search(query, self.candidates) for r in self.retrievers]
        fused = rrf_fuse(rankings, self.k_rrf, self.weights)[:k]  # obcięcie PO fuzji
        return [SearchResult(doc_id, score, rank)
                for rank, (doc_id, score) in enumerate(fused, start=1)]