"""Testy fuzji RRF na sztucznych rankingach (bez modelu i bez danych)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from retrievers.base import BaseRetriever, SearchResult
from retrievers.hybrid import HybridRetriever, rrf_fuse


def ranking(*ids):
    return [SearchResult(d, 100.0 - i, i) for i, d in enumerate(ids, start=1)]


class FakeRetriever(BaseRetriever):
    method = "fake"

    def __init__(self, ids):
        self.ids, self.asked_k = ids, None

    def build(self, documents):
        pass

    def search(self, query, k=10):
        self.asked_k = k
        return ranking(*self.ids[:k])


def test_rrf_hand_computed():
    fused = dict(rrf_fuse([ranking("A", "B"), ranking("B", "C")], k_rrf=60))
    assert fused["B"] == pytest.approx(1 / 62 + 1 / 61)  # w obu: pozycja 2 i 1
    assert fused["A"] == pytest.approx(1 / 61)           # tylko w pierwszym -> 0 z drugiego
    assert fused["C"] == pytest.approx(1 / 62)


def test_rrf_uses_position_not_score():
    a = [SearchResult("X", 0.0, 1), SearchResult("Y", 0.0, 2)]  # remis wyników (np. 0 w FAISS)
    assert [d for d, _ in rrf_fuse([a], 60)] == ["X", "Y"]


def test_rrf_ties_deterministic():
    # A: pozycja 1 tylko w pierwszym, B: pozycja 1 tylko w drugim -> remis, rozstrzyga id
    assert [d for d, _ in rrf_fuse([ranking("B"), ranking("A")], 60)] == ["A", "B"]


def test_rrf_duplicate_counted_once():
    fused = dict(rrf_fuse([ranking("A", "A", "B")], 60))
    assert fused["A"] == pytest.approx(1 / 61)


def test_rrf_weights():
    fused = dict(rrf_fuse([ranking("A"), ranking("B")], 60, weights=(2.0, 1.0)))
    assert fused["A"] == pytest.approx(2 / 61) and fused["B"] == pytest.approx(1 / 61)


def test_hybrid_asks_components_for_candidates():
    bm25 = FakeRetriever([f"D{i}" for i in range(100)])
    dense = FakeRetriever([f"D{i}" for i in reversed(range(100))])
    hybrid = HybridRetriever([bm25, dense], k_rrf=60, candidates=50)
    results = hybrid.search("q", k=10)
    assert bm25.asked_k == dense.asked_k == 50  # nie 10
    assert len(results) == 10 and [r.rank for r in results] == list(range(1, 11))


def test_hybrid_rejects_too_few_candidates():
    hybrid = HybridRetriever([FakeRetriever(["A"]), FakeRetriever(["B"])], candidates=5)
    with pytest.raises(ValueError):
        hybrid.search("q", k=10)