"""Metryki @k: nDCG (gradacja ocen, gain liniowy jak w pytrec_eval/BEIR), MRR, HitRate."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from retrievers.base import BaseRetriever, SearchResult


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def hit_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    return float(any(rels.get(d, 0) > 0 for d in ranked[:k]))


@dataclass
class EvalResult:
    method: str
    split: str
    k: int
    n_queries: int
    ndcg: float
    mrr: float
    hit_rate: float
    query_time_s: float
    per_query: dict[str, dict[str, float]] = field(default_factory=dict, repr=False)
    rankings: dict[str, list[SearchResult]] = field(default_factory=dict, repr=False)
    params: dict = field(default_factory=dict)
    build_time_s: float | None = None

    def summary(self) -> dict:
        return {
            "method": self.method, "split": self.split, "n_queries": self.n_queries,
            f"nDCG@{self.k}": round(self.ndcg, 4),
            f"MRR@{self.k}": round(self.mrr, 4),
            f"HitRate@{self.k}": round(self.hit_rate, 4),
            "query_time_s": round(self.query_time_s, 2),
            "build_time_s": None if self.build_time_s is None else round(self.build_time_s, 2),
        }


def evaluate(retriever: BaseRetriever, queries: dict[str, str],
             qrels: dict[str, dict[str, int]], split: str, k: int = 10) -> EvalResult:
    per_query: dict[str, dict[str, float]] = {}
    rankings: dict[str, list[SearchResult]] = {}
    elapsed = 0.0  # sam czas wyszukiwania, bez liczenia metryk
    for qid, text in queries.items():
        rels = qrels.get(qid)
        if not rels:
            continue
        t0 = time.perf_counter()
        results = retriever.search(text, k)
        elapsed += time.perf_counter() - t0
        rankings[qid] = results
        ranked = [r.doc_id for r in results]
        per_query[qid] = {
            "ndcg": ndcg_at_k(ranked, rels, k),
            "mrr": mrr_at_k(ranked, rels, k),
            "hit": hit_at_k(ranked, rels, k),
        }
    n = len(per_query)
    mean = lambda key: sum(v[key] for v in per_query.values()) / n if n else 0.0
    return EvalResult(retriever.name, split, k, n, mean("ndcg"), mean("mrr"),
                      mean("hit"), elapsed, per_query, rankings, retriever.params)