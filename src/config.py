"""Centralna konfiguracja eksperymentu (wartości początkowe z dokumentu KM1)."""
from dataclasses import dataclass

# Oficjalny podział BEIR; nazwy splitów w HF (BeIR/nfcorpus-qrels) różnią się dla dev.
SPLIT_TO_HF = {"train": "train", "dev": "validation", "test": "test"}

TOP_K = 10  # metryki @10


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.2   # standard Lucene/Elasticsearch (rank_bm25 domyślnie 1.5 -> ustawiamy jawnie)
    b: float = 0.75   # wartość domyślna
    preprocessing: str = "default"  # "default" (wariant A) | "stemmed" (wariant C)