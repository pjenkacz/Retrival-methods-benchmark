"""Centralna konfiguracja eksperymentu (wartości początkowe z dokumentu KM1)."""
from dataclasses import dataclass
from pathlib import Path

# Oficjalny podział BEIR; nazwy splitów w HF (BeIR/nfcorpus-qrels) różnią się dla dev.
SPLIT_TO_HF = {"train": "train", "dev": "validation", "test": "test"}

TOP_K = 10  # metryki @10

ROOT_DIR = Path(__file__).resolve().parent.parent  # katalog główny repo
INDEX_DIR = ROOT_DIR / "indexes"                   # zapisane indeksy FAISS (w .gitignore)


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.2   # standard Lucene/Elasticsearch (rank_bm25 domyślnie 1.5 -> ustawiamy jawnie)
    b: float = 0.75   # wartość domyślna
    preprocessing: str = "default"  # "default" | "stemmed"


@dataclass(frozen=True)
class DenseConfig:
    # model z KM1: 768 wymiarów, ~440 MB, limit 512 tokenów
    model_name: str = "BAAI/bge-base-en-v1.5"
    # instrukcja zalecana przez autorów bge-*-en-v1.5; dodawana WYŁĄCZNIE do zapytań
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    # wektory jednostkowe -> odległość euklidesowa daje ten sam ranking co cosinus
    normalize_embeddings: bool = True
    # limit modelu; dłuższe dokumenty są obcinane przez sentence-transformers
    max_seq_length: int = 512
    # IndexFlatL2 = wyszukiwanie dokładne (brute force); jedyna strategia obsługiwana przez
    # funkcję wyniku w retrievers/faiss_dense.py
    distance_strategy: str = "EUCLIDEAN_DISTANCE"
    batch_size: int = 32  # liczba tekstów kodowanych naraz
    device: str = "cpu"   # Mac M2: "mps" zwykle przyspiesza liczenie embeddingów


@dataclass(frozen=True)
class HybridConfig:
    # stała wygładzająca RRF (wartość z pracy Cormacka i in., 2009): większa wartość zmniejsza
    # przewagę dokumentów z samej czołówki jednego rankingu
    k_rrf: float = 60
    # kandydaci pobierani z KAŻDEJ metody przed fuzją; musi być >= TOP_K
    candidates: int = 50
    # wagi (bm25, dense); (1, 1) = klasyczne RRF z KM1, inne wartości do strojenia na dev
    weights: tuple[float, float] = (1.0, 1.0)
    # komponenty: ten sam wariant, który wygrał samodzielnie na dev (X1: stemmed > default)
    bm25_preprocessing: str = "stemmed"
    dense_use_prefix: bool = True  # model dense = DenseConfig.model_name