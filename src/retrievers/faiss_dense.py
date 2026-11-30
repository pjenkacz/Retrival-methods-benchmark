"""Wariant B: FAISS (dense retrieval) - LangChain FAISS + HuggingFaceEmbeddings.

Konfiguracja (rozdz. 3.2 KM1, wartości w config.DenseConfig):
  * model BAAI/bge-base-en-v1.5 (768 wymiarów), urządzenie cpu
  * normalize_embeddings=True dla dokumentów i zapytań
  * prefiks instrukcji dodawany wyłącznie do zapytań (zalecenie autorów bge-*-en-v1.5)
  * indeks IndexFlatL2 (DistanceStrategy.EUCLIDEAN_DISTANCE) - wyszukiwanie dokładne
  * indeks zapisywany w indexes/ i wczytywany przy kolejnych przebiegach

Odległość i wynik trafności: patrz _clamped_relevance_score_fn.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from config import INDEX_DIR, DenseConfig
from retrievers.base import BaseRetriever, SearchResult

SQRT2 = math.sqrt(2.0)


def _clamped_relevance_score_fn(squared_distance: float) -> float:
    """Zamienia odległość zwróconą przez indeks na wynik trafności w skali [0, 1].

    1. IndexFlatL2 zwraca KWADRAT odległości euklidesowej (d²), a LangChain przekazuje go
       bez zmian. Domyślna funkcja LangChain 1 - d/√2 zakłada d, więc po wstawieniu d²
       daje inną skalę i wyniki ujemne już przy cos < ~0,29. Dlatego najpierw d = √(d²).
    2. Dla wektorów jednostkowych d² = 2 - 2·cos, czyli d ∈ [0, 2]:
       0 = identyczne, √2 = prostopadłe (cos = 0), 2 = przeciwne.
    3. Wynik = max(0, 1 - d/√2): 1 dla identycznych, 0 dla prostopadłych. Przycięcie od dołu
       dotyczy tylko cos < 0, czyli dokumentów niezwiązanych z zapytaniem.

    Funkcja jest malejąca względem d², więc nie zmienia kolejności: ranking jest taki sam
    jak po podobieństwie kosinusowym. Służy tylko do czytelnej skali wyników.
    """
    d = math.sqrt(max(squared_distance, 0.0))  # max(): ochrona przed ujemnym błędem numerycznym
    return max(0.0, 1.0 - d / SQRT2)


class FaissRetriever(BaseRetriever):
    method = "faiss"

    def __init__(self, model_name: str | None = None, use_prefix: bool = True,
                 device: str | None = None):
        self.cfg = DenseConfig()
        if self.cfg.distance_strategy != DistanceStrategy.EUCLIDEAN_DISTANCE.value:
            raise ValueError("Funkcja wyniku zakłada EUCLIDEAN_DISTANCE (IndexFlatL2).")
        self.model_name = model_name or self.cfg.model_name
        self.query_prefix = self.cfg.query_prefix if use_prefix else ""
        self.device = device or self.cfg.device
        self._store: FAISS | None = None

    @property
    def name(self) -> str:
        short = self.model_name.split("/")[-1]
        return f"faiss-{short}" + ("" if self.query_prefix else "-noprefix")

    @property
    def params(self) -> dict:
        # device nie zmienia wyniku, więc nie trafia do identyfikatora przebiegu
        return {
            "model_name": self.model_name,
            "query_prefix": self.query_prefix,
            "normalize_embeddings": self.cfg.normalize_embeddings,
            "max_seq_length": self.cfg.max_seq_length,
            "distance_strategy": self.cfg.distance_strategy,
        }

    def _make_embeddings(self):
        from langchain_huggingface import HuggingFaceEmbeddings  # import leniwy (torch)

        common = {"normalize_embeddings": self.cfg.normalize_embeddings,
                  "batch_size": self.cfg.batch_size}
        query_kwargs = dict(common)
        if self.query_prefix:
            query_kwargs["prompt"] = self.query_prefix  # sentence-transformers dokleja na początku
        embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=common,  # dokumenty
            # niepuste query_encode_kwargs ZASTĘPUJE encode_kwargs dla zapytań (nie łączy się),
            # dlatego normalizacja i batch_size są powtórzone
            query_encode_kwargs=query_kwargs,
        )
        client = getattr(embeddings, "_client", None) or getattr(embeddings, "client", None)
        if client is not None:
            client.max_seq_length = self.cfg.max_seq_length  # jawnie, nie polegamy na domyślnym
        return embeddings

    def _index_path(self, documents: Sequence[Document]) -> Path:
        """Klucz indeksu: model + ustawienia kodowania dokumentów + treść korpusu.

        Prefiks dotyczy tylko zapytań, więc warianty z prefiksem i bez współdzielą indeks.
        """
        h = hashlib.sha256()
        for part in (self.model_name, str(self.cfg.max_seq_length),
                     str(self.cfg.normalize_embeddings)):
            h.update(part.encode() + b"\0")
        for d in documents:
            h.update(d.metadata["id"].encode() + b"\0" + d.page_content.encode() + b"\0")
        return INDEX_DIR / f"{self.model_name.replace('/', '__')}__{h.hexdigest()[:12]}"

    def build(self, documents: Sequence[Document]) -> None:
        embeddings = self._make_embeddings()
        path = self._index_path(documents)
        store_kwargs = {
            "distance_strategy": DistanceStrategy.EUCLIDEAN_DISTANCE,
            "relevance_score_fn": _clamped_relevance_score_fn,
        }
        if (path / "index.faiss").exists():
            print(f"[faiss] wczytuję indeks: {path}")
            # docstore zapisany przez pickle; to nasz własny plik, więc deserializacja jest bezpieczna
            self._store = FAISS.load_local(str(path), embeddings,
                                           allow_dangerous_deserialization=True, **store_kwargs)
        else:
            print(f"[faiss] liczę embeddingi {len(documents)} dokumentów "
                  f"({self.model_name}, {self.device}) - na CPU może to potrwać kilka minut...")
            self._store = FAISS.from_documents(list(documents), embeddings, **store_kwargs)
            self._store.save_local(str(path))
            print(f"[faiss] zapisano indeks: {path}")

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        if self._store is None:
            raise RuntimeError("Najpierw wywołaj build().")
        # wyniki rosnąco po d² (najbliższe pierwsze); kolejności nie zmieniamy
        hits = self._store.similarity_search_with_score(query, k=k)
        return [SearchResult(doc.metadata["id"], _clamped_relevance_score_fn(float(dist_sq)), rank)
                for rank, (doc, dist_sq) in enumerate(hits, start=1)]