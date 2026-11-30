"""Wariant A: BM25 (sparse retrieval) - LangChain BM25Retriever (rank_bm25.BM25Okapi).

Preprocessing (rozdz. 3.1):
  * "default"  - split po białych znakach (domyślny w BM25Retriever)
  * "stemmed"  - lowercase + regex + stopwords (lista NLTK) + stemming Snowball
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from nltk.stem.snowball import SnowballStemmer

from config import BM25Config
from retrievers.base import BaseRetriever, SearchResult

# Angielska lista stopwords z NLTK, wbudowana na stałe (bez pobierania korpusów nltk_data
# -> powtarzalność i brak zależności od sieci).
STOPWORDS = frozenset("""
i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself
yourselves he him his himself she she's her hers herself it it's its itself they them their
theirs themselves what which who whom this that that'll these those am is are was were be been
being have has had having do does did doing a an the and but if or because as until while of at
by for with about against between into through during before after above below to from up down
in out on off over under again further then once here there when where why how all any both
each few more most other some such no nor not only own same so than too very s t can will just
don don't should should've now d ll m o re ve y ain aren aren't couldn couldn't didn didn't
doesn doesn't hadn hadn't hasn hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't
needn needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn wouldn't
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def whitespace_tokenizer(text: str) -> list[str]:
    return text.split()


def make_stemmed_tokenizer() -> Callable[[str], list[str]]:
    stem = lru_cache(maxsize=None)(SnowballStemmer("english").stem)

    def tokenize(text: str) -> list[str]:
        return [stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]

    return tokenize


TOKENIZERS: dict[str, Callable[[], Callable[[str], list[str]]]] = {
    "default": lambda: whitespace_tokenizer,
    "stemmed": make_stemmed_tokenizer,
}


class BM25DocRetriever(BaseRetriever):
    method = "bm25"

    def __init__(self, k1: float | None = None, b: float | None = None,
                 preprocessing: str | None = None):
        cfg = BM25Config()
        self.k1 = cfg.k1 if k1 is None else k1
        self.b = cfg.b if b is None else b
        self.preprocessing = preprocessing or cfg.preprocessing
        if self.preprocessing not in TOKENIZERS:
            raise ValueError(f"Nieznany preprocessing '{self.preprocessing}'; "
                             f"dostępne: {sorted(TOKENIZERS)}")
        self._retriever: BM25Retriever | None = None
        self._doc_ids: list[str] = []

    @property
    def name(self) -> str:
        return f"bm25-{self.preprocessing}"

    @property
    def params(self) -> dict:
        return {"k1": self.k1, "b": self.b, "preprocessing": self.preprocessing}

    def build(self, documents: Sequence[Document]) -> None:
        self._doc_ids = [d.metadata["id"] for d in documents]
        self._retriever = BM25Retriever.from_documents(
            documents,
            bm25_params={"k1": self.k1, "b": self.b},  # jawnie, nie polegamy na domyślnych
            preprocess_func=TOKENIZERS[self.preprocessing](),
        )

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        if self._retriever is None:
            raise RuntimeError("Najpierw wywołaj build().")
        tokens = self._retriever.preprocess_func(query)
        scores = np.asarray(self._retriever.vectorizer.get_scores(tokens))
        order = np.argsort(-scores, kind="stable")[:k]  # stabilnie -> deterministyczne remisy
        # score == 0 => brak jakiegokolwiek dopasowania leksykalnego -> dokumentu nie zwracamy
        return [SearchResult(self._doc_ids[i], float(scores[i]), r)
                for r, i in enumerate((i for i in order if scores[i] > 0), start=1)]