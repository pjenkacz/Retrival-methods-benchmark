"""Wspólne dane dla WSZYSTKICH metod retrievalu.

Dokumenty = title + text (jedyny krok przetwarzania wg dokumentu), identyfikator MED-xxx
trafia do metadanych. Dzięki temu BM25 / FAISS / Hybrid operują na identycznym tekście.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from langchain_core.documents import Document

from config import SPLIT_TO_HF


@dataclass
class NFCorpusData:
    documents: list[Document]
    queries: dict[str, str]                       # query_id -> tekst
    qrels: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    # qrels[split][query_id][doc_id] = score (>0)

    def eval_queries(self, split: str) -> dict[str, str]:
        """Zapytania, które mają oceny trafności w danym splicie."""
        return {q: self.queries[q] for q in self.qrels[split] if q in self.queries}


def build_documents(corpus_rows: Iterable[Mapping]) -> list[Document]:
    return [
        Document(
            page_content=f"{r['title']} {r['text']}".strip(),
            metadata={"id": str(r["_id"]), "title": r["title"]},
        )
        for r in corpus_rows
    ]


def build_qrels(qrels_rows: Iterable[Mapping]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in qrels_rows:
        score = int(r["score"])
        if score > 0:  # score > 0 = dokument pasujący
            out.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = score
    return out


def load_nfcorpus(splits: Iterable[str] = ("test",)) -> NFCorpusData:
    """Pobiera dane dokładnie tak jak w scrap_NFCorp.py (BeIR/nfcorpus + BeIR/nfcorpus-qrels)."""
    from datasets import load_dataset

    corpus = load_dataset("BeIR/nfcorpus", "corpus", split="corpus")
    queries = load_dataset("BeIR/nfcorpus", "queries", split="queries")
    qrels = {
        s: build_qrels(load_dataset("BeIR/nfcorpus-qrels", split=SPLIT_TO_HF[s]))
        for s in splits
    }
    return NFCorpusData(
        documents=build_documents(corpus),
        queries={str(q["_id"]): q["text"] for q in queries},
        qrels=qrels,
    )