import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from data import NFCorpusData, build_documents, build_qrels
from evaluation import hit_at_k, mrr_at_k, ndcg_at_k
from hub import RetrievalHub

CORPUS = [
    {"_id": "MED-1", "title": "Apples and cancer", "text": "Eating apples may reduce cancer risk."},
    {"_id": "MED-2", "title": "Coffee", "text": "Coffee consumption and liver disease."},
    {"_id": "MED-3", "title": "Vitamin D", "text": "Vitamin D supplementation in elderly."},
    {"_id": "MED-4", "title": "Cancers", "text": "Several cancers respond to diet."},
] + [  # wypełniacze: w mikro-korpusie IDF = 0 (cecha rank_bm25), więc potrzeba więcej dokumentów
    {"_id": f"MED-{i}", "title": f"Filler {i}", "text": f"unrelated sleep exercise topic {i}"}
    for i in range(10, 30)
]


@pytest.fixture
def hub():
    data = NFCorpusData(
        documents=build_documents(CORPUS),
        queries={"Q1": "apple cancer", "Q2": "coffee"},
        qrels={"test": build_qrels([
            {"query-id": "Q1", "corpus-id": "MED-1", "score": 2},
            {"query-id": "Q1", "corpus-id": "MED-4", "score": 1},
            {"query-id": "Q2", "corpus-id": "MED-2", "score": 1},
            {"query-id": "Q2", "corpus-id": "MED-3", "score": 0},  # odrzucone (score 0)
        ])},
    )
    return RetrievalHub(data)


def test_metrics():
    rels = {"A": 2, "B": 1}
    assert ndcg_at_k(["A", "B"], rels, 10) == pytest.approx(1.0)
    assert mrr_at_k(["X", "B"], rels, 10) == 0.5
    assert hit_at_k(["X", "Y"], rels, 10) == 0.0


def test_qrels_filter(hub):
    assert hub.data.qrels["test"]["Q2"] == {"MED-2": 1}


def test_bm25_variants_and_stemming(hub):
    ids_default = [r.doc_id for r in hub.search("bm25", "cancers", preprocessing="default")]
    ids_stem = [r.doc_id for r in hub.search("bm25", "cancer", preprocessing="stemmed")]
    assert ids_default == ["MED-4"]                  # brak stemmingu, ale i lowercase: "Cancers"!="cancers"
    assert set(ids_stem) >= {"MED-1", "MED-4"}      # stemming łączy cancer/cancers


def test_bm25_params_explicit(hub):
    r = hub.get("bm25")
    assert (r.k1, r.b) == (1.2, 0.75)
    assert r._retriever.vectorizer.k1 == 1.2


def test_index_cached(hub):
    assert hub.get("bm25") is hub.get("bm25")


def test_evaluate(hub):
    res = hub.evaluate("bm25", "test", preprocessing="stemmed")
    assert res.n_queries == 2 and res.hit_rate == 1.0 and 0 < res.ndcg <= 1


def test_unimplemented_is_clear(hub):
    assert hub.available() == ["bm25"] and hub.planned() == ["faiss", "hybrid"]
    with pytest.raises(NotImplementedError):
        hub.get("faiss")