import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import main as cli
from evaluation import evaluate
from retrievers.base import BaseRetriever, SearchResult
from runs import save_run
from test_smoke import hub  # noqa: F401  (fixture)
from verify import max_diff_vs_pytrec


class FixedRetriever(BaseRetriever):
    """Zwraca z góry zadane rankingi (do testu metryk)."""
    method = "fixed"

    def __init__(self, rankings):
        self.rankings = rankings

    def build(self, documents):
        pass

    def search(self, query, k=10):
        return [SearchResult(d, 1.0, r) for r, d in enumerate(self.rankings[query][:k], start=1)]


def test_metrics_match_pytrec_eval():
    rng = random.Random(0)
    docs = [f"D{i}" for i in range(40)]
    queries, qrels, rankings = {}, {}, {}
    for i in range(200):
        qid = f"Q{i}"
        queries[qid] = qid
        qrels[qid] = {d: rng.choice([1, 2]) for d in rng.sample(docs, rng.randint(1, 25))}
        rankings[qid] = rng.sample(docs, rng.randint(0, 15))  # także puste i krótsze niż k
    result = evaluate(FixedRetriever(rankings), queries, qrels, "dev", 10)
    assert max(max_diff_vs_pytrec(result, qrels).values()) < 1e-9


def test_save_run(hub, tmp_path):  # noqa: F811
    result = hub.evaluate("bm25", "test", preprocessing="stemmed")
    run_dir = save_run(result, hub.data, tmp_path)

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["params"] == {"k1": 1.2, "b": 0.75, "preprocessing": "stemmed"}
    assert config["data"]["n_documents"] == len(hub.data.documents)
    assert json.loads((run_dir / "metrics.json").read_text())["build_time_s"] is not None

    with (run_dir / "per_query.csv").open(encoding="utf-8") as f:
        assert [r["query_id"] for r in csv.DictReader(f)] == ["Q1", "Q2"]
    with (run_dir / "top_k.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == sum(len(r) for r in result.rankings.values())

    # ta sama konfiguracja -> ten sam katalog, inne parametry -> inny
    assert save_run(result, hub.data, tmp_path) == run_dir
    other = hub.evaluate("bm25", "test", preprocessing="stemmed", k1=2.0)
    assert save_run(other, hub.data, tmp_path) != run_dir


def test_cli_end_to_end(hub, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(cli, "load_nfcorpus", lambda splits: hub.data)
    monkeypatch.setattr(sys, "argv", ["main.py", "--methods", "bm25", "--split", "test",
                                      "--out", str(tmp_path), "--verify-metrics"])
    cli.main()
    assert len(list((tmp_path / "runs" / "test").iterdir())) == 2  # default + stemmed
    assert len(json.loads((tmp_path / "benchmark_test.json").read_text())) == 2
    assert "pytrec_eval" in capsys.readouterr().out