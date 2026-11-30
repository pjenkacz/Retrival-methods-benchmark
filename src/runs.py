"""Zapis przebiegów: wszystko, co potrzebne do odtworzenia i analizy wyniku.

Układ katalogu results/runs/<split>/<metoda>__<skrót konfiguracji>/:
  config.json     - parametry metody, split, k, dane (skróty), wersje pakietów, commit
  metrics.json    - metryki zagregowane i czasy
  per_query.csv   - metryki dla każdego zapytania (analiza błędów, testy istotności)
  top_k.csv       - zwrócone dokumenty: query_id, rank, doc_id, score

Skrót zależy od metody, parametrów, splitu, k i danych, więc ponowienie tej samej
konfiguracji nadpisuje ten sam katalog.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from data import NFCorpusData
from evaluation import EvalResult

PACKAGES = ("datasets", "langchain-core", "langchain-community", "rank-bm25", "nltk", "numpy",
            "faiss-cpu", "langchain-huggingface", "sentence-transformers")


def _digest(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def data_fingerprint(data: NFCorpusData, split: str) -> dict:
    """Skróty danych - pozwalają wykryć, że dwa przebiegi liczono na różnych wersjach zbioru."""
    corpus = sorted((d.metadata["id"], d.page_content) for d in data.documents)
    return {
        "n_documents": len(data.documents),
        "corpus_sha256": _digest(corpus),
        "queries_sha256": _digest(data.eval_queries(split)),
        "qrels_sha256": _digest(data.qrels[split]),
    }


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_state() -> dict:
    """Commit i informacja o niezacommitowanych zmianach (None poza repozytorium)."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=Path(__file__).parent, check=True,
                                  capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status)}


def save_run(result: EvalResult, data: NFCorpusData, out_dir: Path) -> Path:
    """Zapisuje przebieg i zwraca jego katalog."""
    identity = {
        "method": result.method, "params": result.params, "split": result.split,
        "k": result.k, "data": data_fingerprint(data, result.split),
    }
    run_dir = out_dir / "runs" / result.split / f"{result.method}__{_digest(identity)[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        **identity,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": package_versions(),
        "git": git_state(),
    }
    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "metrics.json", result.summary())

    _write_csv(run_dir / "per_query.csv",
               ["query_id", "query", f"ndcg@{result.k}", f"mrr@{result.k}", f"hit@{result.k}",
                "n_relevant", "n_returned"],
               ([qid, data.queries[qid], m["ndcg"], m["mrr"], m["hit"],
                 len(data.qrels[result.split][qid]), len(result.rankings[qid])]
                for qid, m in result.per_query.items()))
    _write_csv(run_dir / "top_k.csv", ["query_id", "rank", "doc_id", "score"],
               ([qid, r.rank, r.doc_id, r.score]
                for qid, results in result.rankings.items() for r in results))
    return run_dir


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)