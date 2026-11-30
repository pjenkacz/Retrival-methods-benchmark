"""CLI - uruchamia dowolne metody retrievalu na tych samych danych.

Przykłady:
  python main.py                                  # benchmark wszystkich gotowych metod, split test
  python main.py --methods bm25 --split dev       # tylko BM25 na dev
  python main.py --query "apple cancer" --methods bm25   # pojedyncze zapytanie
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import TOP_K
from data import load_nfcorpus
from hub import RetrievalHub
from retrievers import REGISTRY, get_class


def variants(method: str, args) -> list[dict]:
    """Rozwija metodę na listę konfiguracji (BM25 -> wiele wariantów preprocessingu)."""
    if method == "bm25":
        return [{"preprocessing": p} for p in args.bm25_preprocessing]
    return [{}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["all"], choices=["all", *REGISTRY])
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--bm25-preprocessing", nargs="+", default=["default", "stemmed"],
                    choices=["default", "stemmed"])
    ap.add_argument("--query", help="zamiast benchmarku: wyszukaj to zapytanie")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    methods = list(REGISTRY) if "all" in args.methods else args.methods
    ready = [m for m in methods if get_class(m).implemented]
    for m in methods:
        if m not in ready:
            print(f"[pominięto] '{m}' - jeszcze niezaimplementowana")

    print("Pobieranie datasetu...")
    data = load_nfcorpus([args.split])
    hub = RetrievalHub(data)
    print(f"Korpus: {len(data.documents)} dok. | zapytania {args.split}: "
          f"{len(data.eval_queries(args.split))}")

    titles = {d.metadata["id"]: d.metadata["title"] for d in data.documents}
    rows = []
    for method in ready:
        for params in variants(method, args):
            retriever = hub.get(method, **params)
            if args.query:
                print(f"\n== {retriever.name} :: {args.query!r}")
                for r in retriever.search(args.query, args.k):
                    print(f"{r.rank:>2}. {r.doc_id:<10} {r.score:8.3f}  {titles[r.doc_id][:80]}")
            else:
                res = hub.evaluate(method, args.split, args.k, **params)
                rows.append(res.summary())
                print(res.summary())

    if rows:
        args.out.mkdir(exist_ok=True)
        path = args.out / f"benchmark_{args.split}.json"
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"\nZapisano: {path}")


if __name__ == "__main__":
    main()