"""CLI - uruchamia dowolne metody retrievalu na tych samych danych.

Przykłady (z katalogu głównego repo):
  python src/main.py                                  # benchmark gotowych metod, split dev
  python src/main.py --methods bm25 --split dev       # tylko BM25
  python src/main.py --verify-metrics                 # dodatkowo kontrola metryk w pytrec_eval
  python src/main.py --split test                     # finalna ewaluacja (po zamrożeniu parametrów)
  python src/main.py --query "apple cancer" --methods bm25   # pojedyncze zapytanie
  python src/main.py --methods faiss --faiss-prefix on off    # FAISS z prefiksem i bez
  python src/main.py --methods hybrid --hybrid-candidates 20 50 100   # strojenie hybrydy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import TOP_K, DenseConfig, HybridConfig
from data import load_nfcorpus
from hub import RetrievalHub
from retrievers import REGISTRY, get_class
from runs import save_run
from verify import max_diff_vs_pytrec


def variants(method: str, args) -> list[dict]:
    """Rozwija metodę na listę konfiguracji (BM25: preprocessing, FAISS: model x prefiks)."""
    if method == "bm25":
        return [{"preprocessing": p} for p in args.bm25_preprocessing]
    if method == "faiss":
        return [{"model_name": m, "use_prefix": p == "on", "device": args.faiss_device}
                for m in args.faiss_models for p in args.faiss_prefix]
    if method == "hybrid":
        # komponenty (preprocessing BM25, model i prefiks FAISS) z HybridConfig/DenseConfig;
        # siatka strojenia: k_rrf x candidates
        return [{"k_rrf": kr, "candidates": c, "weights": tuple(args.hybrid_weights),
                 "dense_device": args.faiss_device}
                for kr in args.hybrid_k_rrf for c in args.hybrid_candidates]
    return [{}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["all"], choices=["all", *REGISTRY])
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--bm25-preprocessing", nargs="+", default=["default", "stemmed"],
                    choices=["default", "stemmed"])
    ap.add_argument("--faiss-models", nargs="+", default=[DenseConfig().model_name])
    ap.add_argument("--faiss-prefix", nargs="+", default=["on"], choices=["on", "off"],
                    help="prefiks instrukcji dla zapytań (on = zalecany dla bge)")
    ap.add_argument("--faiss-device", default=DenseConfig().device, help="cpu | mps | cuda")
    hcfg = HybridConfig()
    ap.add_argument("--hybrid-k-rrf", nargs="+", type=float, default=[hcfg.k_rrf])
    ap.add_argument("--hybrid-candidates", nargs="+", type=int, default=[hcfg.candidates])
    ap.add_argument("--hybrid-weights", nargs=2, type=float, default=list(hcfg.weights),
                    metavar=("BM25", "DENSE"))
    ap.add_argument("--query", help="zamiast benchmarku: wyszukaj to zapytanie")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--verify-metrics", action="store_true",
                    help="porównaj metryki każdego przebiegu z pytrec_eval")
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
                print(f"  przebieg: {save_run(res, data, args.out)}")
                if args.verify_metrics:
                    diffs = max_diff_vs_pytrec(res, data.qrels[args.split])
                    print(f"  maks. różnica vs pytrec_eval: {diffs}")
                    if max(diffs.values()) > 1e-9:
                        raise SystemExit("BŁĄD: metryki niezgodne z pytrec_eval")

    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"benchmark_{args.split}.json"
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nZapisano: {path}")


if __name__ == "__main__":
    main()