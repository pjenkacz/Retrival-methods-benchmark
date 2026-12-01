# NFCorpus – benchmark retrievalu (BM25 / FAISS / Hybrid)

Jeden punkt wejścia, te same dane, wymienne metody.

## Uruchomienie
Python 3.11, komendy z katalogu głównego repo.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest src/tests                      # testy, bez pobierania danych
python src/main.py --verify-metrics             # benchmark gotowych metod na dev
python src/main.py --methods bm25 --split dev   # wybrane metody
python src/main.py --query "apple cancer"       # pojedyncze zapytanie
python src/main.py --split test                 # finalna ewaluacja
```

Domyślnym splitem jest `dev`. Parametry stroimy wyłącznie na nim, a `test`
uruchamiamy po ich zamrożeniu.

Z poziomu Pythona (skrypt w `src/` lub `PYTHONPATH=src`):

```python
from data import load_nfcorpus
from hub import RetrievalHub
hub = RetrievalHub(load_nfcorpus(["dev"]))
hub.search("bm25", "apple cancer", k=10, preprocessing="stemmed")
hub.evaluate("bm25", split="dev", preprocessing="default").summary()
```

## Wyniki
- `results/benchmark_<split>.json` – zestawienie z ostatniego wywołania
- `results/runs/<split>/<metoda>__<skrót>/`
  - `config.json` – parametry, skróty danych, wersje pakietów, commit
  - `metrics.json` – metryki i czasy (budowa indeksu, wyszukiwanie)
  - `per_query.csv` – metryki dla każdego zapytania
  - `top_k.csv` – zwrócone dokumenty z rangą i wynikiem

Ta sama konfiguracja nadpisuje swój katalog. `results/` nie trafia do gita.

## Architektura (`src/`)
- `data.py` – ładowanie danych, dokument = title + text, id MED-xxx w metadanych
- `retrievers/base.py` – kontrakt: `build(documents)`, `search(query, k) -> [SearchResult]`, `params`
- `retrievers/__init__.py` – rejestr metod (nowa metoda = nowy plik + 1 linia)
- `retrievers/bm25.py` – gotowe (k1=1.2, b=0.75; preprocessing `default` / `stemmed`)
- `retrievers/faiss_dense.py` – gotowe (bge-base-en-v1.5, prefiks zapytań, IndexFlatL2; indeks zapisywany w `indexes/`)
- `retrievers/hybrid.py` – gotowe (RRF: k_rrf=60, 50 kandydatów z każdej metody, top-10; komponenty brane z hubu)
- `hub.py` – `RetrievalHub`: cache indeksów, `search`, `evaluate`
- `evaluation.py` – nDCG@10 (gain liniowy jak BEIR), MRR@10, HitRate@10
- `runs.py` – zapis przebiegów
- `verify.py` – kontrola metryk względem `pytrec_eval`
- `dataset_statistics/` – statystyki zbioru