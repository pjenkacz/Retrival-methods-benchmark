# NFCorpus – benchmark retrievalu (BM25 / FAISS / Hybrid)

Jeden punkt wejścia, te same dane, wymienne metody.

```
pip install -r requirements.txt
python main.py                              # benchmark gotowych metod, split test
python main.py --methods bm25 --split dev   # dostrajanie na dev
python main.py --query "apple cancer"       # pojedyncze zapytanie
```

```python
from data import load_nfcorpus
from hub import RetrievalHub
hub = RetrievalHub(load_nfcorpus(["dev", "test"]))
hub.search("bm25", "apple cancer", k=10, preprocessing="stemmed")
hub.evaluate("bm25", split="test", preprocessing="default").summary()
```

## Architektura
- `data.py` – ładowanie danych dokument = title + text, id MED-xxx w metadanych
- `retrievers/base.py` – kontrakt: `build(documents)`, `search(query, k) -> [SearchResult]`
- `retrievers/__init__.py` – rejestr metod (nowa metoda = nowy plik + 1 linia)
- `retrievers/bm25.py` – gotowe (k1=1.2, b=0.75; preprocessing `default` / `stemmed`)
- `retrievers/faiss_dense.py`, `retrievers/hybrid.py` – szkielety (TODO)
- `hub.py` – `RetrievalHub`: cache indeksów, `search`, `evaluate`
- `evaluation.py` – nDCG@10 (gain liniowy jak BEIR), MRR@10, HitRate@10