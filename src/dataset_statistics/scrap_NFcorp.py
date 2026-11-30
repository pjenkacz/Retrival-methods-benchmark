from datasets import load_dataset

# Pobieranie komponentów datasetu NFCorpus
print("Pobieranie datasetu...")
corpus = load_dataset("BeIR/nfcorpus", "corpus", split="corpus")
queries = load_dataset("BeIR/nfcorpus", "queries", split="queries")
# wszystkie splity: train / validation (= dev) / test
qrels_splits = {
    s: load_dataset("BeIR/nfcorpus-qrels", split=s) for s in ("train", "validation", "test")
}

# 1. Podstawowe liczności
print(f"Liczba dokumentów w korpusie: {len(corpus)}")
print(f"Liczba zapytań: {len(queries)}")
print(f"Liczba ocen trafności (qrels): {sum(len(q) for q in qrels_splits.values())}")

# 2. Analiza długości dokumentów (w słowach)
doc_lengths = [len(doc["text"].split()) for doc in corpus]
print(
    f"Dokumenty - Średnia długość: {sum(doc_lengths)/len(doc_lengths):.1f} słów"
)
print(
    f"Dokumenty - Min: {min(doc_lengths)} | Max: {max(doc_lengths)} słów"
)

# 3. Analiza długości zapytań (w słowach)
query_lengths = [len(q["text"].split()) for q in queries]
print(
    f"Zapytania - Średnia długość: {sum(query_lengths)/len(query_lengths):.1f} słów"
)
print(f"Zapytania - Min: {min(query_lengths)} | Max: {max(query_lengths)} słów")

# 4. Gęstość qrels (ile pasujących dokumentów przypada średnio na zapytanie z danego splitu)
total_rels = total_queries = 0
for split, qrels in qrels_splits.items():
    n_queries = len(set(qrels["query-id"]))
    total_rels += len(qrels)
    total_queries += n_queries
    print(
        f"{split}: {n_queries} zapytań | {len(qrels)} ocen | "
        f"średnio {len(qrels) / n_queries:.2f} na zapytanie"
    )
print(
    f"Średnia liczba relewantnych dokumentów na zapytanie: {total_rels / total_queries:.2f}"
)