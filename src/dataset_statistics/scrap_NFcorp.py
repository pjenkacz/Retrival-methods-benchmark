from datasets import load_dataset

# Pobieranie komponentów datasetu NFCorpus
print("Pobieranie datasetu...")
corpus = load_dataset("BeIR/nfcorpus", "corpus", split="corpus")
queries = load_dataset("BeIR/nfcorpus", "queries", split="queries")
qrels = load_dataset("BeIR/nfcorpus-qrels", split="validation") # lub train/test w zależności od podziału

# 1. Podstawowe liczności
print(f"Liczba dokumentów w korpusie: {len(corpus)}")
print(f"Liczba zapytań: {len(queries)}")
print(f"Liczba ocen trafności (qrels): {len(qrels)}")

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

# 4. Gęstość Qrels (ile pasujących dokumentów przypada średnio na zapytanie)
from collections import Counter
qrels_per_query = Counter([item["query-id"] for item in qrels])
avg_rels = sum(qrels_per_query.values()) / len(queries)
print(f"Średnia liczba relewantnych dokumentów na zapytanie: {avg_rels:.2f}")