import numpy as np
from datasets import load_dataset

corpus = load_dataset("BeIR/nfcorpus", "corpus", split="corpus")
queries = load_dataset("BeIR/nfcorpus", "queries", split="queries")

doc_lengths = np.array([len(doc["text"].split()) for doc in corpus])
query_lengths = np.array([len(q["text"].split()) for q in queries])

print("--- ANALIZA ROZKŁADU DŁUGOŚCI ---")
print(
    f"Dokumenty - Mediana: {np.median(doc_lengths)} | P95 (95% to poniżej): {np.percentile(doc_lengths, 95)} słów"
)
print(
    f"Zapytania - Mediana: {np.median(query_lengths)} | P95 (95% to poniżej): {np.percentile(query_lengths, 95)} słów"
)

# Sprawdźmy ile mamy ekstremalnie krótkich dokumentów (< 30 słów)
short_docs = sum(doc_lengths < 30)
print(
    f"Liczba ekstremalnie krótkich dokumentów (<30 słów): {short_docs} ({short_docs/len(corpus)*100:.2f}%)"
)

# Sprawdźmy ile mamy zapytań 1-wyrazowych
one_word_queries = sum(query_lengths == 1)
print(
    f"Liczba zapytań 1-wyrazowych: {one_word_queries} ({one_word_queries/len(queries)*100:.2f}%)"
)