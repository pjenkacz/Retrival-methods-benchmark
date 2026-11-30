"""Rejestr metod. Dodanie nowej metody = nowy plik + jedna linia tutaj."""
from importlib import import_module

# metoda -> (moduł, klasa); import leniwy, by brak np. faiss nie psuł uruchamiania BM25
REGISTRY: dict[str, tuple[str, str]] = {
    "bm25": ("retrievers.bm25", "BM25DocRetriever"),
    "faiss": ("retrievers.faiss_dense", "FaissRetriever"),
    "hybrid": ("retrievers.hybrid", "HybridRetriever"),
}


def get_class(method: str):
    if method not in REGISTRY:
        raise KeyError(f"Nieznana metoda '{method}'. Dostępne: {sorted(REGISTRY)}")
    module, cls = REGISTRY[method]
    return getattr(import_module(module), cls)


def implemented_methods() -> list[str]:
    return [m for m in REGISTRY if get_class(m).implemented]