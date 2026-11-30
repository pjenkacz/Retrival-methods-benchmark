"""Kontrola własnych metryk względem pytrec_eval (implementacja używana przez BEIR)."""
from __future__ import annotations

from evaluation import EvalResult


def max_diff_vs_pytrec(result: EvalResult, qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    """Największa różnica per zapytanie między evaluation.py a pytrec_eval, dla każdej metryki."""
    import pytrec_eval

    k = result.k
    # pytrec_eval sortuje po score (remisy po id), więc przekazujemy wynik wynikający z rangi,
    # aby oceniał dokładnie tę kolejność, którą zwrócił retriever. Obcięcie do k jest konieczne,
    # bo recip_rank nie ma wariantu @k.
    run = {qid: {r.doc_id: float(k - i) for i, r in enumerate(result.rankings[qid][:k])}
           for qid in result.per_query}
    evaluator = pytrec_eval.RelevanceEvaluator(
        {qid: qrels[qid] for qid in result.per_query},
        {f"ndcg_cut.{k}", "recip_rank", f"success.{k}"},
    )
    reference = evaluator.evaluate(run)
    names = {"ndcg": f"ndcg_cut_{k}", "mrr": "recip_rank", "hit": f"success_{k}"}
    # zapytanie bez żadnego wyniku może nie wystąpić w odpowiedzi pytrec_eval -> wartość 0
    return {
        ours: max((abs(m[ours] - reference.get(qid, {}).get(theirs, 0.0))
                   for qid, m in result.per_query.items()), default=0.0)
        for ours, theirs in names.items()
    }