from evals.metrics import compute_retrieval_metrics, relevant_from_turn


def test_relevant_from_cites():
    turn = {"cites": [{"source": "error-codes.md"}]}
    assert relevant_from_turn(turn) == {"error-codes.md"}


def test_ndcg_and_mrr():
    ranked = ["a.md", "b.md", "error-codes.md", "c.md"]
    relevant = {"error-codes.md"}
    m = compute_retrieval_metrics(ranked, relevant, ks=(3, 5))
    assert m["mrr"] == 1 / 3
    assert m["hit_rate@5"] == 1.0
    assert m["recall@5"] == 1.0
    assert m["precision@5"] == 0.25