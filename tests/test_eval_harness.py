from eval_harness.runner import pass_at_k, run_eval


def test_pass_at_k_hand_checked():
    # 5 items, 3 passing, k=1 -> 0.6
    results = [True, True, True, False, False]
    assert pass_at_k(results, 1) == 0.6


def test_run_eval_aggregates():
    items = [1, 2, 3, 4, 5]
    metrics = run_eval(items, lambda x: x <= 3)  # 3 of 5 pass
    assert metrics["n"] == 5
    assert metrics["num_passed"] == 3
    assert metrics["pass_rate"] == 0.6
    assert metrics["pass_at_1"] == 0.6


def test_pass_at_k_multi_sample():
    # one item, 2 samples, 1 correct: pass@2 = 1 - C(1,2)/C(2,2) = 1 - 0 = 1.0
    results = [[True, False]]
    assert pass_at_k(results, 2) == 1.0
