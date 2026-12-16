import itertools

import numpy as np
import pandas as pd

from groomdet.prescriptive.calibration import adjust_prevalence, brier, choose_and_fit, ece
from groomdet.prescriptive.policies import POLICIES, knapsack, oracle
from groomdet.prescriptive.simulation import cvar, run_scenario


def brute_force(values, cost, budget):
    """Best total value over all 2^n selections that fit the budget (only for small n)."""
    best = -1.0
    for bits in itertools.product([0, 1], repeat=len(values)):
        x = np.array(bits, dtype=bool)
        if cost[x].sum() <= budget + 1e-9 and values[x].sum() > best:
            best = values[x].sum()
    return best


def test_knapsack_is_optimal_on_small_instances():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = 10
        p = rng.random(n) * 0.1
        cost = rng.integers(1, 50, n).astype(float)
        budget = 0.3 * cost.sum()
        x = knapsack(p, cost, budget)
        assert cost[x].sum() <= budget + 1e-6
        assert abs(p[x].sum() - brute_force(p, cost, budget)) < 1e-9


def test_dynamic_programming_and_cbc_reach_the_same_optimum():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 10
        p = rng.random(n) * 0.1
        cost = rng.integers(0, 50, n).astype(float)
        budget = 0.3 * cost.sum()
        best = brute_force(p, cost, budget)
        x_dp = knapsack(p, cost, budget)                       # whole-word costs, small table
        x_cbc = knapsack(p, cost, budget, max_cells=0)        # forces the CBC path
        x_float = knapsack(p, cost + 0.5, budget)             # non-integer costs also use CBC
        assert abs(p[x_dp].sum() - best) < 1e-9
        assert abs(p[x_cbc].sum() - best) < 1e-9
        assert abs(p[x_float].sum() - brute_force(p, cost + 0.5, budget)) < 1e-9


def test_knapsack_beats_or_equals_every_heuristic():
    rng = np.random.default_rng(1)
    p = rng.random(300) ** 3
    cost = rng.integers(2, 400, 300).astype(float)
    budget = 0.05 * cost.sum()
    best = p[knapsack(p, cost, budget)].sum()
    for name, f in POLICIES.items():
        x = f(p, cost, budget, rng=np.random.default_rng(0))
        assert cost[x].sum() <= budget + 1e-6, name
        assert p[x].sum() <= best + 1e-9, name


def test_oracle_takes_most_positives():
    rng = np.random.default_rng(2)
    for _ in range(20):
        y = rng.random(10) < 0.4
        cost = rng.integers(1, 30, 10).astype(float)
        budget = 0.4 * cost.sum()
        x = oracle(y, cost, budget)
        assert cost[x].sum() <= budget + 1e-9
        assert (x & y).sum() == brute_force(y.astype(float), cost, budget)


def test_prevalence_adjustment():
    p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    assert np.allclose(adjust_prevalence(p, 0.05, 0.05), p)
    up = adjust_prevalence(p, 0.02, 0.10)
    assert np.all(up[1:-1] > p[1:-1]) and up[0] == 0 and up[-1] == 1


def test_calibration_improves_brier_of_raw_scores():
    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.05).astype(int)
    score = rng.normal(0, 1, 4000) + 2.5 * y          # SVM-like decision values
    method, cal, cv = choose_and_fit(score[:2000], y[:2000])
    p = cal.predict(score[2000:])
    assert method in ("platt", "isotonic") and set(cv) == {"platt", "isotonic"}
    assert 0 <= p.min() and p.max() <= 1
    assert brier(p, y[2000:]) < brier(np.full(2000, y.mean()), y[2000:])
    assert ece(p, y[2000:]) < 0.05


def test_scenario_is_paired_and_reproducible():
    rng = np.random.default_rng(4)
    pool = pd.DataFrame({"y": rng.random(2000) < 0.05, "p": rng.random(2000), "w": rng.integers(2, 300, 2000)})
    a = run_scenario(pool, 0.05, beta=0.05, pi=0.02, reps=5, n=200, seed=1)
    b = run_scenario(pool, 0.05, beta=0.05, pi=0.02, reps=5, n=200, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.policy) == {"knapsack", "risk_only", "ratio_greedy", "shortest_first", "random", "oracle"}
    tp = a.pivot(index="rep", columns="policy", values="tp")
    assert (tp["oracle"] >= tp.drop(columns="oracle").max(axis=1)).all()


def test_cvar():
    assert cvar(np.arange(100), 0.10) == np.arange(10).mean()


def test_knapsack_uses_leftover_capacity_on_ties():
    p = np.array([0.5, 0.0, 0.0, 0.0])
    cost = np.array([10.0, 5.0, 5.0, 50.0])
    x = knapsack(p, cost, budget=20.0)
    assert x.tolist() == [True, True, True, False]


def test_batches_are_not_ordered_by_label():
    rng = np.random.default_rng(5)
    pool = pd.DataFrame({"y": rng.random(3000) < 0.05, "p": np.zeros(3000), "w": np.full(3000, 10)})
    out = run_scenario(pool, 0.05, beta=0.05, pi=0.05, reps=50, n=200, seed=3)
    tp = out[out.policy == "risk_only"].tp.mean()
    assert tp < 2.0          # with all probabilities tied, about 5% of 10 selected are grooming
