"""Review policies (Table 3.4). Each returns a boolean selection vector x."""

from __future__ import annotations

import numpy as np


def _fill(order: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Walk through ``order`` and add every conversation that still fits."""
    x = np.zeros(len(cost), dtype=bool)
    used = 0.0
    for i in order:
        if used + cost[i] <= budget + 1e-9:
            x[i] = True
            used += cost[i]
    return x


# Every policy takes (p, cost, budget, rng) so the simulation can call them the same way.

def risk_only(p, cost, budget, rng=None):
    """Highest probability first, the usual moderation queue."""
    return _fill(np.argsort(-np.asarray(p), kind="stable"), cost, budget)


def ratio_greedy(p, cost, budget, rng=None):
    """Highest probability per word first, the greedy approximation of the knapsack."""
    return _fill(np.argsort(-(np.asarray(p) / np.asarray(cost)), kind="stable"), cost, budget)


def shortest_first(p, cost, budget, rng=None):
    """Shortest conversations first, ignoring the risk."""
    return _fill(np.argsort(np.asarray(cost), kind="stable"), cost, budget)


def random_order(p, cost, budget, rng=None):
    """Random order, the lower bound any policy should beat."""
    rng = rng if rng is not None else np.random.default_rng(0)
    return _fill(rng.permutation(len(cost)), cost, budget)


def oracle(y, cost, budget, rng=None):
    """Knapsack with the true labels as values. All grooming conversations have the
    same value 1, so taking the cheapest ones first is optimal."""
    y = np.asarray(y).astype(bool)
    x = np.zeros(len(cost), dtype=bool)
    grooming = np.flatnonzero(y)
    grooming_cost = np.asarray(cost)[grooming]
    x[grooming] = _fill(np.argsort(grooming_cost, kind="stable"), grooming_cost, budget)
    return x


def _knapsack_dp(p, cost, budget):
    """Exact 0-1 knapsack by dynamic programming over the integer capacity.

    Used when all costs are whole words and the table is small. It returns an optimal
    selection in a fraction of the time CBC needs when many probabilities are close."""
    n, capacity = len(p), int(np.floor(budget + 1e-9))
    words = np.rint(cost).astype(np.int64)
    # best[c] = highest expected TP with at most c words, using the items seen so far
    best = np.zeros(capacity + 1)
    taken = np.zeros((n, capacity + 1), dtype=bool)  # taken[i, c] is True when item i is in the best set for c
    for i in range(n):
        if p[i] <= 0 or words[i] > capacity:
            continue
        if words[i] == 0:
            taken[i, :] = True
            best += p[i]
            continue
        with_item = best[:-words[i]] + p[i]
        better = with_item > best[words[i]:]
        taken[i, words[i]:] = better
        best[words[i]:] = np.where(better, with_item, best[words[i]:])
    # Walk back from the full capacity to read off the selection
    x = np.zeros(n, dtype=bool)
    remaining = capacity
    for i in range(n - 1, -1, -1):
        if taken[i, remaining]:
            x[i] = True
            remaining -= words[i]
    return x


def _knapsack_cbc(p, cost, budget, scale):
    import pulp

    candidates = np.flatnonzero((p > 0) & (cost <= budget + 1e-9))
    problem = pulp.LpProblem("review", pulp.LpMaximize)
    review = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(len(candidates))]
    problem += pulp.lpDot((p[candidates] * scale).tolist(), review)            # expected TP (Eq. 3.1)
    problem += pulp.lpDot(cost[candidates].tolist(), review) <= float(budget)  # capacity (Eq. 3.2)
    status = problem.solve(pulp.PULP_CBC_CMD(msg=0, gapRel=0.0))  # gapRel=0 asks for a proven optimum, not a near one
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"CBC status {pulp.LpStatus[status]}")
    x = np.zeros(len(p), dtype=bool)
    x[candidates[np.array([(var.value() or 0) > 0.5 for var in review])]] = True
    return x


def knapsack(p, cost, budget, rng=None, scale: float = 1e4, max_cells: float = 4e7):
    """Exact 0-1 knapsack (Equations 3.1-3.5).

    When all costs are whole numbers and the dynamic programming table has at most
    ``max_cells`` cells, the problem is solved by dynamic programming. Otherwise CBC is
    used through PuLP, with values multiplied by ``scale`` so that very small
    probabilities stay well above the solver tolerances. Both give an optimal selection."""
    p, cost = np.asarray(p, dtype=float), np.asarray(cost, dtype=float)
    if not np.any((p > 0) & (cost <= budget + 1e-9)):
        return risk_only(p, cost, budget)
    whole_words = np.allclose(cost, np.rint(cost))
    if whole_words and len(p) * (np.floor(budget) + 1) <= max_cells:  # 4e7 cells = 40 MB of booleans
        x = _knapsack_dp(p, cost, budget)
    else:
        x = _knapsack_cbc(p, cost, budget, scale)
    # Several selections can reach the same optimum, for example when many conversations
    # have probability 0 after isotonic regression. Among them, the one that also uses the
    # remaining capacity, in order of decreasing probability, is returned. The objective
    # value does not change.
    used = cost[x].sum()
    for i in np.argsort(-p, kind="stable"):
        if not x[i] and used + cost[i] <= budget + 1e-9:
            x[i] = True
            used += cost[i]
    return x


POLICIES = {"knapsack": knapsack,
            "risk_only": risk_only,
            "ratio_greedy": ratio_greedy,
            "shortest_first": shortest_first,
            "random": random_order}
