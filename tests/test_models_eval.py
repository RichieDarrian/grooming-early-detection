import numpy as np
import pandas as pd

from groomdet.data.schema import Message
from groomdet.evaluation.early import early_detection_table
from groomdet.evaluation.metrics import compute_metrics
from groomdet.evaluation.stats import bootstrap_ci, mcnemar_recall
from groomdet.features.behavioral import behavioral_features, behavioral_matrix
from groomdet.features.memory_input import select_messages
from groomdet.models.b0_bfpsr import PSRPlus


def test_behavioral_features():
    msgs = [Message("[A]", "14:30", "one two three"),
            Message("[B]", "14:31", "four"),
            Message("[A]", "14:32", "five six")]
    f = behavioral_features(msgs)
    assert np.isclose(f[0], (14 * 60 + 30) / 1440)
    assert f[1] == 2
    assert np.allclose(f[2:], [5 / 6, 1 / 6, 0, 0, 0])
    assert behavioral_matrix([msgs], drop_shortcuts=True).shape == (1, 5)


def test_memory_selection_keeps_recent_and_order():
    texts = [f"msg {i}" for i in range(10)]
    counts = [10] * 10
    keep = select_messages(texts, counts, budget=40)
    assert keep == sorted(keep)
    assert {8, 9}.issubset(keep) and sum(counts[i] for i in keep) <= 40
    assert select_messages(texts, counts, budget=1000) == list(range(10))


def test_psr_plus_separates_classes():
    docs = [["kite", "hi"]] * 5 + [["piano", "hi"]] * 5
    y = np.array([1] * 5 + [0] * 5)
    psr = PSRPlus(min_count=3).fit(docs, y)
    X = psr.transform([["kite"], ["piano"], ["hi"], []])
    assert X[0, 1] > X[0, 0] and X[1, 0] > X[1, 1]
    assert np.allclose(X[2], [0.5, 0.5]) and np.allclose(X[3], 0)


def test_metrics_and_bootstrap():
    y = np.array([1, 1, 0, 0, 0, 0])
    pred = np.array([1, 0, 0, 0, 1, 0])
    score = np.array([0.9, 0.4, 0.1, 0.2, 0.6, 0.3])
    m = compute_metrics(y, pred, score)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    ci = bootstrap_ci(y, pred, score, n_boot=50)
    assert ci["f1"][0] <= m["f1"] <= ci["f1"][1]


def test_mcnemar_recall():
    a = pd.DataFrame({"conv_id": list("abcde"), "y": [1, 1, 1, 1, 0], "pred": [1, 1, 1, 0, 0]})
    b = pd.DataFrame({"conv_id": list("abcde"), "pred": [1, 0, 0, 0, 1]})
    r = mcnemar_recall(a, b)
    assert r["a_only"] == 2 and r["b_only"] == 0 and r["test"] == "exact"
    assert r["recall_a"] == 0.75 and r["recall_b"] == 0.25


def test_early_detection_rho_star():
    s = pd.DataFrame({"dataset": "pjzc",
                      "model": "m2",
                      "regime": "same",
                      "rho": [0.1, 0.3, 0.5, 1.0],
                      "f1_mean": [0.5, 0.85, 0.9, 0.92]})
    t = early_detection_table(s)
    assert t.rho_star.iloc[0] == 0.3 and bool(t.meets_criterion.iloc[0])


def test_m3_token_batches_respect_budget_and_cover_all():
    from groomdet.models.m3_llama import LlamaClassifier
    rng = np.random.default_rng(0)
    lengths = rng.integers(5, 2048, size=500)
    for r in (None, np.random.default_rng(1)):
        batches = LlamaClassifier.token_batches(lengths, 8192, r)
        assert sorted(np.concatenate(batches).tolist()) == list(range(500))
        assert all(lengths[b].max() * len(b) <= 8192 or len(b) == 1 for b in batches)
