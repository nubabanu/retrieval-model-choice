# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
from pathlib import Path

import numpy as np
import pytest

from ragbench import compare as compare_mod
from ragbench import data as data_mod
from ragbench.stats import (
    holm_rejections,
    paired_bootstrap,
    paired_randomization_test,
    wilson_interval,
)


def test_constant_difference_has_a_zero_width_interval():
    a = [0.8, 0.6, 0.9, 0.5]
    b = [0.7, 0.5, 0.8, 0.4]
    result = paired_bootstrap(a, b, samples=2000)
    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["low"] == pytest.approx(0.1)
    assert result["high"] == pytest.approx(0.1)


def test_identical_systems():
    a = [0.1, 0.5, 1.0, 0.0, 0.3]
    result = paired_bootstrap(a, a)
    assert result["mean_difference"] == 0.0
    assert result["low"] == result["high"] == 0.0
    assert paired_randomization_test(a, a) == 1.0


def test_interval_contains_zero_for_symmetric_noise():
    # Differences +1 and -1 in equal numbers: the mean is 0 and the interval must cover it.
    a = [1.0, 0.0] * 50
    b = [0.0, 1.0] * 50
    result = paired_bootstrap(a, b)
    assert result["mean_difference"] == 0.0
    assert result["low"] < 0 < result["high"]


def test_bootstrap_interval_matches_the_normal_approximation():
    # 400 differences of +1 or 0 with share 1/2: mean 0.5, standard error 0.025.
    a = [1.0, 0.0] * 200
    b = [0.0] * 400
    result = paired_bootstrap(a, b, samples=20_000, seed=1)
    assert result["low"] == pytest.approx(0.5 - 1.96 * 0.025, abs=0.006)
    assert result["high"] == pytest.approx(0.5 + 1.96 * 0.025, abs=0.006)


def test_bootstrap_is_reproducible_with_the_seed():
    rng = np.random.default_rng(0)
    a, b = rng.random(50), rng.random(50)
    assert paired_bootstrap(a, b, seed=7) == paired_bootstrap(a, b, seed=7)


def test_clusters_widen_the_interval_when_queries_move_together():
    # 20 clusters of 10 queries; within a cluster all differences are the same.
    rng = np.random.default_rng(3)
    cluster_effect = np.repeat(rng.normal(0.05, 0.2, 20), 10)
    clusters = np.repeat([f"c{i}" for i in range(20)], 10)
    a, b = cluster_effect, np.zeros(200)
    per_query = paired_bootstrap(a, b, seed=1)
    clustered = paired_bootstrap(a, b, clusters, seed=1)
    assert clustered["mean_difference"] == pytest.approx(per_query["mean_difference"])
    assert clustered["clusters"] == 20
    assert (clustered["high"] - clustered["low"]) > 2 * (per_query["high"] - per_query["low"])


def test_cluster_mean_weights_every_query_once():
    # Cluster x has three queries with difference 1, cluster y one query with difference 0.
    a = [1.0, 1.0, 1.0, 0.0]
    b = [0.0, 0.0, 0.0, 0.0]
    result = paired_bootstrap(a, b, ["x", "x", "x", "y"])
    assert result["mean_difference"] == 0.75


def test_randomization_test_exact_by_hand():
    # Five clusters, all differences +1: only "all +" and "all -" are as extreme, 2 of 32 patterns.
    a = [1.0] * 5
    b = [0.0] * 5
    assert paired_randomization_test(a, b) == pytest.approx(2 / 32)


def test_randomization_test_exact_with_one_reversed_cluster():
    # Differences +1, +1, +1, +1, -1: |sum| = 3. Patterns with |sum| >= 3: 2 * (1 + 5) = 12 of 32.
    a = [1.0, 1.0, 1.0, 1.0, 0.0]
    b = [0.0, 0.0, 0.0, 0.0, 1.0]
    assert paired_randomization_test(a, b) == pytest.approx(12 / 32)


def test_randomization_test_sampled_for_many_clusters():
    a = [1.0] * 30
    b = [0.0] * 30
    # The exact p-value is 2 / 2**30; with 10,000 samples the smallest possible value is 1 / 10,001.
    assert paired_randomization_test(a, b, samples=10_000) == pytest.approx(1 / 10_001)
    noise = np.random.default_rng(5).choice([-1.0, 1.0], 30)
    assert paired_randomization_test(noise, np.zeros(30)) > 0.05


def test_randomization_test_counts_clusters_not_queries():
    # Ten queries, all +1, but in only two clusters: 2 of the 4 sign patterns are as extreme.
    a = [1.0] * 10
    b = [0.0] * 10
    clusters = ["x"] * 5 + ["y"] * 5
    assert paired_randomization_test(a, b, clusters) == pytest.approx(0.5)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0, 2.0], ["only one label"])


def test_wilson_half_of_one_hundred():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=0.0001)
    assert high == pytest.approx(0.5962, abs=0.0001)


def test_wilson_edges():
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_holm_stops_after_the_first_p_value_it_cannot_reject():
    # 0.001 clears alpha/3. Each 0.04 fails the next, stricter-to-looser, step.
    assert holm_rejections([0.04, 0.04, 0.001]) == [False, False, True]
    assert holm_rejections([0.01, 0.02, 0.04]) == [True, True, True]
    assert holm_rejections([]) == []
    with pytest.raises(ValueError):
        holm_rejections([1.2])
    with pytest.raises(ValueError):
        holm_rejections([0.5, 1.2])
    with pytest.raises(ValueError):
        holm_rejections([0.5, float("nan")])


def test_apply_holm_updates_resolved_flags():
    rows = [
        {"p_clustered": 0.001, "ci95_clustered": [0.02, 0.08], "resolved": True},
        {"p_clustered": 0.04, "ci95_clustered": [0.01, 0.05], "resolved": True},
        {"p_clustered": 0.04, "ci95_clustered": [0.01, 0.05], "resolved": True},
    ]
    compare_mod.apply_holm(rows)
    assert [row["resolved"] for row in rows] == [True, False, False]

    zero_crossing = [
        {"p_clustered": 0.001, "ci95_clustered": [-0.01, 0.05], "resolved": False},
    ]
    compare_mod.apply_holm(zero_crossing)
    assert zero_crossing[0]["resolved"] is False


def test_compare_run_saves_holm_adjusted_resolutions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    retrieval_dir = tmp_path / "retrieval"
    retrieval_dir.mkdir()
    for name, score in (("model-a", 0.8), ("model-b", 0.7)):
        payload = {
            "means": {"ndcg@10": score},
            "per_query": {"ndcg@10": {"q1": score}, "recall@100": {"q1": score}},
        }
        (retrieval_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    quant_dir = tmp_path / "quantization"
    quant_dir.mkdir()
    quant_payload = {
        "variants": {
            "float32": {"per_query": {"ndcg@10": {"q1": 0.8}, "recall@100": {"q1": 0.9}}},
            "int8": {"per_query": {"ndcg@10": {"q1": 0.79}, "recall@100": {"q1": 0.89}}},
        }
    }
    (quant_dir / "model-a.json").write_text(json.dumps(quant_payload), encoding="utf-8")

    monkeypatch.setattr(data_mod, "load", lambda: (None, None, {"q1": "p1"}, None))
    p_values = iter([0.001, 0.04, 0.04, 0.04])

    def fake_compare(name, metric, _a, _b, _clusters):
        p = next(p_values)
        return {
            "comparison": name,
            "metric": metric,
            "ci95_clustered": [0.01, 0.05],
            "p_clustered": p,
            "resolved": p < 0.05,
        }

    monkeypatch.setattr(compare_mod, "compare", fake_compare)
    compare_mod.run(tmp_path)

    saved = json.loads((tmp_path / "comparisons.json").read_text(encoding="utf-8"))
    saved_rows = saved["embedding"] + saved["rerank"] + saved["quantization"]
    assert [row["resolved"] for row in saved_rows] == [True, False, False, False]


def test_holm_matches_the_committed_resolutions():
    path = Path(__file__).resolve().parents[1] / "results" / "comparisons.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for key in ("embedding", "rerank", "quantization") for row in data[key]]
    assert len(rows) == 28
    rejected = holm_rejections([row["p_clustered"] for row in rows])
    for row, keep in zip(rows, rejected, strict=True):
        low, high = row["ci95_clustered"]
        excludes_zero = low > 0 or high < 0
        assert row["resolved"] is (excludes_zero and keep)


def test_int8_no_loss_is_only_the_float_query_on_the_committed_scores():
    root = Path(__file__).resolve().parents[1]
    quant = json.loads((root / "results" / "quantization" / "e5-base.json").read_text(encoding="utf-8"))
    per_query = {name: variant["per_query"]["ndcg@10"] for name, variant in quant["variants"].items()}

    def mean(scores: dict[str, float]) -> float:
        return sum(scores.values()) / len(scores)

    def tenth(score: float) -> float:
        # The README prints nDCG to one decimal. The raw means are not identical.
        return round(score * 100, 1)

    full = mean(per_query["float32"])
    kept = mean(per_query["int8, float query"])
    both = mean(per_query["int8 x int8"])
    assert len(per_query["float32"]) == 1025
    assert tenth(kept) == tenth(full)
    assert tenth(both) != tenth(full)
    assert both < full - 0.04
    lead = (root / "README.md").read_text(encoding="utf-8").split("## Kurzfassung", 1)[0]
    assert "gap is not proven" in lead
    assert "when the query stays float" in lead
    assert f"{tenth(full)} to {tenth(kept)}" in lead
