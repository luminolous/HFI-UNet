"""Statistics of scripts/analyze.py."""

from itertools import product

import numpy as np
import pytest

from scripts import analyze

EXPECTED_COUNTS = {"stage2_full": 450, "stage3a_transfer": 630, "stage3_monuseg": 126}


def row(variant="rgb", seed="1", image="i1", organ="A", aji=0.5, pairs=2, merged=1, split="test"):
    return {"variant": variant, "fold": "0", "seed": seed, "image": image, "organ": organ,
            "split": split, "aji": str(aji), "pq": "0.1", "dice": "0.1", "boundary_f1": "0.1",
            "touching_pairs": str(pairs), "touching_merged": str(merged)}


def test_units_average_seeds_and_images():
    rows = [row(seed=s, image=i, aji=a) for (s, i), a in zip(
        product("12", ("i1", "i2")), (0.1, 0.2, 0.3, 0.8))]
    assert analyze.unit_values(rows, "organ")["rgb"]["aji"] == {"A": pytest.approx(0.35)}
    assert analyze.unit_values(rows, "image")["rgb"]["aji"] == {
        "i1": pytest.approx(0.2), "i2": pytest.approx(0.5)}


def test_touching_rate_is_pooled_within_a_unit():
    rows = [row(image="i1", pairs=1, merged=1), row(image="i2", pairs=9, merged=0)]
    value = analyze.unit_values(rows, "organ")["rgb"]["touching_merge_rate"]["A"]
    assert value == pytest.approx(0.1)


def test_merge_rate_of_the_means_table_is_pooled_over_all_pairs():
    rows = [row(organ="A", pairs=1, merged=1), row(organ="B", image="i2", pairs=9, merged=0)]
    pooled = analyze.pooled_merge_rates(rows)
    assert pooled == {"rgb": pytest.approx(0.1)}
    entries = analyze.summarize(analyze.unit_values(rows, "organ"), pooled, "x")
    (entry,) = [e for e in entries if e["metric"] == "touching_merge_rate"]
    assert entry["pooled"] == pytest.approx(0.1) and entry["mean"] == pytest.approx(0.5)


def test_correction_over_all_experiments():
    rows = [{"kind": "primary", "p_value": p} for p in (0.01, 0.04, 0.02)]
    rows.append({"kind": "exploratory", "p_value": 0.001, "p_holm_all": None})
    analyze.correct_over_experiments(rows)
    assert [r["p_holm_all"] for r in rows] == [pytest.approx(0.03), pytest.approx(0.04),
                                               pytest.approx(0.04), None]


def test_wilcoxon_equals_exact_enumeration():
    """The p value is the exact one: all sign patterns of the ranks."""
    d = np.array([0.03, -0.01, 0.05, 0.02, 0.07, -0.04, 0.06, 0.08, 0.09, 0.1])
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    observed = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    sums = np.array([np.dot(signs, ranks) for signs in product((0, 1), repeat=len(d))])
    exact = min(1.0, 2 * (sums <= observed).mean())
    a = {str(i): 0.5 + x for i, x in enumerate(d)}
    result = analyze.compare(a, {k: 0.5 for k in a})
    assert result["p_value"] == pytest.approx(exact)
    assert result["n_positive"] == 8
    assert result["mean_difference"] == pytest.approx(d.mean())


def test_holm():
    assert analyze.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert analyze.holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])
    assert analyze.holm([0.9, 0.8]) == [1.0, 1.0]


def test_bootstrap_is_repeatable_and_contains_the_mean():
    d = np.random.default_rng(1).normal(0.01, 0.01, 12)
    low, high = analyze.bootstrap_interval(d)
    assert (low, high) == analyze.bootstrap_interval(d)
    assert low < d.mean() < high
    assert analyze.bootstrap_interval(np.full(5, 0.2)) == pytest.approx((0.2, 0.2))


def test_std_uses_ddof_1():
    values = {"rgb": {"aji": {"a": 1.0, "b": 2.0, "c": 4.0}}}
    (entry,) = analyze.summarize(values, {"rgb": 0.3}, "x")
    assert entry["std"] == pytest.approx(np.std([1, 2, 4], ddof=1))


def test_incomplete_results_are_refused():
    rows = [row(seed="1"), row(seed="2")]
    expected = {("rgb", "0", s, "i1") for s in "12"}
    analyze.check_complete(rows, expected, "x")
    with pytest.raises(ValueError, match="1 missing"):
        analyze.check_complete(rows[:1], expected, "x")
    with pytest.raises(ValueError, match="1 repeated"):
        analyze.check_complete([*rows, rows[0]], expected, "x")
    with pytest.raises(ValueError, match="1 unexpected"):
        analyze.check_complete([*rows, row(seed="3")], expected, "x")
    with pytest.raises(ValueError, match="test split"):
        analyze.check_complete([row(split="val")], expected, "x")


def test_only_the_two_protocol_comparisons_are_primary():
    values = {v: {m: {str(i): 0.1 * i * k + i * i for i in range(6)} for m in analyze.METRICS}
              for k, v in enumerate(("rgb", "rgb_noise", "rgb_hess"), start=1)}
    rows = analyze.compare_all(values, "x")
    primary = [(r["a"], r["b"], r["metric"]) for r in rows if r["kind"] == "primary"]
    assert primary == [("rgb_hess", "rgb", "aji"), ("rgb_hess", "rgb_noise", "aji")]
    assert all(r["p_holm"] is None for r in rows if r["kind"] == "exploratory")
    keys = [(r["a"], r["b"], r["metric"]) for r in rows]
    assert len(keys) == len(set(keys)) == 3 * len(analyze.METRICS)


@pytest.mark.parametrize("experiment", analyze.EXPERIMENTS, ids=lambda e: e.name)
def test_expected_runs_of_the_protocol(experiment):
    assert len(analyze.expected_rows(experiment)) == EXPECTED_COUNTS[experiment.name]
