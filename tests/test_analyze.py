"""Statistics of scripts/analyze.py."""

from itertools import product

import numpy as np
import pytest
from scipy.stats import t as student_t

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


# ---- interval over units and runs, Stage 3c ----

def stage3c_rows(gain=0.02, noise=0.004, seed=0) -> list:
    """Synthetic complete table of Stage 3c; rgb_hess gains, rgb_noise equals rgb."""
    rng = np.random.default_rng(seed)
    offsets = {}
    rows = []
    for variant, _, run, image in sorted(analyze.expected_rows(analyze.STAGE3C)):
        level = offsets.setdefault(image, rng.normal(0.6, 0.05))
        shift = offsets.setdefault((variant, run), rng.normal(0, noise))
        aji = level + shift + (gain if variant == "rgb_hess" else 0) + rng.normal(0, 0.002)
        rows.append(row(variant=variant, seed=run, image=image, aji=aji))
    return rows


def test_run_values_average_to_unit_values():
    rows = [row(seed=s, image=i, aji=a, pairs=p, merged=m) for s, i, a, p, m in (
        ("1", "i1", 0.1, 4, 1), ("1", "i2", 0.2, 6, 2), ("2", "i1", 0.3, 4, 3), ("2", "i2", 0.8, 6, 0))]
    table = analyze.run_values(rows, "image", ("seed",))["rgb"]
    assert table["aji"] == pytest.approx(np.array([[0.1, 0.2], [0.3, 0.8]]))
    for unit in ("image", "organ"):
        units = analyze.unit_values(rows, unit)["rgb"]
        for metric, values in analyze.run_values(rows, unit, ("seed",))["rgb"].items():
            assert values.mean(axis=0) == pytest.approx([units[metric][u] for u in sorted(units[metric])])


def test_run_columns_of_each_experiment():
    runs = {e.name: e.run_columns() for e in (*analyze.EXPERIMENTS, analyze.STAGE3C)}
    assert runs == {"stage2_full": ("seed",), "stage3a_transfer": ("fold", "seed"),
                    "stage3_monuseg": ("seed",), "stage3c_monuseg_seeds": ("seed",)}


def test_interval_over_units_and_runs():
    rng = np.random.default_rng(3)
    runs = rng.normal(0, 0.02, (6, 1))
    b = np.tile(rng.normal(0.5, 0.05, 8), (6, 1)) + runs
    a = b + 0.01
    interval = analyze.units_and_runs_interval(a, b, paired_runs=True)
    assert interval == pytest.approx((0.01, 0.01))  # shared run effects cancel
    low, high = analyze.units_and_runs_interval(a, b, paired_runs=False)
    assert (low, high) == analyze.units_and_runs_interval(a, b, paired_runs=False)
    assert low < 0 < 0.01 < high                    # here they do not
    # With equal runs only the units vary, as in the interval over units.
    c = np.tile(rng.normal(0.01, 0.01, 8), (6, 1))
    assert analyze.units_and_runs_interval(c, 0 * c, False) == pytest.approx(
        analyze.bootstrap_interval(c[0]), abs=1e-3)
    with pytest.raises(ValueError, match="do not match"):
        analyze.units_and_runs_interval(a[:3], b, paired_runs=True)


@pytest.mark.parametrize("p_images, p_runs, expected", [
    (0.01, 0.01, "supported"), (0.01, 0.05, "suggestive"),
    (0.05, 0.01, "suggestive"), (0.05, 0.05, "not supported"),
])
def test_wording_rule(p_images, p_runs, expected):
    assert analyze.verdict(p_images, p_runs, same_sign=True) == expected


def test_wording_rule_with_opposite_signs():
    assert analyze.verdict(0.01, 0.5, same_sign=False) == "suggestive"
    with pytest.raises(ValueError, match="opposite signs"):
        analyze.verdict(0.01, 0.01, same_sign=False)
    # One large loss turns the mean, but not the ranks.
    assert analyze.signed_rank_direction(np.array([0.01, 0.02, 0.03, 0.04, -0.5, 0.0])) == 1


@pytest.mark.parametrize("gain", [0.02, -0.02])
def test_stage3c_on_a_synthetic_table(gain):
    rows = stage3c_rows(gain)
    analyze.check_complete(rows, analyze.expected_rows(analyze.STAGE3C), "stage3c")
    result = analyze.analyze_experiment(analyze.STAGE3C, rows, "confirmatory")
    confirmatory = [r for r in result if r["kind"] == "confirmatory"]
    assert [(r["a"], r["b"], r["metric"]) for r in confirmatory] == [
        ("rgb_hess", "rgb", "aji"), ("rgb_hess", "rgb_noise", "aji")]
    assert [r["verdict"] for r in confirmatory] == ["supported"] * 2
    assert all(np.sign(r["mean_difference"]) == np.sign(gain) and r["n"] == 14 for r in confirmatory)

    # Welch written out: 15 run means per variant.
    means = {v: np.array([np.mean([float(r["aji"]) for r in rows
                                   if r["variant"] == v and r["seed"] == str(s)])
                          for s in range(1, 16)]) for v in ("rgb", "rgb_hess")}
    a, b = means["rgb_hess"], means["rgb"]
    va, vb = a.var(ddof=1) / 15, b.var(ddof=1) / 15
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va**2 + vb**2) / 14)
    assert confirmatory[0]["p_welch"] == pytest.approx(2 * student_t.sf(abs(t), df))
    p_values = [r["p_welch"] for r in confirmatory]
    assert [r["p_welch_holm"] for r in confirmatory] == analyze.holm(p_values)

    # Outside the correction over the primary comparisons.
    analyze.correct_over_experiments(result)
    assert all(r["p_holm_all"] is None for r in result)
    assert all(r["verdict"] is None for r in result if r["kind"] == "exploratory")

    values = analyze.unit_values(rows, "image")
    table = analyze.markdown_tables(
        analyze.summarize(values, analyze.pooled_merge_rates(rows), analyze.STAGE3C.name),
        result, (analyze.STAGE3C,))
    assert table.count("| supported |") == 2


def test_stage3c_without_a_gain_is_not_supported():
    """All variants are copies of rgb with a little noise."""
    base = [r for r in stage3c_rows() if r["variant"] == "rgb"]
    rng = np.random.default_rng(5)
    rows = [{**r, "variant": v, "aji": str(float(r["aji"]) + rng.normal(0, 0.001))}
            for v in ("rgb", "rgb_hess", "rgb_noise") for r in base]
    result = analyze.analyze_experiment(analyze.STAGE3C, rows, "confirmatory")
    assert all(r["p_welch_holm"] > 0.05 for r in result if r["kind"] == "confirmatory")
    assert "supported" not in {r["verdict"] for r in result}


def test_stage3c_can_be_left_out_and_is_required_otherwise(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "OUTPUT_DIR", tmp_path / "analysis")
    monkeypatch.setattr(analyze, "EXPERIMENTS", ())
    names = []
    monkeypatch.setattr(analyze, "load_with_stardist",
                        lambda e: names.append(e.name) or stage3c_rows())
    monkeypatch.setattr("sys.argv", ["analyze.py"])
    assert analyze.main() == 0 and names == ["stage3c_monuseg_seeds"]
    written = (tmp_path / "analysis" / "comparisons.csv").read_text(encoding="utf-8")
    assert written.count("confirmatory") == 2
    names.clear()
    monkeypatch.setattr("sys.argv", ["analyze.py", "--without-stage3c"])
    with pytest.raises(IndexError):  # nothing left to write in this test
        analyze.main()
    assert names == []
