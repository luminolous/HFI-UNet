"""Every number with 3 or more decimals in the report comes from results/."""

import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SOURCES = ("analysis/means.csv", "analysis/comparisons.csv", "analysis/units.csv",
           "oracle_ceiling.csv", "stage1_pilot/by_organ.csv")
# Measured once on the CPU, not stored in results/: see "Limitations".
NOT_FROM_RESULTS = {"0.006", "0.0001"}


def is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def known_values() -> set:
    """All values in the sources, and AJI differences between variants per unit."""
    values = set()
    for name in SOURCES:
        with open(RESULTS / name, newline="", encoding="utf-8") as f:
            values |= {abs(float(c)) for row in csv.reader(f) for c in row if is_number(c)}
    by_unit = defaultdict(list)
    with open(RESULTS / "analysis" / "units.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["metric"] == "aji":
                by_unit[row["experiment"], row["unit"]].append(float(row["value"]))
    values |= {abs(a - b) for group in by_unit.values() for a in group for b in group}
    return values


def untraced(text: str) -> list:
    """Numbers in the text that no source value rounds to."""
    values = known_values()
    numbers = set(re.findall(r"(?<![\d.])\d+\.\d{3,}", text)) - NOT_FROM_RESULTS
    rounded = {d: {f"{v:.{d}f}" for v in values} for d in {len(n.split(".")[1]) for n in numbers}}
    return sorted(n for n in numbers if n not in rounded[len(n.split(".")[1])])


def test_report_numbers_are_traceable():
    assert untraced((RESULTS / "REPORT.md").read_text(encoding="utf-8")) == []


def test_readme_numbers_are_traceable():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert untraced(text.split("## Results")[1].split("\n## ")[0]) == []


def test_primary_table_equals_the_analysis():
    """Each primary row of the report holds the values of its own comparison."""
    text = (RESULTS / "REPORT.md").read_text(encoding="utf-8")
    stages = {"stage2_full": "Stage 2", "stage3a_transfer": "Stage 3a", "stage3_monuseg": "Stage 3b"}
    with open(RESULTS / "analysis" / "comparisons.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "primary"]
    assert len(rows) == 6
    for r in rows:
        v = {k: float(r[k]) for k in ("mean_difference", "ci_low", "ci_high", "p_value", "p_holm")}
        assert (
            f"| {stages[r['experiment']]} | `{r['a']}` - `{r['b']}` | {v['mean_difference']:+.4f} "
            f"| [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | {r['n_positive']} of {r['n']} "
            f"| {v['p_value']:.4f} | {v['p_holm']:.4f} |"
        ) in text


def test_untraced_finds_an_invented_number():
    assert untraced("AJI 0.98765") == ["0.98765"]
