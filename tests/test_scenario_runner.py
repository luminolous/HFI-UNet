"""Scenario files, resume, evaluation split, step limit and aggregation."""

import copy
import json
import statistics
from pathlib import Path

import pytest
import torch

import src.training.scenario_runner as runner
from src.training.lr_scheduler import get_scheduler
from src.training.trainer import Trainer
from src.utils.config_loader import find_tbd, get_config, load_scenario_config, merge_configs

REVISION_DIR = Path(__file__).resolve().parents[1] / "configs" / "revision"
STAGES = {"stage0_budget": 2, "stage1_pilot": 24, "stage2_full": 75}


def load_stage(name: str) -> dict:
    return load_scenario_config(str(REVISION_DIR / f"{name}.yaml"), default_for_tbd=True)


def variants(name: str) -> dict:
    return {e["name"]: e["config"] for e in load_stage(name)["experiments"]}


def tiny_scenario(root, eval_split="val", folds=(0,), seeds=(1,), **training) -> dict:
    """Return a scenario on synthetic data that trains in about a second."""
    config = merge_configs(get_config(), {
        "data": {"synthetic_mode": True, "synthetic_size": 32, "synthetic_count": 4},
        "model": {"type": "base", "input": "rgb", "base_filters": 2, "num_levels": 2},
        "training": {"max_epochs": 2, "batch_size": 2, "num_workers": 0,
                     "eval_num_workers": 0, "device": "cpu", **training},
    })
    return {
        "scenario": {"name": "tiny", "output_root": str(root)},
        "eval_split": eval_split, "folds": list(folds), "seeds": list(seeds),
        "base": config, "experiments": [{"name": "rgb", "config": config}],
    }


@pytest.fixture
def loader_splits(monkeypatch):
    """Record every split for which a loader is built."""
    splits = []
    original = runner.build_dataloader

    def recording(config, split, *args, **kwargs):
        splits.append(split)
        return original(config, split, *args, **kwargs)

    monkeypatch.setattr(runner, "build_dataloader", recording)
    return splits


# ---- revision configs ----

@pytest.mark.parametrize("name, count", STAGES.items())
def test_number_of_runs_matches_protocol(name, count):
    runs = runner.list_runs(load_stage(name))
    assert len(runs) == count
    assert len({r.folder("out") for r in runs}) == count


def test_only_stage2_uses_the_test_split():
    splits = {name: load_stage(name)["eval_split"] for name in STAGES}
    assert splits == {"stage0_budget": "val", "stage1_pilot": "val", "stage2_full": "test"}


@pytest.mark.parametrize("name", STAGES)
def test_fixed_settings_of_the_protocol(name):
    for variant, config in variants(name).items():
        training = config["training"]
        assert config["model"]["base_filters"] == 32
        assert training["batch_size"] == 8
        assert (training["optimizer"], training["lr_scheduler"]) == ("adam", "cosine")
        assert training["cosine_t_max"] is None
        assert training["early_stopping"] is False
        assert training["monitor_metric"] == "val_aji"
        assert config["features"]["magnitude_gate"] is False
        assert config["preprocessing"]["stain_norm_method"] == "histogram"
        assert config["inference"]["postprocess"] == "semantic"
        if variant != "rgb_hess_db":
            assert config["model"]["type"] == "base"
            assert [config["loss"][f"{k}_weight"] for k in ("dice", "sdf", "boundary")] == [1, 0, 0]


def test_stage0_differs_only_in_learning_rate():
    low, high = variants("stage0_budget").values()
    assert (low["training"].pop("learning_rate"), high["training"].pop("learning_rate")) == (
        0.0002, 0.001,
    )
    assert low == high
    assert low["model"]["input"] == "rgb" and low["training"]["max_epochs"] == 150


@pytest.mark.parametrize("name", ["stage1_pilot", "stage2_full"])
def test_budget_from_stage0_is_the_same_for_every_variant(name):
    for config in variants(name).values():
        assert config["training"]["learning_rate"] == 0.001
        assert config["training"]["max_epochs"] == 100


def test_stage1_sigmas():
    configs = variants("stage1_pilot")
    assert configs["rgb_hess_s1"]["features"]["hessian_scales"] == [1.0]
    assert configs["rgb_hess_s3"]["features"]["hessian_scales"] == [3.0]
    assert configs["rgb_noise"]["features"]["hessian_scales"] == [1.0]


@pytest.mark.parametrize("name", STAGES)
def test_no_setting_is_undecided(name):
    load_scenario_config(str(REVISION_DIR / f"{name}.yaml"))


def test_stage2_variants():
    configs = variants("stage2_full")
    assert all(c["features"]["hessian_scales"] == [1.0] for c in configs.values())
    inputs = {k: (c["model"]["input"], c["model"]["channels"]) for k, c in configs.items()}
    six = [0, 1, 2, 3, 4, 5]
    assert inputs.pop("rgb")[0] == "rgb"
    assert inputs == {
        "rgb_hess": ("rgb_channels", six), "rgb_noise": ("rgb_noise", six),
        "rgb_ch2": ("rgb_channels", [1]), "rgb_hess_db": ("rgb_channels", six),
    }
    db = configs["rgb_hess_db"]
    assert db["model"]["type"] == "multihead"
    assert [db["loss"][f"{k}_weight"] for k in ("dice", "sdf", "boundary")] == [0.5, 0, 0.5]


# ---- TBD ----

def test_loader_refuses_tbd_and_names_the_setting(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "scenario: {name: s}\n"
        "base: {training: {learning_rate: TBD}, features: {hessian_scales: [TBD]}}\n"
        "experiments: [{name: a}]\n"
    )
    with pytest.raises(ValueError, match="base.training.learning_rate.*hessian_scales"):
        load_scenario_config(str(path))
    config = load_scenario_config(str(path), default_for_tbd=True)["experiments"][0]["config"]
    assert find_tbd(config) == []
    assert config["training"]["learning_rate"] == get_config()["training"]["learning_rate"]
    assert config["features"]["hessian_scales"] == get_config()["features"]["hessian_scales"]


def test_variant_filter_ignores_tbd_of_other_variants(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "scenario: {name: s}\n"
        "experiments: [{name: a}, {name: b, overrides: {features: {hessian_scales: TBD}}}]\n"
    )
    chosen = load_scenario_config(str(path), variants=["a"])["experiments"]
    assert [e["name"] for e in chosen] == ["a"]
    with pytest.raises(ValueError, match="TBD"):
        load_scenario_config(str(path), variants=["a", "b"])
    with pytest.raises(ValueError, match="no variant"):
        load_scenario_config(str(path), variants=["a", "c"])


def test_partial_scenario_can_be_completed_later(tmp_path):
    scenario = tiny_scenario(tmp_path)
    second = {**scenario["experiments"][0], "name": "rgb_b"}
    first = runner.run_scenario(scenario)
    full = runner.run_scenario({**scenario, "experiments": [*scenario["experiments"], second]})
    assert set(full) == {"rgb", "rgb_b"}
    assert full["rgb"] == first["rgb"]


# ---- listing runs ----

@pytest.mark.parametrize("change", [
    {"eval_split": None}, {"eval_split": "train"}, {"folds": [0, 0]}, {"seeds": []},
])
def test_list_runs_rejects_bad_scenarios(change):
    with pytest.raises(ValueError):
        runner.list_runs({**tiny_scenario("out"), **change})


# ---- evaluation split ----

def test_test_loader_is_never_built_for_val(tmp_path, loader_splits):
    runner.run_scenario(tiny_scenario(tmp_path))
    assert set(loader_splits) == {"train", "val"}
    assert not list(tmp_path.rglob("test_metrics.json"))
    assert list(tmp_path.rglob("val_metrics.json"))


def test_test_loader_is_built_once_for_test(tmp_path, loader_splits):
    runner.run_scenario(tiny_scenario(tmp_path, eval_split="test"))
    assert loader_splits.count("test") == 1
    assert list(tmp_path.rglob("test_metrics.json"))


# ---- outputs, resume, aggregation ----

def test_outputs_summary_and_results_copy(tmp_path):
    out, results = tmp_path / "out", tmp_path / "results"
    summary = runner.run_scenario(tiny_scenario(out, folds=(0, 3), seeds=(1, 2)), str(results))

    folders = sorted(p.parent.relative_to(out).as_posix() for p in out.rglob("run_info.json"))
    assert folders == [f"rgb/fold_{f}/seed_{s}" for f in (0, 3) for s in (1, 2)]
    folder = out / "rgb" / "fold_3" / "seed_2"
    resolved = json.loads((folder / "resolved_config.json").read_text())
    assert (resolved["fold"], resolved["config"]["data"]["fold"]) == (3, 3)
    info = json.loads((folder / "run_info.json").read_text())
    assert len(info["git_commit"]) == 40 and info["wall_seconds"] > 0
    assert len(info["epoch_seconds"]) == 2

    values = [
        json.loads((out / f / "val_metrics.json").read_text())["aji"] for f in folders
    ]
    assert summary["rgb"]["aji"]["values"] == values
    assert summary["rgb"]["aji"]["std"] == pytest.approx(statistics.stdev(values))

    copied = sorted(p.relative_to(results).as_posix() for p in results.rglob("*.*"))
    assert copied == [
        "per_image_metrics.csv",
        *(f"resolved_configs/rgb_fold_{f}_seed_{s}.json" for f in (0, 3) for s in (1, 2)),
        "summary.json",
    ]
    rows = (results / "per_image_metrics.csv").read_text().splitlines()
    assert len(rows) == 1 + 4 * 4
    assert "rgb" in runner.aggregate_all_scenarios(str(tmp_path))


def test_std_uses_ddof_1():
    assert runner._mean_std([1.0, 2.0, 4.0])["std"] == pytest.approx(statistics.stdev([1, 2, 4]))
    assert runner._mean_std([1.0])["std"] is None


def test_resume_skips_finished_and_repeats_interrupted_runs(tmp_path, monkeypatch):
    scenario = tiny_scenario(tmp_path, seeds=(1, 2))
    first = runner.run_scenario(scenario)
    (tmp_path / "rgb" / "fold_0" / "seed_2" / "run_info.json").unlink()

    repeated = []
    original = runner.run_one

    def recording(run, *args, **kwargs):
        repeated.append(run.seed)
        return original(run, *args, **kwargs)

    monkeypatch.setattr(runner, "run_one", recording)
    second = runner.run_scenario(scenario)
    assert repeated == [2]
    assert second["rgb"]["aji"]["values"][0] == first["rgb"]["aji"]["values"][0]


def test_resume_with_another_config_raises_before_training(tmp_path, monkeypatch):
    runner.run_scenario(tiny_scenario(tmp_path, seeds=(2,)))
    changed = tiny_scenario(tmp_path, seeds=(1, 2), learning_rate=0.5)
    monkeypatch.setattr(runner, "run_one", lambda *a, **k: pytest.fail("training started"))
    with pytest.raises(RuntimeError, match=r"training\.learning_rate: 0\.0002 -> 0\.5"):
        runner.run_scenario(changed)


def test_folder_without_resolved_config_is_not_overwritten(tmp_path):
    folder = tmp_path / "rgb" / "fold_0" / "seed_1"
    folder.mkdir(parents=True)
    (folder / "best.pth").write_text("old")
    with pytest.raises(RuntimeError, match="no resolved_config.json"):
        runner.run_scenario(tiny_scenario(tmp_path))
    assert (folder / "best.pth").read_text() == "old"


# ---- early stopping ----

@pytest.mark.parametrize("enabled, epochs", [(False, 6), (True, 2)])
def test_early_stopping_switch(tmp_path, monkeypatch, enabled, epochs):
    constant = {"total": 1.0, "dice": 1.0, "sdf": 0.0, "boundary": 0.0,
                "val_aji": 0.5, "val_dice": 0.5}
    monkeypatch.setattr("src.training.trainer.validate", lambda *a, **k: dict(constant))
    runner.run_scenario(tiny_scenario(
        tmp_path, max_epochs=6, early_stopping=enabled, early_stopping_patience=1,
    ))
    (path,) = tmp_path.rglob("history.json")
    assert len(json.loads(path.read_text())["val_aji"]) == epochs


# ---- checks ----

@pytest.fixture
def count_steps(monkeypatch):
    steps = []
    original = Trainer.train

    def train(self):
        self.optimizer.register_step_post_hook(lambda *a: steps.append(1))
        return original(self)

    monkeypatch.setattr(Trainer, "train", train)
    return steps


@pytest.mark.parametrize("max_steps", [1, 2, 3])
def test_wiring_check_stops_and_leaves_no_trace(
    tmp_path, loader_splits, count_steps, max_steps
):
    out = tmp_path / "out"
    scenario = tiny_scenario(out, eval_split="test", folds=(2, 3), seeds=(1, 2), max_epochs=9)
    untouched = copy.deepcopy(scenario)
    runner.wiring_check(scenario, max_steps)
    assert len(count_steps) == max_steps  # one run only; an epoch has 2 steps
    assert "test" not in loader_splits
    assert not out.exists()
    assert scenario == untouched


def test_time_check_estimates_all_runs(tmp_path, loader_splits, monkeypatch):
    out = tmp_path / "out"
    scenario = tiny_scenario(out, eval_split="test", folds=(0, 1), seeds=(1, 2), max_epochs=10)
    infos = []
    original = runner.run_one

    def recording(*args, **kwargs):
        infos.append(original(*args, **kwargs))
        return infos[-1]

    monkeypatch.setattr(runner, "run_one", recording)
    total = runner.time_check(scenario)
    (info,) = infos
    assert len(info["epoch_seconds"]) == 3
    assert total == pytest.approx(4 * runner.estimate_run_seconds(info, 10))
    assert "test" not in loader_splits and not out.exists()


def test_run_time_estimate():
    info = {"wall_seconds": 30.0, "epoch_seconds": [10.0, 4.0, 6.0]}
    assert runner.estimate_run_seconds(info, 3) == 30.0
    assert runner.estimate_run_seconds(info, 13) == 80.0


# ---- training settings ----

def test_cosine_covers_the_epoch_budget():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    config = merge_configs(get_config(), {"training": {"max_epochs": 70}})
    assert get_scheduler(optimizer, config).T_max == 70


def test_missing_gpu_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Conv2d(1, 1, 1)
    with pytest.raises(RuntimeError, match="no GPU"):
        Trainer(model, None, None, None, None, {"training": {"device": "cuda"}})


# ---- Stage 3c: new seeds, and test metrics that stay out of the log ----

def test_stage3c_repeats_stage3b_with_new_seeds():
    """Everything but the seed equals the finished runs of Stage 3b."""
    scenario = load_stage("stage3c_monuseg_seeds")
    assert find_tbd(scenario) == []
    runs = runner.list_runs(scenario)
    assert len(runs) == 45
    assert scenario["seeds"] == list(range(1, 16))
    assert scenario["scenario"]["hide_test_metrics"] is True
    assert {r.folder(scenario["scenario"]["output_root"]).replace("\\", "/").rsplit("/", 3)[0]
            for r in runs} == {"outputs/stage3c_monuseg_seeds"}

    def without_seed(resolved: dict) -> dict:
        resolved = copy.deepcopy(resolved)
        del resolved["seed"], resolved["config"]["training"]["seed"]
        return resolved

    stored = REVISION_DIR.parents[1] / "results" / "stage3_monuseg" / "resolved_configs"
    old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(stored.glob("*.json"))]
    assert len(old) == 9 and not {r["seed"] for r in old} & set(scenario["seeds"])
    by_variant = {r["variant"]: without_seed(r) for r in old}
    assert [e["name"] for e in scenario["experiments"]] == ["rgb", "rgb_hess", "rgb_noise"]
    for config in (*old, *(runner.resolve_config(run) for run in runs)):
        assert without_seed(config) == by_variant[config["variant"]]


@pytest.mark.parametrize("eval_split, hide, shown", [
    ("test", True, False), ("test", False, True), ("val", True, True),
])
def test_hidden_test_metrics_are_saved_but_not_logged(
    tmp_path, monkeypatch, eval_split, hide, shown
):
    lines = []
    monkeypatch.setattr(runner.logger, "info", lambda msg, *args: lines.append(msg % args))
    scenario = tiny_scenario(tmp_path, eval_split=eval_split)
    scenario["scenario"]["hide_test_metrics"] = hide
    summary = runner.run_scenario(scenario)
    assert any("pq" in line for line in lines) is shown
    assert any("hide_test_metrics" in line for line in lines) is not shown
    saved = json.loads(next(tmp_path.rglob(f"{eval_split}_metrics.json")).read_text())
    assert summary["rgb"]["pq"]["values"] == [saved["pq"]]
    assert "hide_test_metrics" not in next(tmp_path.rglob("resolved_config.json")).read_text()
