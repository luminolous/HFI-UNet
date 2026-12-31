"""StarDist route: data, order of the splits, export and scoring.

TensorFlow is not part of the main environment. A fake StarDist model stands in
for it and records which images it is given.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from baselines.stardist import train
from scripts import analyze, score_stardist
from src.evaluation.evaluator import export_instances, read_per_image_csv, score_exported
from src.training.scenario_runner import list_runs
from src.utils.config_loader import get_config, load_scenario_config
from src.utils.io import read_json, write_json

CONFIGS = {name: f"configs/revision/stage4_stardist_{name}.yaml" for name in ("cryonuseg", "monuseg")}
SIZE = 96


def make_labels(seed: int) -> np.ndarray:
    """Separate and touching rectangles, two of them at the image border."""
    labels = np.zeros((SIZE, SIZE), np.int32)
    boxes = [(0, 0), (0, 30), (20, 60), (20, 72), (50, 10), (62, 10), (84, 84), (50, 50 + seed % 5)]
    for i, (y, x) in enumerate(boxes, start=1):
        labels[y:y + 12, x:x + 12] = i
    return labels


@pytest.fixture
def scenario(tmp_path):
    """The CryoNuSeg scenario on small synthetic images, one fold and two seeds."""
    scenario = load_scenario_config(CONFIGS["cryonuseg"])
    scenario["folds"], scenario["seeds"] = [0], [1, 2]
    scenario["scenario"]["output_root"] = str(tmp_path / "outputs")
    config = scenario["experiments"][0]["config"]
    config["data"].update(processed_v2_dir=str(tmp_path / "data"), patch_size=32, patch_stride=32)
    folds = read_json(config["data"]["datasets"]["cryonuseg"]["folds_file"])
    rng = np.random.default_rng(0)
    for i, image in enumerate(sum(folds["folds"][0]["images"].values(), [])):
        for array, value in (("rgb", rng.random((SIZE, SIZE, 3)).astype(np.float32)),
                             ("instances", make_labels(i))):
            path = tmp_path / "data" / "cryonuseg" / array / f"{image}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, value)
    return scenario


def finish(run, folder: str, export_from: Path) -> None:
    """Write a finished run whose predictions are the ground truth."""
    config = train.resolve_config(run)["config"]
    for image in train.split_images(config, "test"):
        export_instances(np.load(export_from / f"{image}.npy"),
                         Path(folder) / "predictions" / "test", image)
    write_json(train.resolve_config(run), f"{folder}/resolved_config.json")
    write_json({"thresholds": {"prob": 0.5, "nms": 0.3}}, f"{folder}/run_info.json")


def test_ground_truth_through_the_route_scores_one(scenario, tmp_path, monkeypatch):
    """Acceptance check of Phase 8, through the real command line."""
    runs = train.list_stardist_runs(scenario)
    root = scenario["scenario"]["output_root"]
    monkeypatch.setattr(score_stardist, "load_scenario_config", lambda path: scenario)
    monkeypatch.setattr(sys, "argv", ["score_stardist.py", "--config", "x"])
    config = train.resolve_config(runs[0])["config"]
    gt_dir = train.array_dir(config, "instances").resolve()
    results = Path("results") / scenario["scenario"]["name"]
    monkeypatch.chdir(tmp_path)
    config_path = Path(__file__).resolve().parents[1]
    for run in runs:
        dataset = run.config["data"]["datasets"]["cryonuseg"]
        dataset["folds_file"] = str(config_path / dataset["folds_file"])
    monkeypatch.setattr(score_stardist, "list_stardist_runs", lambda s: runs)

    for run in runs:
        finish(run, run.folder(root), gt_dir)
    assert score_stardist.main() == 0

    rows = read_per_image_csv(str(results / "per_image_metrics.csv"))
    assert len(rows) == 2 * 6
    assert {row["variant"] for row in rows} == {"stardist"}
    for row in rows:
        assert float(row["aji"]) == float(row["pq"]) == float(row["dice"]) == 1.0
        assert float(row["touching_merge_rate"]) == 0.0
    assert set(read_json(str(results / "thresholds.json"))) == {r.label() for r in runs}


def test_unfinished_runs_are_not_scored(scenario):
    runs = train.list_stardist_runs(scenario)
    with pytest.raises(FileNotFoundError, match="2 runs are not finished"):
        score_stardist.require_finished(runs, scenario["scenario"]["output_root"])


def test_score_exported_refuses_wrong_files(tmp_path):
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    for image in ("Human_Skin_01", "Human_Skin_02"):
        export_instances(make_labels(0), gt, image)
    export_instances(make_labels(0), pred, "Human_Skin_01")
    images = ["Human_Skin_01", "Human_Skin_02"]
    with pytest.raises(FileNotFoundError, match="Human_Skin_02"):
        score_exported(pred, gt, images, get_config())
    export_instances(make_labels(0)[:50], pred, "Human_Skin_02")
    with pytest.raises(ValueError, match="Human_Skin_02"):
        score_exported(pred, gt, images, get_config())
    with pytest.raises(ValueError, match="integer"):
        export_instances(np.zeros((4, 4)), pred, "x")


# --- configs ---------------------------------------------------------------

def test_scenarios_match_the_protocol():
    scenarios = {name: load_scenario_config(path) for name, path in CONFIGS.items()}
    runs = {name: train.list_stardist_runs(s) for name, s in scenarios.items()}
    assert {name: len(r) for name, r in runs.items()} == {"cryonuseg": 15, "monuseg": 3}
    cryo, monu = runs["cryonuseg"][0].config, runs["monuseg"][0].config
    assert cryo["stardist"] == monu["stardist"]
    model = cryo["stardist"]["model"]
    assert (model["train_epochs"], model["train_steps_per_epoch"], model["train_batch_size"]) == (100, 100, 4)
    assert "model" not in cryo and "loss" not in cryo


@pytest.mark.parametrize("name, unet", [("cryonuseg", "stage2_full"), ("monuseg", "stage3_monuseg")])
def test_data_and_augmentation_are_those_of_the_unet(name, unet):
    stardist = load_scenario_config(CONFIGS[name])
    other = load_scenario_config(f"configs/revision/{unet}.yaml")
    a, b = train.list_stardist_runs(stardist)[0].config, list_runs(other)[0].config
    for section in ("data", "preprocessing", "augmentation", "evaluation"):
        assert a[section] == b[section]
    assert (stardist["folds"], stardist["seeds"]) == (other["folds"], other["seeds"])


# --- data ------------------------------------------------------------------

def test_patches_carry_the_limits_of_their_whole_image(scenario):
    config = train.resolve_config(train.list_stardist_runs(scenario)[0])["config"]
    rgb, labels, limits = train.load_patches(config, "train")
    assert len(rgb) == len(labels) == len(limits) == 18 * 9
    whole, _ = train.load_image(config, train.split_images(config, "train")[1])
    low, high = np.percentile(whole, (1.0, 99.8), axis=(0, 1))
    np.testing.assert_allclose(limits[9], (low, high), rtol=1e-6)
    np.testing.assert_array_equal(rgb[9], whole[:32, :32])
    normalized = train.normalize_rgb(whole, limits[9])
    np.testing.assert_allclose(np.percentile(normalized, (1.0, 99.8), axis=(0, 1)),
                               [[0] * 3, [1] * 3], atol=1e-5)


def test_augmenter_keeps_image_and_labels_aligned():
    """The label map is painted into the image; without photometric changes both
    must still agree, and the limits must be those of the right patch."""
    config = get_config()
    config["augmentation"]["photometric"].update(
        brightness_contrast_prob=0.0, gaussian_noise_prob=0.0, hue_sat_prob=0.0)
    labels = make_labels(0)
    patch = np.repeat((labels / 10)[..., None], 3, axis=2).astype(np.float32)
    limits = [(np.zeros(3, np.float32), np.ones(3, np.float32)),
              (np.zeros(3, np.float32), np.full(3, 0.5, np.float32))]
    augment = train.make_augmenter(config, limits)
    np.random.seed(0)
    moved = 0
    for _ in range(20):
        x, y = augment(train.add_index_plane([patch, patch])[1], labels)
        assert x.shape == (SIZE, SIZE, 3) and x.dtype == np.float32 and y.dtype == labels.dtype
        np.testing.assert_allclose(x[..., 0], y / 5, atol=1e-6)
        moved += not np.array_equal(y, labels)
    assert moved > 5


def test_augmenter_applies_photometric_changes_and_follows_the_seed():
    patch = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    limits = [(np.zeros(3, np.float32), np.ones(3, np.float32))]
    augment = train.make_augmenter(get_config(), limits)
    x = train.add_index_plane([patch])[0]
    y = np.arange(32 * 32).reshape(32, 32)

    def draw():
        np.random.seed(3)
        return [augment(x, y) for _ in range(10)]

    first, second = draw(), draw()
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(first, second))
    changed = [not np.allclose(a, patch[t // 32, t % 32]) for a, t in first]
    assert any(changed) and len({a.tobytes() for a, _ in first}) > 5


# --- training, with a fake model -------------------------------------------

class FakeStarDist:
    """Records the calls of train_one()."""

    calls: list = []

    def __init__(self, config, name, basedir):
        self.config, self.callbacks = config, []

    def prepare_for_training(self):
        pass

    def train(self, X, Y, validation_data, augmenter, epochs, steps_per_epoch):
        x, y = augmenter(X[0], Y[0])
        assert x.shape == (32, 32, 3) and y.shape == (32, 32)
        assert validation_data[0][0].shape == (32, 32, 3)
        self.calls.append(("train", len(X), len(validation_data[0]), epochs, steps_per_epoch))
        for callback in self.callbacks:
            callback.on_epoch_begin(0)
            callback.on_epoch_end(0)
        return types.SimpleNamespace(history={"val_loss": [np.float32(2), np.float32(1)]})

    def optimize_thresholds(self, X_val, Y_val, nms_threshs):
        self.calls.append(("tune", X_val, Y_val))
        return {"prob": np.float64(0.6), "nms": 0.4}

    def predict_instances(self, x):
        self.calls.append(("predict", x))
        return np.zeros(x.shape[:2], np.int32), {}


@pytest.fixture
def fake_stardist(monkeypatch):
    FakeStarDist.calls = []
    keras = types.ModuleType("keras")
    keras.__version__ = "0"
    keras.callbacks = types.SimpleNamespace(Callback=object)
    keras.utils = types.SimpleNamespace(set_random_seed=np.random.seed)
    stardist, models = types.ModuleType("stardist"), types.ModuleType("stardist.models")
    stardist.__version__ = "0"
    models.Config2D, models.StarDist2D = (lambda **kw: kw), FakeStarDist
    tf = types.ModuleType("tensorflow")
    tf.__version__ = "0"
    tf.config = types.SimpleNamespace(experimental=types.SimpleNamespace(
        get_memory_info=lambda device: {"peak": 2**30}))
    for name, module in (("keras", keras), ("stardist", stardist),
                         ("stardist.models", models), ("tensorflow", tf)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(train, "require_gpu", lambda: "fake")
    return FakeStarDist.calls


def test_thresholds_are_tuned_on_validation_images_only(scenario, fake_stardist):
    run = train.list_stardist_runs(scenario)[0]
    root = scenario["scenario"]["output_root"]
    info = train.train_one(run, run.folder(root))
    config = train.resolve_config(run)["config"]

    assert [c[0] for c in fake_stardist] == ["train", "tune"] + ["predict"] * 6
    assert fake_stardist[0][1:] == (18 * 9, 6 * 9, None, None)
    _, x_val, y_val = fake_stardist[1]
    for x, y, image in zip(x_val, y_val, train.split_images(config, "val")):
        rgb, labels = train.load_image(config, image)
        limits = train.normalization_limits(rgb, (1.0, 99.8))
        np.testing.assert_array_equal(x, train.normalize_rgb(rgb, limits))
        np.testing.assert_array_equal(y, labels)
    assert info["thresholds"] == {"prob": 0.6, "nms": 0.4} and info["best_epoch"] == 2
    folder = Path(run.folder(root)) / "predictions"
    assert [p.name for p in folder.iterdir()] == ["test"]
    assert {p.stem for p in (folder / "test").iterdir()} == set(train.split_images(config, "test"))


def test_finished_runs_are_skipped_and_other_configs_refused(scenario, fake_stardist):
    runs = train.list_stardist_runs(scenario)
    root = scenario["scenario"]["output_root"]
    train.train_all(runs[:1], root)
    train.train_all(runs, root)
    assert [c[0] for c in fake_stardist].count("train") == 2
    scenario["experiments"][0]["config"]["stardist"]["model"]["train_epochs"] = 200
    with pytest.raises(RuntimeError, match="train_epochs: 100 -> 200"):
        train.train_all(train.list_stardist_runs(scenario), root)


def test_checks_never_touch_test_images_or_real_outputs(scenario, fake_stardist):
    train.short_check(scenario, epochs=1, steps=5)
    assert fake_stardist[0][3:] == (1, 5)
    shapes = {c[1].shape for c in fake_stardist if c[0] == "predict"}
    assert shapes == {(32, 32, 3)}
    config = train.resolve_config(train.list_stardist_runs(scenario)[0])["config"]
    predicted = [c[1] for c in fake_stardist if c[0] == "predict"]
    for x, image in zip(predicted, train.split_images(config, "val")):
        rgb, _ = train.load_image(config, image)
        limits = train.normalization_limits(rgb, (1.0, 99.8))
        np.testing.assert_array_equal(x, train.normalize_rgb(rgb, limits)[:32, :32])
    assert not Path(scenario["scenario"]["output_root"]).exists()


def test_select_runs(scenario):
    runs = train.list_stardist_runs(scenario)
    assert [r.seed for r in train.select_runs(runs, 0, 2)] == [2]
    with pytest.raises(ValueError, match="no run"):
        train.select_runs(runs, 3, None)


# --- budget and statistics -------------------------------------------------

def test_loss_improvement():
    assert score_stardist.loss_improvement([3, 2, 1.0, 1.0, 0.9], 0.2) == pytest.approx(0.1)
    assert score_stardist.loss_improvement([3, 2, 1, 1.5, 1.2], 0.2) == 0
    with pytest.raises(ValueError):
        score_stardist.loss_improvement([1.0, 0.9], 0.1)


@pytest.mark.parametrize("name, rows", [("stage2_full", 90), ("stage3_monuseg", 42)])
def test_analysis_expects_stardist_on_the_same_images(name, rows):
    (experiment,) = [e for e in analyze.EXPERIMENTS if e.name == name]
    expected = analyze.expected_rows(analyze.stardist_experiment(experiment))
    assert len(expected) == rows
    unet = {key[1:] for key in analyze.expected_rows(experiment)}
    assert {key[1:] for key in expected} == unet


def test_analysis_refuses_missing_stardist_results(monkeypatch, tmp_path):
    experiment = analyze.EXPERIMENTS[0]
    monkeypatch.setattr(analyze, "load_rows",
                        lambda e: [e.name] if e.name != "stage3_monuseg" else [])
    assert analyze.load_with_stardist(experiment) == ["stage2_full", "stage4_stardist_cryonuseg"]
    monkeypatch.undo()
    missing = analyze.Experiment("no_such_stage", "", "", "organ")
    with pytest.raises(FileNotFoundError):
        analyze.load_rows(missing)
