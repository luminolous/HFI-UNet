"""Train StarDist 2D from scratch and export its instance maps. Runs in WSL2.

Images, folds, patches and augmentation come from the code of the U-Net
variants. Loss, input normalization, checkpoint choice and post-processing are
those of StarDist. Its two thresholds are tuned on the validation images only.

Finished runs are skipped. A run folder written with another config raises an
error. Output of a run, in <output_root>/stardist/fold_<k>/seed_<s>/:
    resolved_config.json         written before training
    model/                       StarDist weights, config and thresholds
    history.json                 one value per epoch
    predictions/<split>/<image>.npy    integer instance maps
    run_info.json                thresholds, versions, times; written last

Usage, from the repository root:
    python baselines/stardist/train.py --config configs/revision/stage4_stardist_cryonuseg.yaml
    ... --fold 0 --seed 42    # only this run
    ... --max-steps 5         # wiring check in a temporary folder
    ... --time-check          # estimate the total time
"""

import argparse
import dataclasses
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.augmentation import apply_geometric_to_stack, apply_photometric_to_raw  # noqa: E402
from src.data.folds import load_fold_images  # noqa: E402
from src.data.preprocessing import patch_origins  # noqa: E402
from src.evaluation.evaluator import export_instances  # noqa: E402
from src.training.scenario_runner import (  # noqa: E402
    TIME_CHECK_EPOCHS,
    Run,
    check_existing_run,
    estimate_run_seconds,
    git_state_of_repo,
    list_runs,
    one_run_per_variant,
    resolve_config,
)
from src.utils.config_loader import load_scenario_config  # noqa: E402
from src.utils.io import ensure_dir, write_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("stardist_train")

# The other sections describe the U-Net and must not appear in the stored config.
CONFIG_SECTIONS = ("data", "preprocessing", "augmentation", "evaluation", "stardist")

Limits = Tuple[np.ndarray, np.ndarray]


# ---------------------------------------------------------------------------
# Runs and data. No TensorFlow here, so the tests run in the main environment.
# ---------------------------------------------------------------------------

def list_stardist_runs(scenario: dict) -> List[Run]:
    """List the runs, with a config reduced to the sections StarDist uses."""
    return [
        dataclasses.replace(
            run, config={**{k: run.config[k] for k in CONFIG_SECTIONS}, "training": {}}
        )
        for run in list_runs(scenario)
    ]


def array_dir(config: dict, array: str) -> Path:
    """Return the folder of one kind of preprocessed array."""
    return Path(config["data"]["processed_v2_dir"]) / config["data"]["dataset"] / array


def split_images(config: dict, split: str) -> List[str]:
    """Return the image names of a split."""
    data = config["data"]
    return load_fold_images(Path(data["datasets"][data["dataset"]]["folds_file"]),
                            data["fold"], split)


def load_image(config: dict, image: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return the RGB image in [0, 1] and its instance map."""
    return (np.load(array_dir(config, "rgb") / f"{image}.npy"),
            np.load(array_dir(config, "instances") / f"{image}.npy"))


def normalization_limits(rgb: np.ndarray, percentiles: Sequence[float]) -> Limits:
    """Return the low and high percentile of every color channel."""
    low, high = np.percentile(rgb, percentiles, axis=(0, 1)).astype(np.float32)
    if np.any(high <= low):
        raise ValueError("A color channel is constant; it cannot be normalized.")
    return low, high


def normalize_rgb(rgb: np.ndarray, limits: Limits) -> np.ndarray:
    """Scale the percentiles to 0 and 1, without clipping."""
    low, high = limits
    return ((rgb - low) / (high - low)).astype(np.float32)


def load_patches(config: dict, split: str) -> Tuple[List[np.ndarray], List[np.ndarray], List[Limits]]:
    """Return RGB patches in [0, 1], label patches, and the limits of their image.

    The patches are those of the U-Net training set, for every split.
    """
    data = config["data"]
    size = data["patch_size"]
    rgb_patches, label_patches, limits = [], [], []
    for image in split_images(config, split):
        rgb, labels = load_image(config, image)
        image_limits = normalization_limits(rgb, config["stardist"]["normalize_percentiles"])
        origins = patch_origins(*labels.shape, size, data["patch_stride"],
                                data.get("patch_cover_edges", False))
        for y, x in origins:
            region = slice(y, y + size), slice(x, x + size)
            rgb_patches.append(rgb[region])
            label_patches.append(labels[region])
            limits.append(image_limits)
    return rgb_patches, label_patches, limits


def add_index_plane(patches: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Append a plane that holds the number of the patch.

    StarDist gives the augmenter only the arrays. The plane tells it which
    normalization limits belong to the patch, and never reaches the network.
    """
    return [
        np.dstack([patch, np.full(patch.shape[:2], i, np.float32)])
        for i, patch in enumerate(patches)
    ]


def make_augmenter(config: dict, limits: Sequence[Limits]) -> Callable:
    """Return augmenter(x, y) for StarDist2D.train.

    x comes from add_index_plane(). Augmentation works on RGB in [0, 1], as for
    the U-Net; the normalization with the limits of the source image follows.
    Seeds come from the global NumPy generator.
    """
    def augment(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        photometric_seed, geometric_seed = (int(s) for s in np.random.randint(2**31, size=2))
        rgb = apply_photometric_to_raw(x[..., :3], config, seed=photometric_seed)
        rgb = normalize_rgb(rgb, limits[int(x[0, 0, 3])])
        stack = np.dstack([rgb, y]).astype(np.float32)
        stack = apply_geometric_to_stack(stack, config, seed=geometric_seed)
        return np.ascontiguousarray(stack[..., :3]), stack[..., 3].astype(y.dtype)

    return augment


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def require_gpu() -> str:
    """Return the name of the GPU, or raise if TensorFlow finds none."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("TensorFlow finds no GPU. See baselines/stardist/README.md.")
    tf.config.experimental.set_memory_growth(gpus[0], True)
    return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")


def build_stardist(config: dict, folder: str):
    """Create an untrained StarDist2D model that saves to <folder>/model."""
    from stardist.models import Config2D, StarDist2D

    settings = {
        k: tuple(v) if isinstance(v, list) else v for k, v in config["stardist"]["model"].items()
    }
    size = config["data"]["patch_size"]
    return StarDist2D(
        Config2D(axes="YXC", n_channel_in=3, train_patch_size=(size, size), **settings),
        name="model", basedir=folder,
    )


def epoch_timer(seconds: List[float]):
    """Return a Keras callback that appends the duration of every epoch."""
    import keras

    class EpochTimer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.start = time.time()

        def on_epoch_end(self, epoch, logs=None):
            seconds.append(time.time() - self.start)

    return EpochTimer()


def train_one(run: Run, folder: str, epochs: Optional[int] = None,
              steps: Optional[int] = None, crop: Optional[int] = None) -> dict:
    """Train one run, tune the thresholds on validation, export predictions.

    Args:
        run: Run from list_stardist_runs().
        folder: Output folder of the run.
        epochs: Overrides the config. For checks only.
        steps: Steps per epoch, overrides the config. For checks only.
        crop: Tune and predict on the top left corner of this size only. For
            checks: a hardly trained network proposes a nucleus at every pixel.

    Returns:
        The content of run_info.json.
    """
    import keras
    import stardist
    import tensorflow as tf

    start = time.time()
    git_state = git_state_of_repo()
    device = require_gpu()
    resolved = resolve_config(run)
    config = resolved["config"]
    settings = config["stardist"]
    ensure_dir(folder)
    write_json(resolved, os.path.join(folder, "resolved_config.json"))

    keras.utils.set_random_seed(run.seed)  # Python, NumPy and TensorFlow
    rgb, labels, limits = load_patches(config, "train")
    val_rgb, val_labels, val_limits = load_patches(config, "val")
    logger.info("Data: train=%d  val=%d patches", len(rgb), len(val_rgb))

    model = build_stardist(config, folder)
    model.prepare_for_training()
    epoch_seconds: List[float] = []
    model.callbacks.append(epoch_timer(epoch_seconds))
    history = model.train(
        add_index_plane(rgb), labels,
        validation_data=([normalize_rgb(x, lim) for x, lim in zip(val_rgb, val_limits)], val_labels),
        augmenter=make_augmenter(config, limits),
        epochs=epochs, steps_per_epoch=steps,
    ).history
    history = {k: [float(v) for v in values] for k, values in history.items()}
    write_json(history, os.path.join(folder, "history.json"))
    if not np.all(np.isfinite(history["val_loss"])):
        raise RuntimeError(f"{run.label()}: the validation loss is not finite.")

    # train() has loaded the weights of the epoch with the lowest validation loss.
    def load_normalized(image: str) -> Tuple[np.ndarray, np.ndarray]:
        x, y = load_image(config, image)
        x = normalize_rgb(x, normalization_limits(x, settings["normalize_percentiles"]))
        return x[:crop, :crop], y[:crop, :crop]

    val_x, val_y = zip(*(load_normalized(image) for image in split_images(config, "val")))
    thresholds = model.optimize_thresholds(
        list(val_x), list(val_y), nms_threshs=settings["nms_thresholds"]
    )
    for image in split_images(config, run.eval_split):
        instances, _ = model.predict_instances(load_normalized(image)[0])
        export_instances(instances, Path(folder) / "predictions" / run.eval_split, image)

    info = {
        **git_state,
        "wall_seconds": time.time() - start,
        "epoch_seconds": epoch_seconds,
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "device": device,
        "peak_gpu_memory_gb": tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**30,
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "stardist_version": stardist.__version__,
    }
    write_json(info, os.path.join(folder, "run_info.json"))
    return info


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def select_runs(runs: List[Run], fold: Optional[int], seed: Optional[int]) -> List[Run]:
    """Keep the runs with the given fold and seed; None keeps all."""
    selected = [
        run for run in runs
        if (fold is None or run.fold == fold) and (seed is None or run.seed == seed)
    ]
    if not selected:
        raise ValueError(f"The scenario has no run with fold {fold} and seed {seed}.")
    return selected


def train_all(runs: List[Run], output_root: str) -> None:
    """Train every unfinished run."""
    finished = [check_existing_run(run, run.folder(output_root)) for run in runs]
    logger.info("Finished already: %d of %d", sum(finished), len(runs))
    for i, (run, done) in enumerate(zip(runs, finished), start=1):
        if done:
            continue
        logger.info("=== RUN %d/%d: %s ===", i, len(runs), run.label())
        info = train_one(run, run.folder(output_root))
        logger.info("Run done in %.1f min, best epoch %d, thresholds %s",
                    info["wall_seconds"] / 60, info["best_epoch"], info["thresholds"])
    logger.info("All %d runs are finished: %s", len(runs), output_root)


def short_check(scenario: dict, **limits) -> Tuple[Run, dict]:
    """Train the first run briefly in a temporary folder, on validation only."""
    with tempfile.TemporaryDirectory(prefix="stardist_") as folder:
        run = list_stardist_runs(one_run_per_variant(scenario, folder))[0]
        return run, train_one(run, run.folder(folder), crop=run.config["data"]["patch_size"],
                              **limits)


def main() -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description="Train the StarDist reference model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--max-steps", type=int)
    group.add_argument("--time-check", action="store_true")
    args = parser.parse_args()

    scenario = load_scenario_config(args.config)
    runs = select_runs(list_stardist_runs(scenario), args.fold, args.seed)
    if args.max_steps is not None:
        short_check(scenario, epochs=1, steps=args.max_steps)
        logger.info("Wiring check passed. Nothing was kept.")
    elif args.time_check:
        run, info = short_check(scenario, epochs=TIME_CHECK_EPOCHS)
        seconds = estimate_run_seconds(info, run.config["stardist"]["model"]["train_epochs"])
        logger.info("Epochs [s]: %s | peak GPU memory: %.2f GB",
                    ", ".join(f"{s:.1f}" for s in info["epoch_seconds"]),
                    info["peak_gpu_memory_gb"])
        logger.info("Estimate: %d runs x %.1f min = %.1f hours, without threshold tuning on "
                    "whole images", len(runs), seconds / 60, len(runs) * seconds / 3600)
    else:
        train_all(runs, scenario["scenario"]["output_root"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
