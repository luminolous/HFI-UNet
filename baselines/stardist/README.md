# StarDist reference model

StarDist 2D, trained from scratch on the images, folds, patches and augmentation of the U-Net variants. TensorFlow has no GPU support on native Windows, so training runs in WSL2 (Ubuntu 24.04) in its own environment. Scoring runs in the main Windows environment.

All commands are for PowerShell, from the repository root.

## Setup (once)

The environment needs roughly 8 GB of disk space in WSL.

```powershell
wsl -d Ubuntu-24.04 -- sudo apt-get update
wsl -d Ubuntu-24.04 -- sudo apt-get install -y python3.12-venv
wsl -d Ubuntu-24.04 -- bash -c "python3.12 -m venv ~/.venvs/stardist"
wsl -d Ubuntu-24.04 -- bash -c "~/.venvs/stardist/bin/python -m pip install --no-cache-dir -r baselines/stardist/requirements.txt"
```

GPU check. The last line must name a GPU, not show an empty list:

```powershell
wsl -d Ubuntu-24.04 -- bash -c "~/.venvs/stardist/bin/python -c 'import tensorflow as tf; print(tf.config.list_physical_devices())'"
```

## Training

```powershell
wsl -d Ubuntu-24.04 -- bash -c "~/.venvs/stardist/bin/python baselines/stardist/train.py --config configs/revision/stage4_stardist_cryonuseg.yaml"
```

| Option | Effect |
|---|---|
| `--max-steps 5` | wiring check in a temporary folder, on validation images only |
| `--time-check` | 3 epochs in a temporary folder, then an estimate of the total time |
| `--fold 0 --seed 42` | only this run |

Finished runs are skipped, so training can be interrupted and started again.

Order: train fold 0 with seed 42, then check that the validation loss has flattened, then train the rest.

```powershell
.venv\Scripts\python.exe scripts\score_stardist.py --config configs/revision/stage4_stardist_cryonuseg.yaml --check-budget
```

## Scoring

Needs all runs of the config. Writes `results/stage4_stardist_<dataset>/`.

```powershell
.venv\Scripts\python.exe scripts\score_stardist.py --config configs/revision/stage4_stardist_cryonuseg.yaml
.venv\Scripts\python.exe scripts\score_stardist.py --config configs/revision/stage4_stardist_monuseg.yaml
.venv\Scripts\python.exe scripts\analyze.py
```

## Choices

- Network, loss, optimizer and learning rate schedule are the StarDist defaults with the 2x2 grid of its official 2D example. Epochs and batch size come from the protocol.
- Input normalization uses the 1 and 99.8 percentile of the whole image per color channel, as in the official example. Augmentation runs before it, on RGB in [0, 1], as for the U-Net.
- The checkpoint is the epoch with the lowest validation loss, as StarDist does by default. The U-Net variants use the best validation AJI+.
- Validation loss is computed on a fixed grid of patches from all validation images. StarDist would otherwise draw one random patch per image.
- The probability and NMS thresholds are tuned on whole validation images only.
