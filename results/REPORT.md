# Do Hessian channels help a U-Net segment nuclei?

Report of the revised experiments. It replaces the first-round results, which are invalid (see "Correction of the first round").

Every number with decimals comes from a file in `results/`, named below each table. `tests/test_report.py` checks this.

## Short answer

Not consistently. Adding six Hessian-derived channels to RGB changes AJI+ by about 0.01 or less, and the sign depends on the data:

- Trained and tested on CryoNuSeg, the Hessian channels lower AJI+ by 0.0069 against RGB alone (p = 0.0039 after correction), and no organ clearly gains.
- Trained and tested on MoNuSeg, they raise AJI+ by 0.0072 against RGB alone (p = 0.0107) and by 0.0111 against noise channels (p = 0.0017), both after correction.
- Models trained on CryoNuSeg and tested on MoNuSeg show no significant difference to RGB alone (-0.0035, p = 0.1189 after correction).

This is an evaluation study, not a method paper. That framing was fixed by a rule on the validation data of the pilot, before any test result existed.

## What was compared

One U-Net, one Dice loss, one augmentation, one watershed. Only the input differs.

| Variant | Input |
|---|---|
| `rgb` | RGB |
| `rgb_hess` | RGB and six Hessian-derived channels |
| `rgb_noise` | RGB and the same six channels computed on a noise image (control for extra input channels) |
| `rgb_ch2` | RGB and the local-maximum channel only |
| `rgb_hess_db` | `rgb_hess` with an auxiliary boundary head and loss (exploratory) |

| Experiment | Training | Test | Runs | Unit of the test |
|---|---|---|---|---|
| Stage 2 | CryoNuSeg, 5 cross-organ folds, 3 seeds | held-out organs | 75 | organ (n = 10) |
| Stage 3a | none, Stage 2 checkpoints | MoNuSeg test images | 45 checkpoints | image (n = 14) |
| Stage 3b | MoNuSeg, official split, 3 seeds | MoNuSeg test images | 9 | image (n = 14) |
| Stage 4 | StarDist on the data of Stage 2 and of Stage 3b, 3 seeds | as Stage 2 and 3b | 15 and 3 | as Stage 2 and 3b |

Settings were chosen on validation data only: learning rate 1e-3 and 100 epochs on the RGB baseline (Stage 0), sigma 1 for the Hessian in the pilot (Stage 1). The choice of sigma was close to a tie: 0.5582 against 0.5569 for sigma 3.

The metric is AJI+ (one-to-one matching that maximizes the summed IoU). Tests are two-sided Wilcoxon signed-rank tests on paired differences, with Holm correction over the two primary comparisons of each experiment. Intervals are 95% bootstrap intervals over the units.

Source: `results/stage1_pilot/by_organ.csv`.

## Results

### Primary comparisons (AJI+)

| Experiment | Comparison | Mean difference | 95% interval | Units with a gain | p | p (Holm) |
|---|---|---|---|---|---|---|
| Stage 2 | `rgb_hess` - `rgb` | -0.0069 | [-0.0100, -0.0039] | 0 of 10 | 0.0020 | 0.0039 |
| Stage 2 | `rgb_hess` - `rgb_noise` | -0.0043 | [-0.0081, -0.0003] | 3 of 10 | 0.1055 | 0.1055 |
| Stage 3a | `rgb_hess` - `rgb` | -0.0035 | [-0.0072, +0.0002] | 5 of 14 | 0.1189 | 0.1189 |
| Stage 3a | `rgb_hess` - `rgb_noise` | -0.0036 | [-0.0058, -0.0016] | 4 of 14 | 0.0052 | 0.0105 |
| Stage 3b | `rgb_hess` - `rgb` | +0.0072 | [+0.0026, +0.0118] | 11 of 14 | 0.0107 | 0.0107 |
| Stage 3b | `rgb_hess` - `rgb_noise` | +0.0111 | [+0.0041, +0.0206] | 13 of 14 | 0.0009 | 0.0017 |

The four significant results stay below 0.05 when all six comparisons are corrected together (0.0098, 0.0210, 0.0322 and 0.0051), a stricter check that the protocol does not ask for.

Source: `results/analysis/comparisons.csv`.

![Paired differences per organ and image](figures/paired_differences.png)

### Scores

AJI+, PQ and Dice: mean ± standard deviation (ddof=1) over the units. Touching merge rate: merged pairs divided by all touching pairs; lower is better.

| Experiment | Variant | AJI+ | PQ | Dice | Touching merge rate |
|---|---|---|---|---|---|
| Stage 2 | `rgb` | 0.5614 ± 0.0396 | 0.4646 ± 0.0521 | 0.8357 ± 0.0300 | 0.2077 |
| | `rgb_noise` | 0.5587 ± 0.0402 | 0.4613 ± 0.0546 | 0.8345 ± 0.0279 | 0.2071 |
| | `rgb_ch2` | 0.5562 ± 0.0403 | 0.4600 ± 0.0542 | 0.8322 ± 0.0300 | 0.2055 |
| | `rgb_hess` | 0.5545 ± 0.0418 | 0.4592 ± 0.0544 | 0.8308 ± 0.0309 | 0.2053 |
| | `rgb_hess_db` | 0.5624 ± 0.0432 | 0.4676 ± 0.0560 | 0.8352 ± 0.0337 | 0.1981 |
| Stage 3a | `rgb` | 0.5714 ± 0.0352 | 0.4838 ± 0.0547 | 0.7974 ± 0.0248 | 0.1150 |
| | `rgb_noise` | 0.5716 ± 0.0365 | 0.4834 ± 0.0567 | 0.7983 ± 0.0254 | 0.1099 |
| | `rgb_hess` | 0.5680 ± 0.0376 | 0.4823 ± 0.0588 | 0.7951 ± 0.0264 | 0.1171 |
| Stage 3b | `rgb` | 0.6043 ± 0.0466 | 0.5230 ± 0.0646 | 0.8135 ± 0.0298 | 0.1302 |
| | `rgb_noise` | 0.6005 ± 0.0470 | 0.5237 ± 0.0643 | 0.8090 ± 0.0310 | 0.1464 |
| | `rgb_hess` | 0.6116 ± 0.0444 | 0.5372 ± 0.0630 | 0.8157 ± 0.0297 | 0.1444 |

Source: `results/analysis/means.csv`. All metrics and all comparisons: `results/analysis/tables.md`.

### Exploratory findings

These p values are not corrected. They suggest questions; they do not support claims of significance.

- **Boundary loss.** `rgb_hess_db` scores 0.0079 above `rgb_hess` in Stage 2 (9 of 10 organs, p = 0.0059), but only 0.0010 above `rgb` (p = 0.5566). There is no `rgb` variant with the boundary loss, so its effect cannot be separated from the input.
- **Local maxima only.** `rgb_ch2` is 0.0051 below `rgb` in Stage 2 (p = 0.0098).
- **Touching nuclei.** The Hessian channels do not reduce merges against `rgb` in any experiment: the paired differences are -0.0023 (Stage 2, p = 0.5566), -0.0023 (Stage 3a, p = 0.5830) and +0.0178 (Stage 3b, p = 0.0058, more merges).
- **PQ in Stage 3b.** `rgb_hess` is 0.0142 above `rgb` (p = 0.0040).

Source: `results/analysis/comparisons.csv`.

### Reference model: StarDist

StarDist 2D was trained from scratch on the same images, folds, patches and augmentation, and scored by the same evaluator. It places the U-Net variants relative to an established model. All of its comparisons are exploratory.

| Data | Model | AJI+ | PQ | Dice | Boundary F1 | Touching merge rate |
|---|---|---|---|---|---|---|
| CryoNuSeg | StarDist | 0.5344 ± 0.0508 | 0.4770 ± 0.0543 | 0.7626 ± 0.0376 | 0.6865 ± 0.0647 | 0.1519 |
| | `rgb` | 0.5614 ± 0.0396 | 0.4646 ± 0.0521 | 0.8357 ± 0.0300 | 0.8053 ± 0.0497 | 0.2077 |
| MoNuSeg | StarDist | 0.6209 ± 0.0343 | 0.6126 ± 0.0419 | 0.7854 ± 0.0252 | 0.6941 ± 0.0612 | 0.1334 |
| | `rgb` | 0.6043 ± 0.0466 | 0.5230 ± 0.0646 | 0.8135 ± 0.0298 | 0.7368 ± 0.0703 | 0.1302 |

Difference of `rgb` minus StarDist, with 95% interval and uncorrected p value:

| Data | AJI+ | PQ |
|---|---|---|
| CryoNuSeg | +0.0270 [+0.0177, +0.0361], p = 0.0020 | -0.0125 [-0.0212, -0.0053], p = 0.0137 |
| MoNuSeg | -0.0166 [-0.0274, -0.0054], p = 0.0166 | -0.0896 [-0.1061, -0.0729], p = 0.0001 |

- Neither model is better throughout. On CryoNuSeg, `rgb` has the higher AJI+ in all 10 organs. On MoNuSeg, StarDist has the higher AJI+ in 11 of 14 images.
- StarDist has the higher mean PQ on both datasets, and the U-Net the higher Dice and Boundary F1.
- On both datasets, the mean AJI+ difference between `rgb` and StarDist is larger than the one between `rgb_hess` and `rgb`.
- StarDist merges fewer touching pairs on CryoNuSeg. This rate does not count nuclei that a model misses, so it is not a full measure of separation.

Source: `results/analysis/means.csv` and `results/analysis/comparisons.csv`. Thresholds, tuned on validation images: `results/stage4_stardist_cryonuseg/thresholds.json` and `results/stage4_stardist_monuseg/thresholds.json`.

### Ceiling of the post-processing

The true CryoNuSeg foreground, sent through the same watershed, scores AJI+ 0.7725 and PQ 0.7332. The watershed cuts elongated nuclei into pieces and merges 0.1666 of the touching pairs even with a perfect mask. Every variant shares this limit.

Source: `results/oracle_ceiling.csv`.

## Claims

**Supported by the primary tests**
- On CryoNuSeg with cross-organ folds, adding the six Hessian channels to RGB lowers AJI+ slightly.
- On the MoNuSeg split, with training on MoNuSeg, adding them raises AJI+ slightly, also against noise channels.
- The effect is not the same on the two datasets.

**Not supported**
- Hessian channels improve nucleus segmentation in general.
- Hessian channels never help.
- The Hessian content itself lowers AJI+ on CryoNuSeg. The difference to noise channels is not significant there (p = 0.1055), so the cost may come from extra input channels of any kind.
- Hessian or saddle channels help to separate touching nuclei.
- Sigma 1 is better than sigma 3.
- The boundary loss, on its own, improves segmentation.
- The U-Net variants are better, or worse, than StarDist in general. The order depends on the dataset and on the metric.
- A reason for the opposite signs. The datasets differ in organs, staining, annotation, image size and number of training patches, and the experiments do not isolate any of these.

## Limitations

- The effects are small. In only one of the six primary comparisons does the mean reach 0.01, the smallest gain that the pilot rule counted as relevant.
- Stage 3b rests on one split and three runs per variant. Its test treats the 14 images as the sample, so it does not cover the randomness of training or the choice of validation images.
- One image, TCGA-ZF-A9R5, differs by 0.0632 between `rgb_hess` and `rgb_noise` in Stage 3b and pulls that mean up.
- Stage 3a and 3b use the same 14 test images, so they are not independent.
- The test organs of fold 0 (Skin, Testes) were seen during first-round development.
- Validation organs of one fold are test organs of another, so pilot choices are not fully independent of the Stage 2 test data.
- Stain normalization is histogram matching to one CryoNuSeg image, which is also in a test fold. It was used without labels.
- The learning rate and the number of epochs were tuned on the RGB baseline only, which favours the baseline.
- Channels 3 to 6 are all functions of the ratio and signs of the two eigenvalues, and Ch3 = max(0, 1 - 2 * Ch4) exactly. They are not independent features.
- A single pixel that crosses the threshold can change the watershed, and with it the AJI+ of one image, by up to about 0.006 between CPU and GPU. Over 60 predictions the mean changed by less than 0.0001.
- StarDist is the only established model compared. HoVer-Net was not run, because it does not fit the 6 GB GPU.
- StarDist and the U-Net differ in more than the architecture. StarDist keeps its own loss, input normalization and post-processing, tunes two thresholds on validation images, and picks its checkpoint by validation loss. The U-Net variants use a watershed with fixed settings and pick their checkpoint by validation AJI+.
- The StarDist epochs were checked on one CryoNuSeg run only. The threshold search chose the lowest NMS candidate, 0.3, in all 18 runs, so a lower value might suit StarDist better. The candidates are its defaults and were not extended.
- The MoNuSeg annotation files hold fewer training nuclei (16,958 in the 30 official images) than the challenge page states (around 22,000). The reason is not known. Counts: `results/monuseg_counts.csv`.

## Changes made to the protocol

Before any test result existed:

- Before any training: AJI+ with optimal instead of greedy matching; watershed seeds allowed at the image border; holes filled before the watershed; mean 0.4 and standard deviation 0.2 for the noise image.
- After Stage 0: "the epoch where the curve flattens" was read as the last epoch that improves the best checkpoint. This reading was chosen after seeing the curves.

After the CryoNuSeg test results:

- Before any MoNuSeg result: MoNuSeg training patches that cover the right and bottom border.
- After the MoNuSeg results, and before any StarDist loss curve was evaluated: a definition of when the validation loss of StarDist has flattened (`results/stage4_stardist_cryonuseg/budget_check.json`).

After all results of Stages 2 to 4, and because of them:

- 2027-01-01: Stage 3c was added. It was decided after seeing those results, so it is not part of the original plan. The gain of `rgb_hess` in Stage 3b rests on 3 runs per variant, and the interval of its difference to `rgb` includes zero once training runs are resampled as well as images. Stage 3c checks whether the gain holds for new runs. The following was fixed before any run of Stage 3c:
  - Runs: `rgb`, `rgb_hess` and `rgb_noise` on MoNuSeg with seeds 1 to 15, 45 runs. Everything except the seeds is as in Stage 3b. The number of seeds is not changed afterwards, and no test result is read before all 45 runs are finished.
  - Comparisons, on AJI+: `rgb_hess` against `rgb`, and `rgb_hess` against `rgb_noise`. The seeds of Stage 3b are not part of the tests.
  - Test over images: two-sided Wilcoxon signed-rank test on the 14 images, averaged over the 15 seeds, with Holm correction over the two comparisons.
  - Test over runs: two-sided Welch t-test on the 15 run means per variant, with Holm correction over the two comparisons.
  - Wording, for each comparison: "supported" if both corrected p values are below 0.05 with the same sign, "suggestive" if only one is, "not supported" if neither is. This replaces the verdict of Stage 3b on that comparison, whatever the outcome. The results of Stage 3b stay in this report.
- 2027-01-01: a descriptive 95% interval that resamples units and training runs together was added for all experiments.

## Correction of the first round

The first version of this repository reported that RGB with Hessian channels beats RGB and that the saddle channel reduces merges of touching nuclei. Those results are withdrawn. The main reasons:

- The ground truth came from a label folder in which overlapping pixels hold the sum of two labels. It counted 9,270 nuclei where the correct folder has 8,242 (`results/label_audit.csv`).
- The RGB baseline was trained without photometric augmentation; all Hessian variants had it.
- Training used at most 150 weight updates.
- Metrics were computed on 256x256 patches, which cut nuclei at patch borders.
- Stain normalization was called Macenko but fell back to histogram matching.

## How to reproduce

```
# StarDist: training in WSL2, see baselines/stardist/README.md
python scripts/score_stardist.py --config configs/revision/stage4_stardist_cryonuseg.yaml
python scripts/score_stardist.py --config configs/revision/stage4_stardist_monuseg.yaml
python scripts/analyze.py         # tables, refuses to run if a run is missing
python scripts/make_figures.py    # figures, needs the checkpoints in outputs/
```

The qualitative figure is written to `outputs/figures/qualitative.png`. It is not part of the repository, because it shows dataset images.
