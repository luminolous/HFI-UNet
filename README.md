# Hessian-Guided Feature Injection U-Net for Enhanced Nucleus Segmentation in Histopathology Images

> Nucleus instance segmentation in H&E histopathology images using Hessian-derived Morse critical points as structured geometric input features.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-CryoNuSeg-blueviolet)

---

## Overview

Standard U-Nets learn geometric structure implicitly from data. On small histopathology datasets like CryoNuSeg (30 images), that implicit learning often breaks down at the hardest cases: two nuclei touching with no clear boundary between them.

This project injects explicit geometric knowledge before the image ever reaches the network. The Hessian matrix is computed at each pixel to identify **Morse critical points**: local maxima (likely nucleus centers) and saddle points (likely touching boundaries). These, combined with several derived scalar maps, form a six-channel input tensor that the modified U-Net receives alongside the original image.

The network predicts a **Signed Distance Function (SDF)** rather than a binary mask. Post-processing applies marker-based watershed seeded at the SDF's local minima to produce per-instance nucleus labels.

The **saddle point channel** is the most novel part. No prior paper has used Hessian saddle points as an explicit input feature for nucleus instance segmentation.

---

## How it works

```
Raw H&E Image
      |
      v
[ Hessian Analysis ]
   - Gaussian smoothing
   - Second-order derivatives (Ixx, Ixy, Iyy)
   - Eigenvalue decomposition
      |
      v
[ 6-Channel Input Tensor ]
   Ch1: Original H&E (grayscale, blue-weighted)
   Ch2: Local Maxima Map       (nucleus centroid candidates)
   Ch3: Saddle Point Map       (touching boundary candidates)
   Ch4: Hessian Determinant    (topological character)
   Ch5: SDF Approximation      (level set initialization)
   Ch6: Eigenvalue Ratio       (blobiness measure)
      |
      v
[ Modified U-Net (6-channel input, 3 output heads) ]
   Head 1: Semantic Mask  (sigmoid)
   Head 2: SDF Map        (tanh)
   Head 3: Boundary Map   (sigmoid)
      |
      v
[ Watershed Post-processing ]
   - Threshold SDF at 0 to get semantic mask
   - Find SDF local minima as seeds
   - Marker-based watershed
   - Remove small instances, fill holes
      |
      v
Instance Segmentation Result
```

---

## The 6-channel design

Each channel has a direct mathematical justification from Morse theory and differential geometry.

| Channel | Name | Formula | Role in segmentation |
|:---:|---|---|---|
| Ch1 | Original H&E | `0.2R + 0.1G + 0.7B`, inverted | Base intensity and texture |
| Ch2 | Local Maxima | `lambda_1 < 0 AND lambda_2 < 0 AND regional max` | Nucleus centroid candidates |
| Ch3 | Saddle Points | `|lambda_1 * lambda_2|` where signs differ | **Touching boundary candidates** |
| Ch4 | Hessian Det. | `lambda_1 * lambda_2` | Topological character per pixel |
| Ch5 | SDF Approx. | `-tanh((lambda_1 + lambda_2) / 2 * scale)` | Geometric initialization for SDF head |
| Ch6 | Eigenvalue Ratio | `|lambda_1| / (|lambda_1| + |lambda_2| + eps)` | Blobiness: separates nuclei from fibers |

Ch3 is the key differentiator. A saddle point on the intensity surface appears exactly where two adjacent nuclei share a boundary, because the intensity curves toward each nucleus center but curves away toward the background. This gives the network an explicit signal at the precise location where instance separation is hardest.

---

## Comparison methods

| Method | Category | Role in experiments |
|---|---|---|
| Frangi Blob Filter | Classical DIP | Does Hessian alone suffice without deep learning? |
| U-Net Vanilla | Standard deep learning | Does deep learning without geometric prior underperform? |
| HoVer-Net | Specialized instance seg. | Can HFI-UNet compete with dedicated SOTA methods? |
| StarDist | Practical tool | Is the method competitive with what practitioners use? |

---

## Requirements

- Python 3.10 or newer (tested on 3.14.5)
- PyTorch 2.0 or newer
- CUDA is optional; all components run on CPU

See `requirements.txt` for the full dependency list.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/HFI-UNet.git
cd HFI-UNet

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset

Download [CryoNuSeg](https://github.com/masih4/CryoNuSeg) and place it in the repository:

```
data/
└── raw/
    └── cryonuseg/
        ├── image/     <-- H&E images (.png or .tif)
        └── label/     <-- matching instance mask files
```

**About the dataset:** 30 cryosectioned H&E images from 10 organs (3 images per organ). The standard train/test split uses 24 images from 8 organs for training and 6 images from 2 held-out organs for testing. This cross-organ split tests generalization to unseen tissue types.

> The `data/` directory is gitignored. You need to place the dataset locally before running any training notebooks.

---

## Quickstart

Mulai dengan notebook visualisasi channel. Notebook ini membangun tensor 6-channel dari satu gambar dan menampilkan setiap channel sehingga Anda dapat memverifikasi bahwa saddle point map terlihat bermakna sebelum menjalankan preprocessing penuh.

```bash
jupyter notebook notebooks/01_visualize_channels.ipynb
```

Jika data belum tersedia, notebook menggunakan gambar sintetis dua-blob sehingga pipeline tetap bisa diperiksa.

---

## Verifikasi Pipeline (Smoke Test)

Sebelum menjalankan eksperimen dengan data nyata, verifikasi bahwa seluruh pipeline berjalan tanpa error menggunakan data sintetis:

```bash
python run.py --smoke-test
```

Smoke test selesai dalam sekitar 10 detik dan menghasilkan artefak lengkap di `outputs/smoke_test/`.

---

## Menjalankan Eksperimen

Terdapat **4 eksperimen** yang menjawab pertanyaan riset berbeda. Setiap eksperimen dijalankan dengan satu perintah bash — runner otomatis melatih semua varian × 5 seed dan menyimpan ringkasan mean ± std.

### Langkah Persiapan (lakukan sekali)

```bash
# 1. Aktifkan virtual environment
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux / macOS

# 2. Pastikan dataset sudah tersedia di data/raw/cryonuseg/

# 3. Jalankan preprocessing (buka dan jalankan semua cell)
jupyter notebook notebooks/02_preprocess_dataset.ipynb
```

---

### Eksperimen 1 - Architecture Ablation (RQ1)

**Pertanyaan:** Apakah injeksi fitur Hessian secara signifikan meningkatkan akurasi segmentasi?

**Isi:** 4 arsitektur (baseline grayscale, baseline RGB, baseline SDF, proposed 6ch) × 5 seed

```bash
bash scripts/run_experiment1.sh
```

| Konfigurasi | Input | Loss |
|-------------|-------|------|
| `baseline1_unet_gray_dice` | Grayscale | Dice |
| `baseline2_unet_rgb_dice` | RGB 3ch | Dice |
| `baseline3_unet_sdf` | Grayscale | Dice + SDF |
| `proposed_6ch_full` | **6 channel Hessian** | Dice + SDF + Boundary |

- **Config:** `configs/experiment_1_architecture.yaml`
- **Output:** `outputs/exp1_architecture/`
- **Notebook hasil:** `notebooks/05_experiment_1_architecture.ipynb`
- **Estimasi waktu:** CPU ~8-12 jam | GPU ~1-2 jam

---

### Eksperimen 2 - Data Efficiency (RQ2)

**Pertanyaan:** Apakah geometric prior mengurangi kebutuhan data pelatihan?

**Isi:** 2 metode × 4 fraksi data (25%, 50%, 75%, 100%) × 5 seed = 40 run

```bash
bash scripts/run_experiment2.sh
```

| Metode | Fraksi Data |
|--------|------------|
| `baseline_rgb_frac{X}` | 0.25 / 0.50 / 0.75 / 1.00 |
| `proposed_6ch_frac{X}` | 0.25 / 0.50 / 0.75 / 1.00 |

- **Config:** `configs/experiment_2_data_efficiency.yaml`
- **Output:** `outputs/exp2_data_efficiency/`
- **Notebook hasil:** `notebooks/06_experiment_2_data_efficiency.ipynb`
- **Estimasi waktu:** CPU ~15-24 jam | GPU ~2-4 jam

---

### Eksperimen 3 - Loss Function Ablation (RQ3)

**Pertanyaan:** Seberapa besar kontribusi masing-masing komponen loss?

**Isi:** 8 kombinasi bobot loss (dice/sdf/boundary) × 5 seed = 40 run

```bash
bash scripts/run_experiment3.sh
```

| Kombinasi | Dice | SDF | Boundary |
|-----------|------|-----|----------|
| `dice_only` | 1.0 | 0.0 | 0.0 |
| `sdf_only` | 0.0 | 1.0 | 0.0 |
| `boundary_only` | 0.0 | 0.0 | 1.0 |
| `dice_sdf` | 0.5 | 0.5 | 0.0 |
| `dice_boundary` | 0.5 | 0.0 | 0.5 |
| `sdf_boundary` | 0.0 | 0.5 | 0.5 |
| `equal_weight` | 0.33 | 0.33 | 0.33 |
| `proposed` | **0.4** | **0.4** | **0.2** |

- **Config:** `configs/experiment_3_loss_ablation.yaml`
- **Output:** `outputs/exp3_loss_ablation/`
- **Notebook hasil:** `notebooks/07_experiment_3_loss_ablation.ipynb`
- **Estimasi waktu:** CPU ~15-24 jam | GPU ~2-4 jam

---

### Eksperimen 4 - Channel Ablation (RQ4)

**Pertanyaan:** Seberapa besar kontribusi inkremental setiap channel Hessian?

**Isi:** 6 subset channel progresif × 5 seed = 30 run

```bash
bash scripts/run_experiment4.sh
```

| Konfigurasi | Channel | Deskripsi |
|-------------|---------|-----------|
| `ch1` | `[0]` | H&E grayscale saja |
| `ch1_2` | `[0,1]` | + Local Maxima |
| `ch1_2_3` | `[0,1,2]` | + **Saddle Points** (novelty utama) |
| `ch1_4` | `[0,1,2,3]` | + Hessian Determinant |
| `ch1_5` | `[0,1,2,3,4]` | + SDF Approximation |
| `ch1_6` | `[0,1,2,3,4,5]` | Semua 6 channel (proposed) |

- **Config:** `configs/experiment_4_channel_ablation.yaml`
- **Output:** `outputs/exp4_channel_ablation/`
- **Notebook hasil:** `notebooks/08_experiment_4_channel_ablation.ipynb`
- **Estimasi waktu:** CPU ~10-18 jam | GPU ~1.5-3 jam

---

### Menjalankan Semua Eksperimen Sekaligus

```bash
bash scripts/run_experiment1.sh && \
bash scripts/run_experiment2.sh && \
bash scripts/run_experiment3.sh && \
bash scripts/run_experiment4.sh
```

Atau jalankan di background dengan logging:

```bash
mkdir -p logs
nohup bash scripts/run_experiment1.sh > logs/exp1.log 2>&1 &
nohup bash scripts/run_experiment2.sh > logs/exp2.log 2>&1 &
# dst.
```

---

### Struktur Output

Setelah setiap eksperimen selesai, hasil tersimpan di:

```
outputs/
  exp1_architecture/
  ├── summary.json              <- mean ± std semua metrik (semua konfigurasi)
  ├── summary.csv
  ├── per_seed_metrics.json     <- metrik mentah per seed
  └── <nama_konfigurasi>/
      └── seed_<N>/
          ├── best.pth          <- checkpoint terbaik (berdasarkan val AJI)
          ├── history.json      <- loss + val AJI per epoch
          └── test_metrics.json <- metrik test seed ini
  exp2_data_efficiency/   (struktur sama)
  exp3_loss_ablation/     (struktur sama)
  exp4_channel_ablation/  (struktur sama)
```

---

## Notebook

| # | Notebook | Fungsi |
|:---:|---|---|
| 00 | `00_setup_and_explore.ipynb` | Cek environment dan struktur dataset |
| 01 | `01_visualize_channels.ipynb` | **Pilot test**: visualisasi 6 channel pada gambar nyata |
| 02 | `02_preprocess_dataset.ipynb` | Preprocessing dataset (jalankan sekali sebelum eksperimen) |
| 05 | `05_experiment_1_architecture.ipynb` | Cara menjalankan Exp1 + membaca dan memplot hasil |
| 06 | `06_experiment_2_data_efficiency.ipynb` | Cara menjalankan Exp2 + kurva AJI vs fraksi data |
| 07 | `07_experiment_3_loss_ablation.ipynb` | Cara menjalankan Exp3 + heatmap kombinasi loss |
| 08 | `08_experiment_4_channel_ablation.ipynb` | Cara menjalankan Exp4 + kurva kontribusi inkremental |

> Notebook 05-08 hanya **membaca hasil** dari file JSON yang dihasilkan oleh `run.py`. Training tidak dijalankan di dalam notebook.

---

## Repository structure

```
HFI-UNet/
├── run.py                                <- SATU-SATUNYA entry point training
├── README.md
├── requirements.txt
│
├── configs/
│   ├── default.yaml                      <- semua hyperparameter default
│   ├── experiment_1_architecture.yaml    <- skenario Exp1
│   ├── experiment_2_data_efficiency.yaml <- skenario Exp2
│   ├── experiment_3_loss_ablation.yaml   <- skenario Exp3
│   └── experiment_4_channel_ablation.yaml <- skenario Exp4
│
├── scripts/
│   ├── run_experiment1.sh                <- jalankan Exp1 penuh (semua varian × 5 seed)
│   ├── run_experiment2.sh
│   ├── run_experiment3.sh
│   └── run_experiment4.sh
│
├── src/                                  <- seluruh source code
│   ├── utils/          <- config loading, logging, file I/O, random seed
│   ├── data/           <- preprocessing, SDF generation, augmentation, Dataset class
│   ├── features/       <- analisis Hessian dan 6-channel builder (kontribusi utama)
│   ├── models/         <- UNetBase (baseline) dan UNetMultiHead (proposed)
│   ├── losses/         <- DiceLoss, SDFLoss, BoundaryLoss, CombinedLoss
│   ├── training/       <- Trainer, callbacks, LR scheduler, scenario runner
│   ├── inference/      <- prediction dan watershed post-processing
│   ├── evaluation/     <- AJI, PQ, Dice, Boundary F1
│   └── visualization/  <- plot channel, overlay prediksi, figure hasil
│
├── notebooks/          <- notebook visualisasi dan pembacaan hasil
├── docs/               <- research plan dan changelog
│
├── data/               <- gitignored; letakkan CryoNuSeg di sini
└── outputs/            <- gitignored; checkpoint dan hasil eksperimen tersimpan di sini
```

For the full API reference (every public function, its arguments, and code examples), see **[src/README.md](src/README.md)**.

---

## Configuration

Semua hyperparameter ada di `configs/default.yaml`. Tidak ada yang di-hardcode di source code. Config skenario hanya meng-override apa yang perlu diubah; sisanya mewarisi dari default.

```python
from src.utils.config_loader import load_scenario_config

# Load skenario config (deep-merge: default + base + per-experiment overrides)
scenario = load_scenario_config('configs/experiment_1_architecture.yaml')
# scenario['experiments'] = list of {name, config} per experiment
```

Key sections in `default.yaml`:

| Section | What it controls |
|---|---|
| `preprocessing` | stain normalization method, Gaussian smoothing sigma |
| `features` | Hessian sigma, eigenvalue thresholds, saddle point mode (soft/binary) |
| `augmentation` | flip/rotation probabilities, photometric jitter ranges |
| `model` | input channels, base filter count, network depth |
| `loss` | weights for Dice (`0.4`), SDF (`0.4`), and boundary (`0.2`) components |
| `training` | batch size, max epochs, learning rate, optimizer, early stopping patience |
| `inference` | SDF threshold, watershed min-distance and seed threshold, min instance area |
| `evaluation` | IoU threshold for PQ matching, pixel tolerance for Boundary F1 |

---

## Combined loss function

```
L_total = alpha * L_dice + beta * L_sdf + gamma * L_boundary
```

Default weights: `alpha = 0.4`, `beta = 0.4`, `gamma = 0.2`.

Each component targets a different aspect of the prediction:

- `L_dice` handles class imbalance between nucleus pixels and background.
- `L_sdf` (L1 regression) pushes the predicted distance field to be geometrically smooth, which helps boundary localization.
- `L_boundary` (weighted BCE, positive weight = 5.0) explicitly penalizes missed boundary pixels, which are a small fraction of the image but the most informative for instance separation.

Experiment 3 isolates each component by training with all eight combinations of the three terms.

---

## Research questions

Three questions drive the experimental design:

**RQ1:** Does injecting Hessian-derived Morse topological prior as multi-channel input significantly improve nucleus instance segmentation accuracy, compared to end-to-end learning with no geometric prior?

**RQ2:** Does the geometric prior reduce the amount of labeled training data needed to reach a given performance level?

**RQ3:** How much does each loss component contribute to boundary localization precision, and is the combined loss better than any single component alone?

---

## Evaluation metrics

| Metric | Level | What it measures |
|---|---|---|
| AJI (Aggregated Jaccard Index) | Instance | Overall instance overlap quality |
| PQ (Panoptic Quality) | Instance | Detection rate (RQ) x segmentation quality (SQ) |
| Dice coefficient | Semantic | Pixel-level foreground/background overlap |
| Boundary F1 (BF score) | Semantic | Boundary localization precision within 2-pixel tolerance |

AJI and PQ are the primary metrics. Dice and BF score provide supporting evidence about semantic accuracy and boundary precision respectively.

---

## Citation

To be added after publication.
