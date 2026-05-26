# Hessian-Guided Feature Injection U-Net for Enhanced Nucleus Instance Segmentation in Histopathology Images

> Dokumen Rencana Riset Lengkap
> Domain: Digital Image Processing / Biomedical Image Analysis
> Target Publikasi: Jurnal Internasional Terindeks (Q2/Q3)

---

## Daftar Isi

1. [Pendahuluan](#1-pendahuluan)
2. [Rumusan Masalah](#2-rumusan-masalah)
3. [Tujuan Penelitian](#3-tujuan-penelitian)
4. [Novelty dan Kontribusi](#4-novelty-dan-kontribusi)
5. [Tinjauan Pustaka dan Posisi Riset](#5-tinjauan-pustaka-dan-posisi-riset)
6. [Dataset](#6-dataset)
7. [Metodologi](#7-metodologi)
8. [Desain Eksperimen](#8-desain-eksperimen)
9. [Metrik Evaluasi](#9-metrik-evaluasi)
10. [Metode Pembanding](#10-metode-pembanding)
11. [Referensi Utama](#11-referensi-utama)

---

## 1. Pendahuluan

### 1.1 Latar Belakang

Analisis histopatologi merupakan prosedur standar emas dalam diagnosis kanker dan penyakit jaringan lainnya. Dalam proses ini, ahli patologi mengamati preparat jaringan yang telah diwarnai dengan pewarna Hematoxylin and Eosin (H&E) di bawah mikroskop untuk mengevaluasi morfologi sel secara visual. Inti sel (nucleus) menjadi objek pengamatan utama karena perubahan ukuran, bentuk, kerapatan, dan distribusi spasial nucleus merupakan indikator kuat dari kondisi patologis suatu jaringan.

Namun demikian, proses analisis manual oleh ahli patologi memiliki beberapa keterbatasan yang signifikan. Pertama, proses ini membutuhkan waktu yang sangat lama karena satu whole-slide image (WSI) dapat mengandung jutaan sel yang harus dianalisis satu per satu. Kedua, hasil analisis bersifat subjektif dan sangat bergantung pada pengalaman serta keahlian individu patologi, sehingga inter-observer variability menjadi masalah yang nyata. Ketiga, kelelahan pada patologi yang mengerjakan analisis dalam jumlah besar berpotensi menurunkan akurasi diagnosis.

Oleh karena itu, pengembangan sistem komputasi yang mampu melakukan **nucleus instance segmentation** secara otomatis dan akurat memiliki nilai klinis yang sangat tinggi. Nucleus instance segmentation tidak hanya mengidentifikasi piksel mana yang merupakan nucleus (segmentasi semantik), tetapi juga mampu memisahkan setiap nucleus sebagai entitas individual yang berbeda (segmentasi instansi). Kemampuan ini penting untuk perhitungan densitas sel, analisis morfologi per-instansi, serta kuantifikasi spasial distribusi sel.

### 1.2 Tantangan Utama

Nucleus instance segmentation pada citra histopatologi menghadapi beberapa tantangan teknis yang kompleks:

**Tantangan 1: Nucleus yang Saling Bersentuhan (Touching Nuclei)**
Dalam jaringan yang padat, nucleus sering kali saling bersentuhan atau bahkan tumpang tindih, sehingga batas antar instansi menjadi sangat sulit dibedakan, baik secara visual maupun secara komputasional.

**Tantangan 2: Variabilitas Morfologi yang Tinggi**
Nucleus dari organ yang berbeda, bahkan dari kondisi patologis yang berbeda, dapat memiliki ukuran, bentuk, dan intensitas warna yang sangat bervariasi. Tidak ada satu "template" nucleus yang bisa digunakan secara universal.

**Tantangan 3: Keterbatasan Data Berlabel**
Membuat anotasi ground truth untuk nucleus instance segmentation membutuhkan keahlian patologi terlatih dan waktu yang sangat besar. Akibatnya, dataset berlabel yang tersedia umumnya sangat terbatas jumlahnya dibandingkan dengan kebutuhan deep learning pada umumnya.

**Tantangan 4: Kehilangan Informasi Geometris**
Pendekatan pure end-to-end deep learning cenderung belajar fitur secara implisit dari data. Pada dataset kecil, network sering kali gagal mempelajari properti geometris yang relevan (curvature, blobiness, topology) secara memadai, sehingga kualitas boundary prediction menjadi rendah.

### 1.3 Motivasi Penelitian

Penelitian ini termotivasi oleh satu pertanyaan fundamental dalam domain digital image processing:

> *Apakah menginjeksikan explicit geometric prior yang diturunkan dari analisis sinyal klasik ke dalam deep neural network secara signifikan meningkatkan kualitas instance segmentation, khususnya dalam kondisi data yang terbatas?*

Hessian matrix analysis merupakan alat yang sangat powerful dalam DIP untuk menganalisis struktur lokal citra. Dari Hessian, kita dapat mengidentifikasi **Morse critical points** yang secara matematis mendefinisikan topologi permukaan intensitas citra: local maxima (puncak), local minima (lembah), dan saddle points (titik pelana). Dalam konteks nucleus segmentation, ketiga jenis titik kritis ini memiliki makna biologis yang langsung: local maxima berkorelasi dengan centroid nucleus, sedangkan saddle points berkorelasi dengan batas antara dua nucleus yang saling bersentuhan.

Insight inilah yang menjadi fondasi dari penelitian ini: **menggunakan Hessian-derived Morse critical points sebagai structured topological prior yang diinjeksikan ke U-Net**, memungkinkan network untuk memanfaatkan pengetahuan geometris yang eksplisit sejak tahap input, alih-alih mengandalkan kemampuan network untuk mempelajarinya secara implisit dari sedikit data.

---

## 2. Rumusan Masalah

Berdasarkan latar belakang yang telah diuraikan, penelitian ini merumuskan tiga pertanyaan riset utama:

**RQ1:** Apakah injeksi Hessian-derived Morse topological prior sebagai multi-channel input secara signifikan meningkatkan akurasi nucleus instance segmentation dibandingkan dengan pure end-to-end deep learning approach pada dataset yang terbatas?

**RQ2:** Apakah penggunaan topological prior dari Hessian analysis meningkatkan efisiensi data (data efficiency) dari network, dalam arti network dengan topological features memerlukan lebih sedikit sampel training untuk mencapai level performance yang ditargetkan?

**RQ3:** Apakah penggunaan combined loss function yang menggabungkan Dice loss, SDF regression loss, dan boundary-aware loss secara signifikan meningkatkan presisi boundary localization dibandingkan dengan penggunaan loss function tunggal, dan seberapa besar kontribusi individual dari setiap komponen loss?

---

## 3. Tujuan Penelitian

Sesuai dengan rumusan masalah di atas, penelitian ini bertujuan untuk:

1. Merancang dan mengimplementasikan pipeline nucleus instance segmentation berbasis injeksi fitur geometris Hessian-Morse sebagai multi-channel input ke arsitektur U-Net yang dimodifikasi.

2. Mengusulkan dan memvalidasi skema desain enam channel input yang secara eksplisit mengkodekan Morse critical points (local maxima, saddle points) dan properti geometris turunan Hessian (determinan, rasio eigenvalue, SDF approximation).

3. Mengevaluasi kontribusi pendekatan terhadap data efficiency melalui eksperimen dengan variasi jumlah data training (25%, 50%, 75%, 100%).

4. Mengusulkan dan memvalidasi combined loss function yang menggabungkan Dice loss, SDF regression loss, dan boundary-aware loss, serta menganalisis kontribusi individual setiap komponen.

5. Membandingkan performa metode yang diusulkan secara komprehensif terhadap metode-metode pembanding dari kategori classical DIP, standard deep learning, dan specialized nucleus segmentation methods.

---

## 4. Novelty dan Kontribusi

Penelitian ini mengajukan tiga kontribusi utama yang secara kolektif membentuk novelty yang jelas dan terdifferensiasi dari karya-karya sebelumnya.

### Kontribusi 1: Hessian-Morse Topological Prior sebagai Multi-Channel Input

Penelitian ini pertama kali mengusulkan penggunaan **Morse critical points yang diturunkan dari Hessian matrix analysis** sebagai explicit topological prior yang diinjeksikan ke dalam deep neural network dalam bentuk multi-channel input terstruktur. Pendekatan ini berbeda secara fundamental dari dua kategori metode yang ada:

- Metode klasik (Frangi filter, LoG) menggunakan Hessian hanya untuk deteksi struktur tanpa dikombinasikan dengan deep learning.
- Metode deep learning modern (HoVer-Net, TopoSeg) mengekstrak informasi topologis dari output atau loss function, bukan dari input.

Pendekatan ini mengisi celah yang belum dieksplorasi: **menggunakan topologi Hessian di sisi INPUT sebagai structured prior**, bukan di sisi output atau loss. Ini memungkinkan network untuk memanfaatkan prior knowledge geometris sejak awal proses feature extraction.

### Kontribusi 2: Desain Enam Channel Input Berbasis Morse Critical Points

Penelitian ini merancang skema enam channel input yang setiap channel-nya memiliki justifikasi matematis dari Morse theory dan differential geometry:

| Channel | Nama | Justifikasi Matematis |
|---------|------|----------------------|
| Ch-1 | Original H&E Image | Informasi warna dan tekstur dasar |
| Ch-2 | Local Maxima Map | Morse critical points: nucleus centroid candidates |
| Ch-3 | Saddle Point Map | Morse critical points: touching boundary candidates |
| Ch-4 | Hessian Determinant | Sign encodes topological character per pixel |
| Ch-5 | Classical SDF Approximation | Level set initialization dari curvature Hessian |
| Ch-6 | Eigenvalue Ratio | Blobiness measure untuk shape discrimination |

Desain ini secara khusus menonjolkan **Channel 3 (Saddle Point Map)** sebagai kontribusi terbaru karena belum pernah ada paper yang secara eksplisit menggunakan saddle point Hessian sebagai input feature channel untuk nucleus instance segmentation.

### Kontribusi 3: Combined Loss Function dengan SDF Regression

Penelitian ini mengusulkan combined loss function tiga komponen yang konsisten dengan representasi output SDF:

```
L_total = alpha * L_dice + beta * L_sdf + gamma * L_boundary
```

Di mana:
- `L_dice` menangani class imbalance pada level semantik
- `L_sdf` (L1/L2 regression terhadap ground truth SDF) mendorong prediksi boundary yang geometrically smooth
- `L_boundary` mendorong presisi lokalisasi batas instance

Kombinasi ini secara terkoordinasi memberikan supervision signal dari tiga aspek yang berbeda: pixel-level class balance, geometric continuity, dan boundary precision.

---

## 5. Tinjauan Pustaka dan Posisi Riset

### 5.1 Metode Klasik DIP untuk Nucleus Segmentation

Metode-metode klasik dalam DIP telah lama digunakan untuk nucleus segmentation sebelum era deep learning. Otsu thresholding dan morphological operations merupakan pendekatan paling sederhana yang memanfaatkan perbedaan intensitas antara nucleus dan background. Watershed segmentation kemudian menjadi standar de facto karena kemampuannya memisahkan nucleus yang berdekatan melalui analisis gradient landscape. Active contour (snake) models dan level set methods memberikan pendekatan yang lebih sophisticated dengan mendefinisikan batas nucleus sebagai kurva yang berevolusi mengikuti energy function.

Hessian-based methods seperti Frangi vesselness filter (1998) menggunakan eigenvalue Hessian untuk mendeteksi struktur blob dan tubular. Adaptasi dari filter ini untuk nucleus detection telah dilakukan, namun hasilnya masih terbatas karena tidak ada mekanisme untuk belajar dari data.

**Keterbatasan:** Metode klasik sangat sensitif terhadap noise, bergantung pada parameter yang harus di-tune secara manual, dan sulit beradaptasi terhadap variabilitas morfologi yang tinggi.

### 5.2 Deep Learning untuk Nucleus Instance Segmentation

**U-Net (Ronneberger et al., 2015)** merevolusi biomedical image segmentation dengan arsitektur encoder-decoder dan skip connections yang memungkinkan penggunaan konteks global dan lokal secara bersamaan. U-Net menjadi arsitektur baseline yang paling banyak digunakan.

**DCAN (Chen et al., 2016)** memperkenalkan konsep boundary-aware deep learning untuk nucleus segmentation dengan memprediksi contour map secara simultan dengan segmentation mask.

**HoVer-Net (Graham et al., 2019)** mengusulkan prediksi horizontal dan vertikal distance map dari setiap piksel nucleus ke centroid-nya, yang kemudian digunakan untuk instance separation melalui watershed. Ini merupakan salah satu metode paling influential dalam nucleus instance segmentation.

**StarDist (Schmidt et al., 2018)** merepresentasikan setiap nucleus sebagai star-convex polygon dan memprediksi distance dari setiap piksel ke boundary dalam berbagai arah sudut. Metode ini sangat populer di komunitas biologi.

**CellPose (Stringer et al., 2021)** menggunakan gradient flow yang menunjukkan arah dari setiap piksel menuju centroid nucleus terdekat, lalu melacak aliran gradien tersebut untuk delineasi instansi.

**TopoSeg (He et al., ICCV 2023)** mengintegrasikan informasi topologis dari probability map output network ke dalam loss function menggunakan persistent homology. Pendekatan ini memperbaiki segmentasi di area touching nuclei, namun menggunakan topologi di sisi output/loss, bukan di sisi input.

### 5.3 Posisi Riset Ini

Penelitian ini memiliki posisi yang jelas dan tidak tumpang tindih dengan karya-karya di atas:

```
Dimensi 1: Sumber informasi topologis
  [Classical DIP: Hessian as detector] -------- [Proposed: Hessian as INPUT prior] -- [TopoSeg: topology from OUTPUT]

Dimensi 2: Representasi output
  [Binary mask] ---- [Distance map (HoVer)] ---- [Proposed: SDF] ---- [Star polygon (StarDist)]

Dimensi 3: Prior knowledge
  [Implicit (pure E2E)] ---- [Proposed: Explicit Morse prior] ---- [Topology-constrained output (TopoSeg)]
```

Penelitian ini menempati posisi yang belum dieksplorasi: **explicit Morse topological prior di sisi input dengan SDF output representation**, yang merupakan kombinasi yang genuinely baru.

---

## 6. Dataset

### 6.1 CryoNuSeg (Dataset Utama)

**Nama Resmi:** CryoNuSeg: A Dataset for Nuclei Instance Segmentation of Cryosectioned H&E Stained Histological Images

**Referensi:** Mahbod et al., 2021

**Alasan Pemilihan:**
- Dataset yang relatif baru (2021) dan belum sesaturated MoNuSeg dengan metode pembanding
- Menggunakan cryosectioned tissue yang memiliki karakteristik berbeda dari standard H&E (lebih noisy, contrast lebih rendah), sehingga Hessian prior berpotensi menunjukkan keunggulan yang lebih jelas
- Evaluasi menggunakan Dice dan Jaccard yang sesuai dengan pendekatan segmentasi dalam DIP
- Diversity organ yang tinggi memungkinkan analisis generalisasi

**Spesifikasi Dataset:**

| Properti | Detail |
|----------|--------|
| Jumlah gambar | 30 gambar |
| Jumlah organ | 10 organ berbeda |
| Gambar per organ | 3 gambar |
| Format anotasi | Instance-level polygon mask |
| Modalitas | H&E stained cryosectioned tissue |
| Resolusi | Variabel, rata-rata sekitar 512x512 piksel |

**10 Organ yang Tercakup:**
1. Adrenal gland
2. Larynx
3. Lymph node
4. Medullary thyroid cancer
5. Meningioma
6. Neuroblastoma
7. Oral cavity cancer
8. Salivary gland
9. Skin
10. Testis

**Strategi Train/Test Split:**
Mengikuti protokol standar yang direkomendasikan dalam paper CryoNuSeg:
- Training set: 24 gambar (8 organ, 3 gambar per organ)
- Test set: 6 gambar (2 organ berbeda yang tidak ada di training set)

Pendekatan ini menguji kemampuan generalisasi cross-organ dari model, yang merupakan skenario yang lebih realistis secara klinis.

### 6.2 Preprocessing Dataset

**Langkah 1: Normalisasi Warna**
Stain normalization menggunakan metode Macenko atau Vahadane untuk menstandardisasi variasi pewarnaan H&E antar gambar yang berbeda. Ini penting karena intensitas warna yang berbeda-beda dapat mempengaruhi konsistensi Hessian features.

**Langkah 2: Patch Extraction**
Setiap gambar dipotong menjadi patch-patch berukuran 256x256 piksel dengan stride 128 piksel (50% overlap) untuk augmentasi data. Dari 24 gambar training, diharapkan menghasilkan sekitar 1.500 hingga 2.500 patch setelah cropping.

**Langkah 3: Ground Truth SDF Generation**
Untuk setiap instance mask pada ground truth, dihitung Signed Distance Function menggunakan `scipy.ndimage.distance_transform_edt`. Nilai SDF bersifat negatif di dalam nucleus dan positif di luar, dengan zero-crossing tepat pada batas nucleus.

```python
from scipy.ndimage import distance_transform_edt

def generate_sdf(instance_mask):
    # Untuk setiap instance, hitung signed distance
    sdf = np.zeros_like(instance_mask, dtype=np.float32)
    for instance_id in np.unique(instance_mask)[1:]:
        binary = (instance_mask == instance_id).astype(np.float32)
        dist_inside = distance_transform_edt(binary)
        dist_outside = distance_transform_edt(1 - binary)
        sdf += (dist_inside - dist_outside)
    # Normalisasi ke range [-1, 1]
    sdf = np.clip(sdf / sdf.max(), -1, 1)
    return sdf
```

**Langkah 4: Data Augmentation**

Karena Channel 2 hingga 6 merupakan turunan matematis dari Channel 1, augmentasi tidak bisa diterapkan secara seragam ke semua channel. Strategi dua-tier berikut diterapkan untuk menjaga konsistensi matematis antar channel.

**Tier 1: Augmentasi Geometris (diterapkan ke semua 6 channel + GT SDF secara bersamaan)**

Augmentasi geometris bersifat aman untuk semua channel karena eigenvalue Hessian adalah besaran yang invariant terhadap transformasi ortogonal. Artinya, nilai λ₁ dan λ₂ di suatu piksel tidak berubah ketika gambar di-flip atau di-rotate, titik tersebut hanya berpindah lokasi. Oleh karena itu, seluruh tensor 6-channel beserta ground truth SDF cukup di-transform bersama-sama tanpa perlu re-komputasi Hessian.

| Augmentasi | Parameter | Keterangan |
|------------|-----------|------------|
| Random horizontal flip | p = 0.5 | Eigenvalue invariant terhadap flip |
| Random vertical flip | p = 0.5 | Eigenvalue invariant terhadap flip |
| Random rotation | 0 / 90 / 180 / 270 derajat, p = 0.5 | Invariant terhadap rotasi ortogonal |
| Random crop | Output 256x256 dari patch lebih besar | Hanya mengambil region berbeda |

**Tier 2: Augmentasi Fotometrik (diterapkan ke raw image, lalu Hessian di-recompute)**

Augmentasi yang mengubah nilai intensitas piksel tidak boleh diaplikasikan langsung ke Channel 1 tanpa menyesuaikan Hessian channels. Jika Channel 1 diubah kecerahannya sementara Channel 2-6 tetap dari gambar asli, terjadi inkonsistensi yang akan membingungkan network. Solusinya adalah menerapkan augmentasi fotometrik ke raw image terlebih dahulu, kemudian seluruh Hessian channels di-recompute dari raw image yang sudah diaugmentasi tersebut.

| Augmentasi | Parameter | Keterangan |
|------------|-----------|------------|
| Brightness adjustment | Factor 0.8 hingga 1.2 | Simulasi variasi eksposur |
| Contrast adjustment | Factor 0.8 hingga 1.2 | Simulasi variasi kontras preparat |
| Gaussian noise | Sigma 0.01 hingga 0.03 | Simulasi noise sensor kamera |
| Stain augmentation (HED) | Jitter di HED color space | Paling penting untuk H&E, simulasi variasi pewarnaan antar laboratorium |

Stain augmentation di HED (Hematoxylin-Eosin-DAB) color space adalah augmentasi yang paling direkomendasikan untuk citra H&E karena mensimulasikan variasi pewarnaan yang merupakan sumber variabilitas terbesar antar preparat di CryoNuSeg. Augmentasi ini dapat diimplementasikan menggunakan library `albumentations` dengan transform `HueSaturationValue` yang diaplikasikan di HED space, atau menggunakan fungsi khusus dari library `staintools`.

```python
import albumentations as A
from albumentations import HueSaturationValue, RandomBrightnessContrast, GaussNoise

# Augmentasi Tier 1: Geometris (apply ke semua channel + SDF)
geometric_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
], additional_targets={
    'ch2': 'image', 'ch3': 'image', 'ch4': 'image',
    'ch5': 'image', 'ch6': 'image', 'sdf': 'image'
})

# Augmentasi Tier 2: Fotometrik (apply ke raw image saja, lalu recompute Hessian)
photometric_transform = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussNoise(var_limit=(0.01, 0.03), p=0.3),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, p=0.4),
])

def augment_sample(raw_image, hessian_channels, gt_sdf):
    # Step 1: Augmentasi fotometrik pada raw image
    augmented_raw = photometric_transform(image=raw_image)['image']

    # Step 2: Recompute semua Hessian channels dari raw image yang sudah diaugmentasi
    ch1, ch2, ch3, ch4, ch5, ch6 = compute_all_channels(augmented_raw)

    # Step 3: Augmentasi geometris pada semua channel sekaligus
    result = geometric_transform(
        image=ch1, ch2=ch2, ch3=ch3, ch4=ch4,
        ch5=ch5, ch6=ch6, sdf=gt_sdf
    )
    return result
```

**Catatan tentang Ground Truth SDF:** Augmentasi geometris yang diaplikasikan ke GT SDF tetap menghasilkan SDF yang valid karena nilai SDF hanya bergantung pada jarak ke boundary, bukan pada orientasi absolut. Setelah flip atau rotasi, jarak setiap piksel ke boundary nucleus yang baru tidak berubah, hanya posisinya yang berpindah.

---

## 7. Metodologi

Pipeline penelitian ini terdiri dari tiga tahap utama yang saling berkaitan secara matematis dan konseptual.

```
[Raw H&E Image]
      |
      v
[Stage 1: Preprocessing dan Hessian Feature Extraction]
      |
      v
[Stage 2: 6-Channel Feature Engineering]
      |
      v
[Stage 3: Modified U-Net Training dengan SDF Output]
      |
      v
[Stage 4: Watershed Post-processing untuk Instance Separation]
      |
      v
[Instance Segmentation Result]
```

### Stage 1: Preprocessing dan Hessian Analysis

#### 1.1 Channel Extraction

Dari gambar H&E RGB, dilakukan ekstraksi channel yang optimal untuk deteksi nucleus. Nucleus pada H&E staining menyerap hematoxylin yang berwarna biru-ungu, sehingga informasinya paling kuat pada channel biru. Dilakukan konversi ke grayscale dengan pembobotan khusus yang menekankan channel biru:

```
I_nucleus = 0.2 * R + 0.1 * G + 0.7 * B
```

Kemudian dilakukan inversi sehingga nucleus tampak sebagai bright blob (local maximum) pada image hasil:

```
I_processed = 255 - I_nucleus
```

#### 1.2 Gaussian Smoothing

Gaussian smoothing dengan sigma = 1.0 diaplikasikan untuk menekan noise sambil mempertahankan informasi struktural:

```
I_smooth = G_sigma * I_processed
```

Di mana G_sigma adalah Gaussian kernel dengan sigma = 1.0. Pemilihan sigma ini merupakan trade-off antara noise suppression dan preservation of boundary detail.

#### 1.3 Komputasi Hessian Matrix

Hessian matrix H(x, y) pada setiap piksel dihitung menggunakan second-order partial derivatives:

```
H(x,y) = | Ixx  Ixy |
          | Ixy  Iyy |
```

Di mana:
- `Ixx = d²I/dx²` (second derivative dalam arah x)
- `Iyy = d²I/dy²` (second derivative dalam arah y)
- `Ixy = d²I/dxdy` (mixed second derivative)

Derivatives ini dihitung menggunakan Sobel operator yang diaplikasikan secara berulang:

```python
from scipy.ndimage import sobel

def compute_hessian(image):
    Ix = sobel(image, axis=1)   # first derivative x
    Iy = sobel(image, axis=0)   # first derivative y
    Ixx = sobel(Ix, axis=1)     # second derivative xx
    Iyy = sobel(Iy, axis=0)     # second derivative yy
    Ixy = sobel(Ix, axis=0)     # mixed derivative xy
    return Ixx, Ixy, Iyy
```

#### 1.4 Eigenvalue Decomposition

Dari Hessian matrix, dihitung eigenvalue lambda_1 dan lambda_2 pada setiap piksel menggunakan formula analytical untuk matriks 2x2:

```
trace = Ixx + Iyy
det   = Ixx * Iyy - Ixy^2
disc  = sqrt(max(0, (trace/2)^2 - det))

lambda_1 = trace/2 + disc   (larger eigenvalue)
lambda_2 = trace/2 - disc   (smaller eigenvalue)
```

#### 1.5 Identifikasi Morse Critical Points

Berdasarkan tanda (sign) dari eigenvalue, setiap piksel diklasifikasikan ke dalam kategori Morse critical points:

| Kondisi | Jenis Titik | Makna Biologis |
|---------|-------------|----------------|
| lambda_1 < 0 dan lambda_2 < 0 | Local Maximum | Candidate nucleus centroid |
| lambda_1 > 0 dan lambda_2 > 0 | Local Minimum | Background region |
| lambda_1 dan lambda_2 berbeda tanda | Saddle Point | Candidate touching boundary |
| Gradient mendekati nol, eigenvalue kecil | Flat Region | Undifferentiated region |

### Stage 2: Desain dan Konstruksi 6-Channel Input

#### Channel 1: Original H&E Image (Grayscale)

```
Ch1 = I_processed (normalized ke [0, 1])
```

Menyediakan informasi dasar tentang distribusi intensitas dan tekstur yang dibutuhkan network untuk membedakan nucleus dari struktur jaringan lainnya.

#### Channel 2: Local Maxima Map (Nucleus Centroid Candidates)

```
Ch2(x,y) = 1  jika lambda_1(x,y) < -threshold AND lambda_2(x,y) < -threshold
           AND I_processed(x,y) adalah regional maximum dalam neighborhood N
         = 0  selainnya
```

Implementasi dilakukan dengan morphological reconstruction untuk menemukan regional maxima yang signifikan. Channel ini memberikan network titik-titik awal yang kemungkinan besar adalah centroid nucleus.

#### Channel 3: Saddle Point Map (Touching Boundary Candidates)

Ini adalah channel paling novel dan kritis untuk instance segmentation:

```
Ch3(x,y) = |lambda_1(x,y) * lambda_2(x,y)|  jika lambda_1 dan lambda_2 berbeda tanda
          = 0                               jika lambda_1 dan lambda_2 sama tanda
```

Versi soft (kontinu) ini lebih baik dari binary map karena menunjukkan derajat "saddle-ness" dari setiap piksel. Piksel dengan nilai tinggi pada channel ini adalah kandidat kuat untuk batas antara dua nucleus yang touching.

**Justifikasi Matematis:**
Titik saddle pada permukaan intensitas citra terjadi tepat di mana dua nucleus yang berdekatan berbagi boundary. Di titik ini, intensitas meningkat ke arah masing-masing nucleus (curvature negatif dalam arah tersebut) tetapi menurun ke arah background (curvature positif). Ini menghasilkan tanda eigenvalue yang berlawanan, yang merupakan definisi tepat dari saddle point dalam Morse theory.

#### Channel 4: Hessian Determinant

```
Ch4(x,y) = lambda_1(x,y) * lambda_2(x,y) = det(H)
```

Nilai ini mengkodekan karakter topologis setiap piksel. Karena det(H) = λ₁·λ₂, tanda determinan mencerminkan hubungan tanda antar eigenvalue:

- `det(H) > 0` DAN `trace(H) < 0` (λ₁ < 0, λ₂ < 0): curvature negatif ke **semua** arah → **local maximum** → interior nucleus
- `det(H) > 0` DAN `trace(H) > 0` (λ₁ > 0, λ₂ > 0): curvature positif ke **semua** arah → **local minimum** → background region
- `det(H) < 0` (λ₁ dan λ₂ berlawanan tanda): curvature naik di satu arah, turun di arah lain → **saddle point** → batas antar nucleus yang touching
- `det(H) ≈ 0`: inflection point atau flat region → edge yang lemah atau background homogen

Channel ini kemudian dinormalisasi menggunakan sigmoid function untuk menjaga nilai dalam range yang stabil.

#### Channel 5: Classical SDF Approximation (Level Set Initialization)

Hubungan antara curvature level set dan Hessian digunakan untuk membuat aproksimasi kasar dari Signed Distance Function:

```
kappa(x,y) = (lambda_1 + lambda_2) / 2  (mean curvature)
```

SDF approximation dibangun dengan asumsi bahwa mean curvature berkorelasi negatif dengan jarak dari boundary. Pada interior nucleus, κ bernilai negatif (permukaan intensitas cekung ke bawah), sehingga `sdf_approx = -tanh(κ · scale) = -tanh(negatif) = positif`. Dengan demikian, area interior nucleus mendapat **nilai SDF positif besar**, area boundary mendapat nilai mendekati nol, dan area background mendapat nilai mendekati nol atau sedikit negatif. Konvensi tanda ini konsisten dengan GT SDF generation yang menggunakan `dist_inside - dist_outside` (positif di dalam nucleus).

```python
def compute_sdf_approximation(lambda1, lambda2):
    mean_curvature = (lambda1 + lambda2) / 2
    # Invert dan scale untuk approximasi SDF
    sdf_approx = -np.tanh(mean_curvature * scale_factor)
    return sdf_approx
```

Channel ini berfungsi sebagai "initial guess" yang diinformasikan secara geometris untuk network dalam memprediksi SDF output yang akurat.

#### Channel 6: Eigenvalue Ratio (Blobiness Measure)

```
Ch6(x,y) = min(|lambda_1|, |lambda_2|) / (max(|lambda_1|, |lambda_2|) + epsilon)
```

Nilai channel ini mendekati **1.0** untuk struktur isotropic (lingkaran sempurna, cocok dengan bentuk nucleus ideal — ketika |λ₁| ≈ |λ₂|) dan mendekati **0** untuk struktur elongated atau anisotropic (pembuluh darah, serat jaringan — ketika salah satu eigenvalue mendominasi). Formula ini konsisten dengan Frangi vesselness filter yang telah dikutip dalam penelitian ini (Frangi et al., 1998). Channel ini membantu network membedakan nucleus dari struktur non-nuclear yang mungkin memiliki intensitas serupa.

#### Normalisasi dan Concatenation

Semua channel dinormalisasi secara independen ke range [0, 1] menggunakan min-max normalization yang dihitung dari training set. Keenam channel kemudian di-concatenate menjadi tensor 6-channel:

```python
input_tensor = np.concatenate([Ch1, Ch2, Ch3, Ch4, Ch5, Ch6], axis=-1)
# Shape: (H, W, 6) per patch
```

### Stage 3: Modified U-Net Architecture dengan SDF Output

#### 3.1 Modifikasi Arsitektur

Arsitektur U-Net yang digunakan adalah U-Net standar dengan modifikasi minimal untuk mendukung 6-channel input dan multi-head output:

```
Input Layer: (256, 256, 6)  <-- dimodifikasi dari (256, 256, 3)
    |
Encoder Block 1: Conv(64) -> Conv(64) -> MaxPool
    |
Encoder Block 2: Conv(128) -> Conv(128) -> MaxPool
    |
Encoder Block 3: Conv(256) -> Conv(256) -> MaxPool
    |
Encoder Block 4: Conv(512) -> Conv(512) -> MaxPool
    |
Bottleneck: Conv(1024) -> Conv(1024)
    |
Decoder Block 4: UpConv(512) + Skip -> Conv(512) -> Conv(512)
    |
Decoder Block 3: UpConv(256) + Skip -> Conv(256) -> Conv(256)
    |
Decoder Block 2: UpConv(128) + Skip -> Conv(128) -> Conv(128)
    |
Decoder Block 1: UpConv(64) + Skip -> Conv(64) -> Conv(64)
    |
    +----------+----------+
    |          |          |
Output 1    Output 2   Output 3
(Semantic   (SDF Map)  (Boundary
  Mask)                  Map)
```

**Output Head 1 - Semantic Mask:**
Layer Conv(1) dengan sigmoid activation. Memprediksi probabilitas setiap piksel adalah nucleus (foreground) atau bukan.

**Output Head 2 - SDF Map:**
Layer Conv(1) dengan tanh activation (karena SDF memiliki nilai positif dan negatif). Memprediksi nilai SDF untuk setiap piksel.

**Output Head 3 - Boundary Map:**
Layer Conv(1) dengan sigmoid activation. Memprediksi probabilitas setiap piksel berada pada batas nucleus.

#### 3.2 Combined Loss Function

Loss function total adalah kombinasi tertimbang dari tiga komponen:

```
L_total = alpha * L_dice + beta * L_sdf + gamma * L_boundary
```

**Komponen 1: Dice Loss (L_dice)**

```
L_dice = 1 - (2 * |P ∩ G|) / (|P| + |G|)
```

Di mana P adalah predicted semantic mask dan G adalah ground truth semantic mask. Dice loss menangani masalah class imbalance antara piksel nucleus dan piksel background.

**Komponen 2: SDF Regression Loss (L_sdf)**

```
L_sdf = (1/N) * sum(|SDF_pred(i) - SDF_gt(i)|)   [L1 Loss]
```

Loss ini mendorong network untuk memprediksi SDF yang akurat secara geometris. Penggunaan L1 loss (bukan L2) memberikan robustness terhadap outlier dan tidak over-penalizes large errors di dekat centroid nucleus.

**Komponen 3: Boundary-Aware Loss (L_boundary)**

```
L_boundary = BCE(B_pred, B_gt) dengan weight tinggi pada piksel boundary
```

Di mana B_gt adalah binary boundary map yang diekstrak dari ground truth dengan morphological gradient. Loss ini secara eksplisit mendorong presisi pada piksel-piksel batas nucleus.

**Bobot Loss (nilai awal, akan dioptimasi dalam ablation study):**

```
alpha = 0.4  (Dice Loss)
beta  = 0.4  (SDF Regression Loss)
gamma = 0.2  (Boundary-Aware Loss)
```

### Stage 4: Post-processing untuk Instance Separation

Setelah network menghasilkan SDF map, proses berikut diterapkan untuk mendapatkan instance segmentation:

**Langkah 1: Threshold SDF untuk Mendapatkan Semantic Mask**

Dengan konvensi positif di dalam yang digunakan secara konsisten (GT SDF = `dist_inside - dist_outside`), piksel nucleus memiliki SDF positif:
```python
semantic_mask = (SDF_pred > 0).astype(np.uint8)
```

**Langkah 2: Identifikasi Instance Seeds**

Local maxima dari SDF (yang berkorelasi dengan centroid nucleus, karena nilai SDF paling tinggi di pusat nucleus) diidentifikasi sebagai seeds untuk watershed:
```python
from skimage.feature import peak_local_max
seeds = peak_local_max(SDF_pred, min_distance=5, threshold_abs=0.3)
```

**Langkah 3: Marker-based Watershed**

Watershed dijalankan pada lanskap `-SDF_pred` (dinegasi) sehingga centroid nucleus menjadi titik terendah (lembah) dan watershed dapat memisahkan instance dengan benar dari titik-titik tersebut ke arah luar:
```python
from skimage.segmentation import watershed
markers = label(seeds)
instance_map = watershed(-SDF_pred, markers, mask=semantic_mask)
```

**Langkah 4: Post-processing Cleaning**
- Hapus instance dengan area terlalu kecil (kemungkinan false positive)
- Isi lubang kecil dalam setiap instance mask menggunakan morphological closing

---

## 8. Desain Eksperimen

### Eksperimen 1: Ablation Study Arsitektur (Menjawab RQ1)

Eksperimen ini membandingkan metode yang diusulkan dengan baseline end-to-end deep learning untuk membuktikan kontribusi Hessian feature injection.

| Konfigurasi | Input | Output | Loss |
|-------------|-------|--------|------|
| Baseline-1: U-Net Vanilla | 1 channel (grayscale) | Binary mask | Dice loss |
| Baseline-2: U-Net RGB | 3 channel (RGB) | Binary mask | Dice loss |
| Baseline-3: U-Net + SDF | 1 channel (grayscale) | SDF + Semantic | L_dice + L_sdf |
| Proposed | 6 channel (Hessian) | SDF + Semantic + Boundary | L_total |

**Ablation Channel (sub-eksperimen):**

| Konfigurasi | Channel yang Digunakan |
|-------------|----------------------|
| Hessian-2ch | Ch1 + Ch2 (tanpa saddle point) |
| Hessian-3ch | Ch1 + Ch2 + Ch3 (dengan saddle point) |
| Hessian-4ch | Ch1 + Ch2 + Ch3 + Ch4 |
| Hessian-5ch | Ch1 + Ch2 + Ch3 + Ch4 + Ch5 |
| Hessian-6ch | Semua channel (proposed) |

Sub-eksperimen ini membuktikan kontribusi inkremental setiap channel dan menjawab apakah setiap channel benar-benar memberikan informasi non-redundant.

**Setup:**
- Semua konfigurasi menggunakan arsitektur encoder-decoder yang identical
- 100% training data
- Training hingga konvergensi (early stopping patience = 20 epoch)
- Setiap eksperimen diulang 3 kali dengan random seed berbeda
- Laporan: mean ± std dari semua metrik

### Eksperimen 2: Data Efficiency Study (Menjawab RQ2)

Eksperimen ini mengevaluasi kemampuan metode yang diusulkan untuk mencapai performa tinggi dengan data terbatas.

| Konfigurasi Data | Jumlah Gambar Training |
|-----------------|----------------------|
| 25% data | 6 gambar |
| 50% data | 12 gambar |
| 75% data | 18 gambar |
| 100% data | 24 gambar |

Setiap variasi data dibandingkan antara:
- **Baseline (U-Net RGB):** Pure end-to-end tanpa Hessian prior
- **Proposed:** Hessian-guided 6-channel

**Metrik Tambahan: Epoch to Target**
Target performance ditetapkan berdasarkan 90% dari final AJI score U-Net RGB pada 100% data. Metrik ini mengukur seberapa cepat setiap konfigurasi mencapai level performance yang dianggap "useful":

```
Epoch_to_target = epoch pertama dimana AJI_val >= 0.9 * AJI_baseline_full
```

**Visualisasi yang Diharapkan:**
Plot learning curve (AJI vs epoch) untuk setiap variasi data, menunjukkan bahwa proposed method mencapai target performance lebih cepat dan lebih konsisten dibandingkan baseline pada semua variasi data.

### Eksperimen 3: Ablation Loss Function (Menjawab RQ3)

Eksperimen ini mengisolasi kontribusi setiap komponen loss function.

| Konfigurasi | L_dice | L_sdf | L_boundary |
|-------------|--------|-------|------------|
| Loss-1: Dice Only | alpha=1.0 | 0 | 0 |
| Loss-2: SDF Only | 0 | beta=1.0 | 0 |
| Loss-3: Boundary Only | 0 | 0 | gamma=1.0 |
| Loss-4: Dice + SDF | 0.5 | 0.5 | 0 |
| Loss-5: Dice + Boundary | 0.5 | 0 | 0.5 |
| Loss-6: SDF + Boundary | 0 | 0.5 | 0.5 |
| Loss-7: Equal Weight (0.33+0.33+0.33) | 0.33 | 0.33 | 0.33 |
| Loss-8: Proposed (0.4+0.4+0.2) | 0.4 | 0.4 | 0.2 |

**Analisis yang Diharapkan:**
Dari eksperimen ini diharapkan terlihat bahwa:
- L_dice sendiri menghasilkan segmentasi yang reasonable tapi boundary kurang presisi
- L_sdf sendiri menghasilkan SDF yang smooth tapi mungkin semantic accuracy kurang
- L_boundary sendiri tidak cukup karena tidak ada panduan untuk interior nucleus
- Kombinasi tiga komponen memberikan hasil terbaik secara keseluruhan

### Eksperimen 4: Perbandingan dengan State-of-the-Art

Metode yang diusulkan dibandingkan dengan semua metode pembanding pada test set penuh CryoNuSeg.

---

## 9. Metrik Evaluasi

### 9.1 AJI (Aggregated Jaccard Index) -- Metrik Utama

AJI merupakan metrik standard untuk nucleus instance segmentation yang pertama kali diperkenalkan bersama dataset MoNuSeg. AJI mengukur kualitas segmentasi pada level instansi, bukan hanya level piksel.

**Formula:**

```
AJI = sum_i |G_i ∩ P_sigma(i)| / (sum_i |G_i ∪ P_sigma(i)| + sum_j |P_j|)
```

Di mana:
- G_i adalah ground truth instance ke-i
- P_sigma(i) adalah predicted instance yang paling banyak overlap dengan G_i
- Sigma adalah matching assignment yang memaksimalkan total overlap
- Sum_j mencakup semua predicted instance yang tidak ter-assign (false positives)

**Interpretasi:**
- AJI = 1.0: prediksi sempurna
- AJI mendekati 0: prediksi sangat buruk
- AJI lebih informatif dari Dice karena memperhitungkan instance-level matching, false positives, dan false negatives

### 9.2 PQ (Panoptic Quality) -- Metrik Utama

PQ adalah metrik modern yang memiliki dekomposisi yang elegan dan interpretable:

```
PQ = SQ * RQ
```

Di mana:
- **SQ (Segmentation Quality):** Rata-rata IoU dari instance yang berhasil di-match
- **RQ (Recognition Quality):** F1 score dari detection (TP, FP, FN di level instansi)

```
SQ = sum_{(p,g) in TP} IoU(p,g) / |TP|
RQ = |TP| / (|TP| + 0.5*|FP| + 0.5*|FN|)
```

**Threshold matching:** Predicted instance dan ground truth instance dianggap match jika IoU > 0.5.

**Keunggulan PQ:** Memisahkan "kualitas segmentasi" dari "kualitas deteksi", sehingga analisis lebih informatif. Misalnya, metode dengan AJI tinggi tapi PQ rendah mungkin mendeteksi banyak instansi dengan tepat tapi boundary-nya tidak akurat.

### 9.3 Dice Coefficient -- Metrik Tambahan

```
Dice = 2 * |P ∩ G| / (|P| + |G|)
```

Dievaluasi pada level semantik (nucleus vs background) untuk menunjukkan kualitas segmentasi keseluruhan pada level piksel.

### 9.4 Boundary F1 Score (BF Score) -- Metrik Tambahan

```
BF = 2 * BP * BR / (BP + BR)

BP = |{p in P_boundary | min dist(p, G_boundary) <= d}| / |P_boundary|
BR = |{g in G_boundary | min dist(g, P_boundary) <= d}| / |G_boundary|
```

Di mana d adalah threshold toleransi jarak (biasanya 2-3 piksel). BF score mengukur seberapa akurat predicted boundary berada relatif terhadap ground truth boundary, yang relevan untuk membuktikan klaim boundary-awareness dari metode ini.

---

## 10. Metode Pembanding

Empat metode pembanding dipilih secara strategis untuk membentuk spektrum perbandingan yang clean dan sufficient: dari classical DIP, standard deep learning, hingga specialized instance segmentation. Keempat metode ini dipilih karena masing-masing memainkan peran naratif yang unik dan tidak redundant satu sama lain.

### Metode 1: Frangi Blob Filter (Classical DIP, 1998)

**Referensi:** Frangi, A. F., et al. (1998). Multiscale vessel enhancement filtering. MICCAI 1998.

**Deskripsi:**
Frangi filter menggunakan eigenvalue Hessian matrix untuk menghasilkan blob probability map pada setiap piksel. Filter ini merupakan implementasi klasik dari analisis Hessian yang sama persis dengan fondasi matematis dari metode yang diusulkan, namun tanpa komponen deep learning apapun. Blob probability map yang dihasilkan kemudian di-threshold dan diproses dengan watershed untuk menghasilkan instance segmentation.

**Peran dalam Narrative:**
Perbandingan dengan Frangi secara langsung menjawab pertanyaan: *"Apakah Hessian analysis sendiri sudah cukup, atau komponen deep learning memang diperlukan?"* Jika proposed method secara signifikan mengungguli Frangi, ini membuktikan bahwa deep learning component memberikan added value yang nyata di atas pure classical signal processing.

```
Frangi (Hessian only, no learning)  -->  membuktikan keterbatasan classical approach
Proposed (Hessian + DL)             -->  membuktikan sinergi classical + deep learning
```

### Metode 2: U-Net Vanilla (Standard Deep Learning, 2015)

**Referensi:** Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015.

**Deskripsi:**
U-Net standar dengan input 3-channel (RGB atau grayscale) dan output binary segmentation mask. Training menggunakan Dice loss. Post-processing watershed diterapkan pada predicted mask untuk menghasilkan instance separation, sehingga perbandingan tetap fair pada level instance output.

**Peran dalam Narrative:**
Ini adalah main ablation baseline yang paling fundamental. Perbandingan langsung antara U-Net Vanilla (tanpa Hessian prior) dan proposed method (dengan Hessian prior) menjawab research question utama: *"Apakah injeksi Hessian topological prior secara signifikan meningkatkan performa dibanding pure end-to-end approach?"* Ini adalah perbandingan yang tidak bisa dihilangkan dari paper manapun yang mengklaim kontribusi feature injection.

### Metode 3: HoVer-Net (Specialized Instance Segmentation, 2019)

**Referensi:** Graham, S., et al. (2019). HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images. Medical Image Analysis.

**Deskripsi:**
HoVer-Net memprediksi tiga output secara simultan: semantic mask, horizontal distance map, dan vertical distance map dari setiap piksel nucleus ke centroid-nya. Gradient dari HoVer maps kemudian digunakan untuk instance separation melalui watershed. HoVer-Net merupakan metode yang paling berpengaruh dalam nucleus instance segmentation dan masih menjadi referensi standar di hampir semua paper terbaru di domain ini.

**Peran dalam Narrative:**
HoVer-Net adalah "gold standard" yang harus dihadapi. Perbandingan dengan HoVer-Net menunjukkan bahwa proposed method kompetitif dengan metode specialized yang dirancang khusus untuk nucleus instance segmentation. Ini juga menarik secara arsitektur: keduanya memprediksi geometric representation (HoVer maps vs SDF), namun proposed method menambahkan topological prior di sisi input.

### Metode 4: StarDist (Practical Tool, 2018/2022)

**Referensi:** Schmidt, U., et al. (2018). Cell detection with star-convex polygons. MICCAI 2018. Weigert, M., and Schmidt, U. (2022). Nuclei instance segmentation and classification in histopathology images with StarDist. ISBIC 2022.

**Deskripsi:**
StarDist merepresentasikan setiap nucleus sebagai star-convex polygon dengan memprediksi distance dari setiap piksel ke boundary nucleus dalam berbagai arah sudut (biasanya 32 arah). Instance segmentation diperoleh melalui Non-Maximum Suppression pada polygon candidates. StarDist memiliki implementasi yang sangat matang dan digunakan secara luas sebagai practical tool di laboratorium biologi.

**Peran dalam Narrative:**
StarDist memberikan perspektif practical relevance. Banyak biolog dan klinisi sudah familiar dengan StarDist sebagai go-to tool untuk cell segmentation. Menunjukkan bahwa proposed method kompetitif atau bahkan mengungguli StarDist memberikan argumen kuat bahwa metode ini layak dipertimbangkan sebagai alternatif praktis.

### Ringkasan Metode Pembanding

| Metode | Tahun | Kategori | Peran Naratif |
|--------|-------|----------|---------------|
| Frangi Blob Filter | 1998 | Classical DIP | "Hessian saja tidak cukup" |
| U-Net Vanilla | 2015 | Standard Deep Learning | "DL tanpa prior kurang optimal" |
| HoVer-Net | 2019 | Specialized Instance Seg | "Kompetitif dengan SOTA" |
| StarDist | 2018/2022 | Practical Tool | "Kompetitif dengan tools praktisi" |

### Narrative Arc yang Terbentuk

Keempat metode ini membentuk argumen yang progresif dan meyakinkan:

```
[Frangi]       Classical Hessian saja tidak cukup karena tidak bisa belajar dari data
     |
     v
[U-Net]        Pure deep learning tidak optimal karena tidak memanfaatkan
               geometric prior yang tersedia
     |
     v
[HoVer-Net]    Metode specialized yang dirancang untuk instance segmentation
               pun bisa disaingi dengan pendekatan yang lebih principled
     |
     v
[StarDist]     Bahkan tools yang sudah dipakai praktisi bisa ditandingi,
               menunjukkan practical relevance dari metode ini
     |
     v
[Proposed]     Sinergi antara Hessian topological prior dan deep learning
               memberikan hasil terbaik secara konsisten
```

---

## 11. Referensi Utama

Referensi-referensi berikut merupakan fondasi teoritis dan empiris yang paling relevan untuk penelitian ini:

**Dataset dan Benchmark:**
- Mahbod, A., et al. (2021). CryoNuSeg: A dataset for nuclei instance segmentation of cryosectioned H&E stained histological images. *Computers in Biology and Medicine*, 132, 104349.

**Arsitektur Deep Learning:**
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.
- Oktay, O., et al. (2018). Attention U-Net: Learning where to look for the pancreas. *MIDL 2018*.
- Zhou, Z., et al. (2018). UNet++: A nested U-Net architecture for medical image segmentation. *DLMIA 2018*.

**Nucleus Instance Segmentation:**
- Graham, S., et al. (2019). HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images. *Medical Image Analysis*, 58.
- Schmidt, U., et al. (2018). Cell detection with star-convex polygons. *MICCAI 2018*.
- Stringer, C., et al. (2021). Cellpose: A generalist algorithm for cellular segmentation. *Nature Methods*, 18.
- He, H., et al. (2023). TopoSeg: Topology-Aware Nuclear Instance Segmentation. *ICCV 2023*.

**Hessian dan Classical DIP:**
- Frangi, A. F., et al. (1998). Multiscale vessel enhancement filtering. *MICCAI 1998*.
- Lindeberg, T. (1998). Feature detection with automatic scale selection. *International Journal of Computer Vision*, 30.

**Signed Distance Function dan Level Set:**
- Osher, S., & Sethian, J. A. (1988). Fronts propagating with curvature-dependent speed: Algorithms based on Hamilton-Jacobi formulations. *Journal of Computational Physics*, 79.
- Mendelson, T., et al. (2025). Boundary-Aware Instance Segmentation in Microscopy Imaging. *arXiv preprint*.

**Morse Theory dan Topology:**
- Milnor, J. (1963). Morse Theory. *Princeton University Press*.
- Wang, B., et al. (2021). Topology-aware segmentation using discrete Morse theory. *ICLR 2021*.

**Loss Functions:**
- Sudre, C. H., et al. (2017). Generalised Dice overlap as a deep learning loss function for highly unbalanced segmentations. *DLMIA 2017*.

---

*Dokumen ini merupakan rencana riset yang bersifat hidup dan dapat diperbarui seiring dengan perkembangan penelitian. Versi terakhir diperbarui sesuai diskusi terbaru.*
