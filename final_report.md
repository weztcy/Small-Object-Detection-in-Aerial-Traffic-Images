# Small Object Detection in Aerial Traffic Images

## 1. Ringkasan hasil

Proyek ini melatih detektor pejalan kaki dan kendaraan pada citra udara perkotaan **VisDrone2019-DET** menggunakan arsitektur **Ultralytics YOLO11s** (`yolo11s.pt`), lalu mengukur dampak inferensi berubin (*tiled inference*) terhadap objek berukuran kecil, padat, dan mengalami oklusi beserta biaya waktu inferensinya. Seluruh komputasi *computer vision* berat (pelatihan 30 epoch, evaluasi grid *validation*, evaluasi *holdout* `test-dev`, *benchmark* latensi, dan verifikasi inferensi CLI) dijalankan di cloud menggunakan **Google Colab GPU (`NVIDIA A100-SXM4-80GB`)**, sedangkan audit/persiapan data awal, pemulihan *smoke test*, regenerasi visualisasi PNG, dan aplikasi **Streamlit** dijalankan secara lokal di Windows 11.

- **Model & mode terpilih:** Checkpoint terbaik `baseline-01` (`outputs/artifacts/runs/baseline-01/weights/best.pt`, SHA-256 `ad71a6c89a15caf25fba5117ef88416486482a81c12bd3f664e2fae51f27b193`) dipasangkan dengan konfigurasi tiling **`tile_640_ov20_nms50`** (ukuran tile `640×640`, *overlap* `20%`, *merge NMS IoU* `0.50`, *operating point* `conf ≥ 0.25`, `max_det = 500`) yang dipilih pada split `val` berdasarkan kriteria utama **recall objek kecil tertinggi** (`51.35%` vs `34.42%` pada gambar utuh).
- **Hasil utama pada split akhir (`test-dev`, 1.610 citra, 75.102 GT valid):**
  - **mAP@0.50:0.95:** meningkat dari **`16.80%`** (gambar utuh) menjadi **`19.61%`** (`+2.81` poin persentase / pp).
  - **mAP@0.50:** meningkat dari **`29.56%`** menjadi **`35.23%`** (`+5.67` pp).
  - **Recall objek kecil (`area < 1.024 px²`, n = 50.816):** melonjak dari **`28.24%`** (`14.352` cocok) menjadi **`45.37%`** (`23.056` cocok, **`+17.13` pp**).
  - **Recall oklusi berat (`occ = 2`, n = 6.989):** meningkat dari **`19.49%`** menjadi **`30.98%`** (`+11.49` pp).
  - **Biaya latensi (100 citra `test-dev`, FP32, `NVIDIA A100-SXM4-80GB`):** median latensi naik dari **`12.36 ms`** (1 tile, rata-rata `80.4 FPS`) menjadi **`21.72 ms`** (rata-rata `5.7` tile/citra, rata-rata `46.8 FPS`, rasio median `1.76×`).
- **Keterbatasan utama:**
  1. Model dilatih pada citra utuh tereskalasi (`imgsz=640`) tanpa pelatihan berbasis *crop/tile*, sehingga objek super-kecil dan kerumunan sangat padat masih menghasilkan *false negative* (`27.752` objek kecil tidak terdeteksi pada `test-dev`).
  2. Presisi pada *operating point* `conf ≥ 0.25` turun dari `67.47%` (gambar utuh) menjadi `56.54%` (tiling) akibat bertambahnya deteksi *false positive* (`31.676` vs `15.317`) dan duplikasi parsial pada batas ubin (`2.460` pasangan satu-kelas dengan IoU ≥ `0.40`).
  3. Di lingkungan lokal tanpa GPU CUDA (`CPU Intel Core i9-9900K`), inferensi tiling memakan waktu ~`662–796 ms`/citra (8 tile pada resolusi `1920×1080`), jauh lebih lambat dibanding latensi cloud GPU (`21.72 ms` median pada A100).

---

## 2. Data dan kualitas

### Sumber, lisensi, dan bobot pretrained
- **Sumber dataset:** Paket lokal read-only [dataset/raw/](dataset/raw/) (`VisDrone2019-DET-train`, `VisDrone2019-DET-val`, `VisDrone2019-DET-test-dev`) beserta manifest SHA-256 pada [dataset/manifests/](dataset/manifests/). Dataset VisDrone2019-DET disediakan oleh tim AISKYEYE (Tianjin University) untuk keperluan riset non-komersial dan evaluasi akademik sesuai ketentuan [VisDrone2018-DET-toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit).
- **Bobot pretrained awal:** `yolo11s.pt` dari rilis resmi Ultralytics (`https://github.com/ultralytics/assets/releases`, dilatih awal pada COCO). Perlu dicatat bahwa kode sumber `ultralytics` (`8.4.227`) menggunakan lisensi AGPL-3.0 (atau lisensi komersial Ultralytics).

### Format anotasi, aturan label, dan unit prediksi
Setiap baris anotasi VisDrone memiliki 8 kolom `left, top, width, height, score, category, truncation, occlusion` (dengan penanganan baris yang memiliki koma penutup).
- **Kelas target evaluasi & pemetaan internal (`0–9`):** kategori resmi `1..10` dipetakan berturut-turut ke indeks YOLO `0..9`: `1: pedestrian`, `2: people`, `3: bicycle`, `4: car`, `5: van`, `6: truck`, `7: tricycle`, `8: awning-tricycle`, `9: bus`, `10: motor`.
- **Perlakuan *ignored region* (`category = 0`), `others` (`category = 11`), dan `score = 0`:**
  - **Saat training (`exclude_from_yolo_labels`):** citra mentah pada `dataset/raw/` dipertahankan baca-saja (ditautkan lewat *symlink*/*hardlink* ke `outputs/artifacts/data/prepared/images/`). Kategori `0`, `11`, dan anotasi ber-`score=0` dikecualikan dari berkas label YOLO `outputs/artifacts/data/prepared/labels/`, sementara seluruh metadata asli disimpan di `outputs/artifacts/data/prepared/gt_records.json`.
  - **Saat evaluasi:** deteksi yang tidak cocok dengan ground truth valid namun tumpang tindih dengan *ignored region* (`category = 0`) dengan `IoF ≥ 0.50` diabaikan (tidak dihitung sebagai *false positive*), mengikuti aturan toolkit VisDrone.
- **Unit prediksi & definisi irisan:** unit prediksi adalah bounding box objek pada koordinat piksel citra asli (`xyxy` / `ltwh`). **Objek kecil** ditetapkan sebelum eksperimen sebagai box dengan luas `< 1.024 px²` (`32 × 32` piksel persegi pada citra asli). Kelompok oklusi dicatat sebagai `0` (tanpa oklusi), `1` (parsial), dan `2` (oklusi berat).

### Rekonsiliasi data, perbaikan, dan audit kebocoran
Seluruh pemeriksaan manifest SHA-256 (17.258 berkas citra + anotasi di 3 split) mencatat **0 ketidakcocokan**. Ringkasan rekonsiliasi dari [outputs/artifacts/data/audit.json](outputs/artifacts/data/audit.json) dan [outputs/artifacts/data/splits_meta.json](outputs/artifacts/data/splits_meta.json):

| Split | Berkas Mentah | Citra Valid | Citra Negatif | Box Target Valid (1–10) | Objek Kecil (`<32²`) | *Ignored Region* (`cat=0`) | `others` (`cat=11`) | Kepadatan Rata-rata (box/citra) | Median Luas (px²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 6.471 | 6.471 | 0 | 343.204 | 207.524 (60,47%) | 8.811 | 1.532 | 53,04 (min 1, maks 902) | 680,0 |
| `val` | 548 | 548 | 0 | 38.759 | 26.575 (68,56%) | 1.378 | 32 | 70,73 (min 1, maks 317) | 520,0 |
| `test-dev` | 1.610 | 1.610 | 0 | 75.102 | 50.816 (67,66%) | 2.180 | 265 | 46,65 (min 1, maks 461) | 480,0 |

- **Masalah & perbaikan ([outputs/artifacts/data/issues.csv](outputs/artifacts/data/issues.csv)):**
  - `non_positive_box` (3 baris di `train`): box berdimensi `w=3, h=0`; `w=4, h=0`; `w=10, h=0` dikeluarkan pada level baris (*excluded_row*).
  - `trailing_comma_repaired` (1 berkas di `train`, `9999974_00000_d_0000053.txt`): 34 baris memiliki koma penutup dan berhasil diperbaiki (*repaired*).
- **Pemeriksaan kebocoran lintas split:**
  - **Duplikat SHA-256 persis lintas split:** `0` kasus.
  - **Tumpang tindih ID sekuens (`seq_<id>`):** `24` ID sekuens muncul di `train` dan `val` sekaligus (karakteristik bawaan pembagian resmi VisDrone2019-DET), dan **`0` sekuens menyentuh `test-dev`** (split holdout sepenuhnya terpisah secara sekuens).
  - **Kandidat kemiripan perseptual (`dhash` jarak Hamming ≤ 4):** `34` pasangan frame yang ditinjau dan dipertahankan karena merupakan frame berbeda atau pencahayaan serupa tanpa kebocoran identik ke holdout.
- **Determinisme manifest:** `run.py prepare` dijalankan dua kali secara lokal dan satu kali di Google Colab; ketiganya menghasilkan [outputs/artifacts/data/splits.csv](outputs/artifacts/data/splits.csv) dengan **SHA-256 identik**: `c209fb47741408b88fc6ed963ad24ae6fa48427eb71f7084184d130308905407` (pasca-migrasi jalur ke `outputs/`).
- **Uji khusus proyek ([outputs/artifacts/data/selftest_report.json](outputs/artifacts/data/selftest_report.json)):** uji konversi pada `val__0000001_02999_d_0000005` (127 box valid, 1 *ignored region*, galat koordinat round-trip maks `0.00128 px`) dan uji evaluator sintetis (TP=2, FP duplikat=1, prediksi terabaikan di *ignored region*=1) keduanya lulus.

---

## 3. Metode dan eksperimen

- **Arsitektur & pelatihan baseline (`baseline-01`):**
  - Model: **YOLO11s** (`yolo11s.pt`, 9,42 juta parameter, 21,4 GFLOPs) dengan input citra utuh `imgsz=640`, `batch=16`, `epochs=30`, optimizer `AdamW` (`lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`), `amp=true`, `patience=8`, `seed=42`, `deterministic=True`, dan augmentasi hanya pada `train` (`mosaic=1.0`, `mixup=0.1`, `fliplr=0.5`, `translate=0.1`, `scale=0.5`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`).
  - Lingkungan eksekusi pelatihan utama & evaluasi: **Google Colab** (Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.227`, GPU **`NVIDIA A100-SXM4-80GB`** VRAM `79.25 GB`, RAM `167.05 GB`), durasi pelatihan `1.170,74` detik (~19,5 menit) untuk 30 epoch penuh.
- **Catatan kegagalan & pemulihan *smoke test* (`smoke-01`):**
  - Pada eksekusi awal di Google Colab, perintah `smoke-01` gagal dengan error `No labels found` karena pemanggilan `Path.resolve()` pada daftar subset gambar melepaskan *symlink* Linux dari `outputs/artifacts/data/prepared/images/` kembali ke `dataset/raw/`. Pelatihan utama `baseline-01` tidak terdampak karena memakai `dataset.yaml` berbasis direktori.
  - Penyebab diperbaiki pada [src/pipeline.py](src/pipeline.py) dengan mengganti `.resolve()` menjadi `os.path.abspath(...)`, lalu `smoke-01` dijalankan ulang pada lingkungan lokal (Python `3.12.10`, CPU, 2 epoch pada 32 citra latih / 16 citra val, durasi `60,44 s`) dan lulus seluruh pemeriksaan: loss terbatas (`losses_finite: true`), pemuatan ulang checkpoint dari proses baru (`fresh_process_reload: true`), verifikasi bentuk tensor `[173, 4]` & ID kelas `0..9`, serta overlay ukuran asli `1920×1080` pada [outputs/artifacts/runs/smoke-01/smoke_overlay.png](outputs/artifacts/runs/smoke-01/smoke_overlay.png).
- **Desain *tiled inference* & pemilihan pada `validation`:**
  - Menggunakan checkpoint `best.pt` yang sama (`baseline-01`), dilakukan perbandingan mode gambar utuh (`imgsz=640`, `nms_iou=0.60`) melawan 3 kandidat *tiling* beresolusi penuh yang menjamin cakupan 100% area citra, pelacakan offset `(x1, y1)`, padding tepi deterministik bila dimensi < `tile_size`, pemetaan balik ke piksel asli, dan penggabungan **global class-aware NMS** (`max_det=500`).
  - **Kriteria pemilihan terkunci** ([configs/project.yaml](configs/project.yaml)): (1) *recall* objek kecil tertinggi pada *operating point* (`conf ≥ 0.25`, `IoU ≥ 0.50`), (2) *tie-breaker* `AP@0.50:0.95`, (3) latensi median terendah.

| Kandidat (`val`, n = 548 citra, 38.759 GT) | Mode | AP@0.50:0.95 | AP@0.50 | Recall Overall | Recall Objek Kecil (`<32²`) | Latensi Median (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `full_image` (`imgsz=640`) | `full_image` | 20,40% | 35,14% | 47,61% | 34,42% | **11,68** |
| **`tile_640_ov20_nms50` (Terpilih)** | `tiled` | **24,69%** | 43,12% | **60,31%** | **51,35%** | **15,21** |
| `tile_640_ov25_nms45` | `tiled` | 24,61% | **43,19%** | 60,21% | 51,27% | 16,60 |
| `tile_512_ov25_nms50` | `tiled` | 23,75% | 42,27% | 59,86% | 51,21% | 19,44 |

Konfigurasi **`tile_640_ov20_nms50`** unggul pada metrik primer (*small object recall* `51,35%`), sekaligus mencatat `AP@0.50:0.95` tertinggi (`24,69%`) dan latensi tiling terendah (`15,21 ms` pada `val`). Protokol evaluasi kemudian dibekukan pada [outputs/artifacts/evaluation/protocol.json](outputs/artifacts/evaluation/protocol.json) sebelum membuka `test-dev`.

---

## 4. Hasil dan analisis kesalahan

### Perbandingan metrik utama dan per kelas pada holdout (`test-dev`)
Seluruh angka pada `test-dev` (1.610 citra, 75.102 GT valid, evaluator kompatibel VisDrone-DET dengan *all-point AP* dan penolakan FP pada *ignored region* `IoF ≥ 0.50`):

| Kelas (ID Resmi) | Dukungan GT | Utuh AP@0.50 (%) | Tiling AP@0.50 (%) | Utuh AP@0.50:0.95 (%) | Tiling AP@0.50:0.95 (%) | Selisih AP@0.50 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pedestrian` (1) | 21.006 | 26,64 | **37,86** | 10,23 | **14,53** | +11,22 |
| `people` (2) | 6.376 | 10,81 | **19,16** | 3,45 | **6,19** | +8,35 |
| `bicycle` (3) | 1.302 | 8,44 | **16,21** | 3,25 | **6,45** | +7,77 |
| `car` (4) | 28.074 | 70,42 | **77,31** | 43,24 | **48,67** | +6,89 |
| `van` (5) | 5.771 | 27,11 | **37,63** | 18,42 | **25,95** | +10,52 |
| `truck` (6) | 2.659 | **39,11** | 37,60 | **24,50** | 23,01 | -1,51 |
| `tricycle` (7) | 530 | 16,25 | **22,06** | 8,93 | **11,72** | +5,81 |
| `awning-tricycle` (8) | 599 | 13,46 | **14,07** | 7,70 | **7,77** | +0,61 |
| `bus` (9) | 2.940 | **54,08** | 51,52 | **37,22** | 35,58 | -2,56 |
| `motor` (10) | 5.845 | 29,25 | **38,86** | 11,03 | **16,23** | +9,61 |
| **Rata-rata (mAP)** | **75.102** | **29,56** | **35,23** | **16,80** | **19,61** | **+5,67** |

Catatan: kelas berbadan besar (`truck`, `bus`) sedikit turun pada mode tiling (`-1,51` pp dan `-2,56` pp pada AP@0.50) karena kendaraan panjang lebih berisiko terpotong oleh batas ubin `640×640`.

### Recall pada irisan objek kecil & oklusi (`test-dev`, `conf ≥ 0.25`, `IoU ≥ 0.50`)

| Irisan Evaluasi | Dukungan GT | Utuh Cocok | Utuh Recall (%) | Tiling Cocok | Tiling Recall (%) | Kenaikan (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` (Semua GT) | 75.102 | 31.762 | 42,29 | 41.207 | **54,87** | +12,58 |
| `small` (`area < 1.024 px²`) | 50.816 | 14.352 | 28,24 | 23.056 | **45,37** | **+17,13** |
| `non_small` (`area ≥ 1.024 px²`) | 24.286 | 17.410 | 71,69 | 18.151 | **74,74** | +3,05 |
| `occlusion_0_no` | 42.219 | 21.517 | 50,97 | 26.645 | **63,11** | +12,14 |
| `occlusion_1_partial` | 25.894 | 8.883 | 34,31 | 12.397 | **47,88** | +13,57 |
| `occlusion_2_heavy` | 6.989 | 1.362 | 19,49 | 2.165 | **30,98** | +11,49 |

Pada *operating point* yang sama: Gambar Utuh mencatat `TP=31.762`, `FP=15.317`, `ignored_preds=830`, `precision=67,47%`; Tiling mencatat `TP=41.207`, `FP=31.676`, `ignored_preds=2.467`, `precision=56,54%`. Tidak ada metrik yang bernilai `N/A` pada `test-dev` karena seluruh 10 kelas dan seluruh irisan memiliki dukungan GT ≥ 530.

### Latensi inferensi (`test-dev`, 100 citra setelah 5 *warm-up*, `FP32`, `NVIDIA A100-SXM4-80GB`)

| Mode | Rata-rata Tile | Median (ms) | Mean (ms) | p95 (ms) | IQR (ms) | Crop/Pad (ms) | Forward+NMS Tile (ms) | Mapping+Global NMS (ms) | Throughput Rata-rata |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_image` | 1,0 | 12,36 | 12,44 | 12,99 | 0,28 | 0,00 | 12,09 | 0,35 | 80,4 FPS |
| `tile_640_ov20_nms50` | 5,7 | 21,72 | 21,35 | 27,26 | 4,75 | 0,15 | 20,67 | 0,53 | 46,8 FPS |

*Overhead* CPU untuk pemotongan/padding tile (`0,15 ms`) dan penggabungan global NMS (`0,53 ms`) sangat kecil (< 3,5% total waktu); kenaikan latensi didominasi oleh eksekusi *forward pass* model pada ~5,7 ubin per citra.

### Analisis kesalahan dan batas generalisasi ([outputs/artifacts/evaluation/holdout/test-dev/error_analysis.json](outputs/artifacts/evaluation/holdout/test-dev/error_analysis.json))
- **False negative objek kecil & oklusi berat:** Meskipun tiling menurunkan *false negative* objek kecil dari `36.458` menjadi `27.752` (`-23,9%` kegagalan) dan oklusi berat dari `5.583` menjadi `4.778`, kerumunan pejalan kaki berjarak piksel sangat sempit serta kendaraan terhalang vegetasi/bangunan tetap sulit dipisahkan pada resolusi fitur `P3/P4`.
- **Risiko duplikasi di perbatasan tile:** Terdapat `2.460` pasangan prediksi satu-kelas dengan IoU ≥ `0.40` setelah global NMS (`merge_nms_iou=0.50`), misalnya kotak kendaraan terpotong sebagian di tepi tile yang gagal tertekan penuh oleh kotak utuh dari tile bertetangga.
- **Pertukaran kelas (*class confusion*) terbanyak pada mode tiling:** `car -> van` (`2.822`), `van -> car` (`2.687`), `pedestrian -> people` (`491`), `car -> truck` (`458`), `bus -> truck` (`436`), `motor -> bicycle` (`371`), dan `bicycle -> motor` (`320`).
- **Temuan dari ke-6 PNG wajib ([outputs/visualizations/](outputs/visualizations/)):**
  1. [outputs/visualizations/01_class_distribution.png](outputs/visualizations/01_class_distribution.png): Ketimpangan kelas tajam antar-split (`car` dan `pedestrian` mendominasi, sedangkan `tricycle`, `awning-tricycle`, dan `bus` minoritas).
  2. [outputs/visualizations/02_area_and_occlusion.png](outputs/visualizations/02_area_and_occlusion.png): Mayoritas box di ketiga split (`60,5%–68,6%`) berada di bawah batas objek kecil `1.024 px²`, dan ~`43,8%–56,6%` objek berada dalam kondisi oklusi parsial atau berat.
  3. [outputs/visualizations/03_training_curves.png](outputs/visualizations/03_training_curves.png): Loss `train`/`val` (`box`, `cls`, `dfl`) turun stabil hingga epoch 30 dengan `mAP@0.50:0.95` internal YOLO mencapai `0.223` tanpa tanda *overfitting*.
  4. [outputs/visualizations/04_full_image_vs_tiling.png](outputs/visualizations/04_full_image_vs_tiling.png): Tiling konsisten meningkatkan AP@0.50 pada 8 dari 10 kelas (terbesar pada `pedestrian` +11,22 pp dan `van` +10,52 pp) dan meningkatkan *recall* pada semua irisan ukuran dan oklusi.
  5. [outputs/visualizations/05_latency_comparison.png](outputs/visualizations/05_latency_comparison.png): Sebaran latensi `full_image` sangat rapat (`IQR 0,28 ms`), sedangkan tiling bervariasi mengikuti resolusi citra (`IQR 4,75 ms`, `14,7–27,9 ms`).
  6. [outputs/visualizations/06_aerial_examples.png](outputs/visualizations/06_aerial_examples.png): Menampilkan 3 adegan `test-dev` dari sekuens berbeda: keberhasilan tiling pada citra super-padat `test-dev__9999938_00000_d_0000207` (`119/451` objek kecil terdeteksi vs hanya `13/451` pada gambar utuh), kasus tantangan/gagal `test-dev__0000063_00500_d_0000001` (`108/284` vs `79/284`, masih banyak FN di kerumunan jauh), dan adegan malam/padat `test-dev__0000066_01097_d_0000002` (`162/248` vs `138/248`).

---

## 5. Reproduksi dan artefak

### Perintah aktual eksekusi
**Lokal (Windows 11, `.venv` Python `3.12.10`):**
```powershell
C:\Users\Dimas\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py selftest --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py visualize --protocol outputs/artifacts/evaluation/protocol.json
```

**Cloud Google Colab (Linux, Python `3.13.16`, `NVIDIA A100-SXM4-80GB`, via [notebooks/VisDrone_Colab_CV_Pipeline.ipynb](notebooks/VisDrone_Colab_CV_Pipeline.ipynb)):**
```bash
python run.py audit --config configs/project.yaml
python run.py prepare --config configs/project.yaml
python run.py selftest --config configs/project.yaml
python run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
python run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01
python run.py evaluate --config configs/project.yaml --phase holdout --protocol outputs/artifacts/evaluation/protocol.json
# Contoh inferensi CLI & uji error/kosong:
python run.py predict --protocol outputs/artifacts/evaluation/protocol.json --input dataset/raw/VisDrone2019-DET-val/VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg --output outputs/artifacts/predictions/sample
```

### Tautan artefak utama
- **Konfigurasi, kode, & dependensi:** [run.py](run.py), [configs/project.yaml](configs/project.yaml), [requirements.txt](requirements.txt), [notebooks/VisDrone_Colab_CV_Pipeline.ipynb](notebooks/VisDrone_Colab_CV_Pipeline.ipynb), modul [src/](src/).
- **Audit & manifest data:** [outputs/artifacts/data/audit.json](outputs/artifacts/data/audit.json), [outputs/artifacts/data/issues.csv](outputs/artifacts/data/issues.csv), [outputs/artifacts/data/splits.csv](outputs/artifacts/data/splits.csv), [outputs/artifacts/data/splits_meta.json](outputs/artifacts/data/splits_meta.json), [outputs/artifacts/data/selftest_report.json](outputs/artifacts/data/selftest_report.json), [outputs/artifacts/data/prepared/dataset.yaml](outputs/artifacts/data/prepared/dataset.yaml).
- **Pelatihan & checkpoint:**
  - Smoke test: [outputs/artifacts/runs/smoke-01/run_summary.json](outputs/artifacts/runs/smoke-01/run_summary.json), [outputs/artifacts/runs/smoke-01/results.csv](outputs/artifacts/runs/smoke-01/results.csv), [outputs/artifacts/runs/smoke-01/weights/best.pt](outputs/artifacts/runs/smoke-01/weights/best.pt), [outputs/artifacts/runs/smoke-01/weights/last.pt](outputs/artifacts/runs/smoke-01/weights/last.pt), [outputs/artifacts/runs/smoke-01/smoke_overlay.png](outputs/artifacts/runs/smoke-01/smoke_overlay.png).
  - Baseline utama: [outputs/artifacts/runs/baseline-01/run_summary.json](outputs/artifacts/runs/baseline-01/run_summary.json), [outputs/artifacts/runs/baseline-01/results.csv](outputs/artifacts/runs/baseline-01/results.csv), [outputs/artifacts/runs/baseline-01/weights/best.pt](outputs/artifacts/runs/baseline-01/weights/best.pt), [outputs/artifacts/runs/baseline-01/weights/last.pt](outputs/artifacts/runs/baseline-01/weights/last.pt).
- **Evaluasi & protokol:** [outputs/artifacts/evaluation/protocol.json](outputs/artifacts/evaluation/protocol.json), [outputs/artifacts/evaluation/validation/val/candidates_comparison.csv](outputs/artifacts/evaluation/validation/val/candidates_comparison.csv), [outputs/artifacts/evaluation/holdout/test-dev/full_image/metrics.json](outputs/artifacts/evaluation/holdout/test-dev/full_image/metrics.json), [outputs/artifacts/evaluation/holdout/test-dev/tile_640_ov20_nms50/metrics.json](outputs/artifacts/evaluation/holdout/test-dev/tile_640_ov20_nms50/metrics.json), [outputs/artifacts/evaluation/holdout/test-dev/latency_benchmark.json](outputs/artifacts/evaluation/holdout/test-dev/latency_benchmark.json), [outputs/artifacts/evaluation/holdout/test-dev/error_analysis.json](outputs/artifacts/evaluation/holdout/test-dev/error_analysis.json).
- **Inferensi CLI & verifikasi:** [outputs/artifacts/predictions/verification.csv](outputs/artifacts/predictions/verification.csv), [outputs/artifacts/predictions/sample/0000001_02999_d_0000005_predictions.json](outputs/artifacts/predictions/sample/0000001_02999_d_0000005_predictions.json), [outputs/artifacts/predictions/sample/0000001_02999_d_0000005_eval.txt](outputs/artifacts/predictions/sample/0000001_02999_d_0000005_eval.txt), [outputs/artifacts/predictions/sample/0000001_02999_d_0000005_overlay.png](outputs/artifacts/predictions/sample/0000001_02999_d_0000005_overlay.png), [outputs/artifacts/predictions/mixed_folder/batch_summary.json](outputs/artifacts/predictions/mixed_folder/batch_summary.json), [outputs/artifacts/predictions/empty_test/0000001_02999_d_0000005_predictions.json](outputs/artifacts/predictions/empty_test/0000001_02999_d_0000005_predictions.json).
- **Visualisasi PNG wajib:** [outputs/visualizations/01_class_distribution.png](outputs/visualizations/01_class_distribution.png), [outputs/visualizations/02_area_and_occlusion.png](outputs/visualizations/02_area_and_occlusion.png), [outputs/visualizations/03_training_curves.png](outputs/visualizations/03_training_curves.png), [outputs/visualizations/04_full_image_vs_tiling.png](outputs/visualizations/04_full_image_vs_tiling.png), [outputs/visualizations/05_latency_comparison.png](outputs/visualizations/05_latency_comparison.png), [outputs/visualizations/06_aerial_examples.png](outputs/visualizations/06_aerial_examples.png).

### Aplikasi Streamlit & tangkapan layar
Jalankan aplikasi Streamlit secara lokal dari root proyek:
```powershell
.\.venv\Scripts\streamlit.exe run app/app.py
```
Kode sumber aplikasi berada di [app/app.py](app/app.py) dengan tema gelap aktif di [.streamlit/config.toml](.streamlit/config.toml) dan [app/.streamlit/config.toml](app/.streamlit/config.toml). Seluruh halaman telah diverifikasi tampil penuh dalam dark mode dan lolos uji interaktif (`AppTest`):
1. **Halaman 1 — Ringkasan & Evaluasi:** [outputs/screenshots/full page/screenshot 01.png](outputs/screenshots/full%20page/screenshot%2001.png)
2. **Halaman 2 — Perbandingan Gambar Utuh vs Tiling:** [outputs/screenshots/full page/screenshot 02.png](outputs/screenshots/full%20page/screenshot%2002.png)
3. **Halaman 3 — Uji Inferensi & Validasi Input:** [outputs/screenshots/full page/screenshot 03.png](outputs/screenshots/full%20page/screenshot%2003.png)

---

## Checklist Verifikasi Akhir

- [x] Dependensi tercatat, konfigurasi dapat dibaca, dan perintah dari root proyek telah dijalankan dengan input yang didokumentasikan.
- [x] Audit merekonsiliasi jumlah gambar dan anotasi. Manifest split dapat dibuat ulang, pemeriksaan kebocoran tercatat, dan hash split sama dengan yang dipakai run serta evaluator (`c209fb47741408b88fc6ed963ad24ae6fa48427eb71f7084184d130308905407`).
- [x] Smoke test lulus (`smoke-01` terverifikasi lengkap pasca-perbaikan symlink). Baseline (`baseline-01`, 30 epoch di Colab A100) dan pembanding tiling sesuai rancangan proyek telah dijalankan. Log, metrik per epoch, checkpoint terbaik, serta checkpoint terakhir tersedia untuk setiap model yang dilatih.
- [x] Protokol berdasarkan validation tersedia (`outputs/artifacts/evaluation/protocol.json`). Checkpoint dan pengaturan yang tercatat dapat dimuat ulang. Semua holdout (`test-dev`) dan irisan wajib memiliki metrik, jumlah sampel, serta prediksi pada ruang koordinat asli.
- [x] Uji CLI mencakup input tunggal, folder campuran, kesalahan input, dan keluaran kosong yang dapat diuji (`outputs/artifacts/predictions/verification.csv`). Hasil tertulis JSON cocok dengan overlay dan berkas evaluator (`count = 110`).
- [x] Semua PNG wajib (`01`–`06`) dibuat ulang dari artefak tersimpan, telah dibuka, dan cocok dengan tabel, split, serta contoh yang dirujuk.
- [x] Aplikasi Streamlit dapat dijalankan (`app/app.py`), dark mode berfungsi, dan setiap halaman memiliki PNG full-page yang sudah diperiksa di `outputs/screenshots/`.
- [x] `final_report.md` melaporkan hasil aktual, batasan, log kegagalan yang berpengaruh, perintah reproduksi, dan tautan relatif yang telah diuji.
