# Small Object Detection in Aerial Traffic Images

Latih detektor pejalan kaki dan kendaraan dari foto udara perkotaan. Ukur dampak inferensi berubin pada objek kecil, padat, atau mengalami oklusi, sekaligus catat biaya waktu inferensinya.

## 1. Persiapan dan keluaran

Jadikan folder tempat `TASK.md` berada sebagai root proyek. Kerjakan tahap 1–10 dan jalankan pipeline pada dataset lokal. Simpan `dataset/raw/` dan `dataset/manifests/` sebagai sumber baca-saja. Tulis data turunan, prediksi, dan catatan eksekusi pada jalur keluaran di bawah. Pakai path relatif, termasuk pada perintah, konfigurasi, dan laporan.

1. Inventarisasi versi Python, perangkat CPU/GPU, RAM/VRAM, dan ruang kosong. Gunakan **Ultralytics YOLO** (`ultralytics`) sebagai tech stack utama proyek ini, pilih lingkungan Python yang kompatibel dengan paket CPU/GPU yang dipakai, dan buat virtual environment. Simpan versi dependensi yang benar-benar dipakai di `requirements.txt`. Catat perangkat, versi framework, sumber bobot awal, dan seed. Gunakan seed 42 sebagai titik awal yang dapat diganti lewat konfigurasi.
2. Catat lisensi atau ketentuan sumber yang tersedia dan asal bobot pretrained di laporan. Kerjakan eksperimen lokal dan gunakan gambar lokal untuk uji serta visualisasi.

### Urutan eksekusi

Dari root proyek, pilih interpreter Python yang kompatibel dengan paket CPU atau GPU yang dipakai. Buat lingkungan virtual, pasang dependensi, lalu jalankan perintah berikut satu per satu. Lanjutkan setelah artefak tahap sebelumnya memenuhi pemeriksaan pada bagian terkait. Jadikan `run.py` dan `configs/project.yaml` jalur standar. Simpan path input, seed, parameter eksperimen, dan aturan evaluasi di konfigurasi agar dapat diperiksa ulang.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol artifacts/evaluation/protocol.json
$gambarUji = 'dataset/raw/VisDrone2019-DET-val/VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg'
.\.venv\Scripts\python.exe run.py predict --protocol artifacts/evaluation/protocol.json --input $gambarUji --output artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol artifacts/evaluation/protocol.json
```

Perintah `evaluate --phase validation` menjalankan pembandingan di validation dan menghasilkan artefak pemilihan. Periksa hasilnya dan bekukan `protocol.json` sebelum menjalankan tahap holdout. Perintah holdout menggunakan checkpoint dan konfigurasi evaluasi dari protokol tersebut. Simpan perintah yang benar-benar dijalankan, termasuk versi interpreter dan perubahan perangkat atau parameter dari contoh di atas.

### Artefak per tahap

| Tahap | Artefak minimum dan isi |
| --- | --- |
| Persiapan | `run.py`, `configs/project.yaml`, dan `requirements.txt`. Konfigurasi mencakup path relatif, seed, split, preprocessing, eksperimen, evaluator, dan kriteria pemilihan. |
| Audit | `artifacts/data/audit.json` berisi jumlah sumber dan hasil validasi. `artifacts/data/issues.csv` memuat ID sampel, sumber, jenis masalah, keputusan, dan alasan. Simpan juga kasus yang diperbaiki dan kandidat duplikat yang ditinjau. |
| Persiapan data | `artifacts/data/splits.csv` berisi ID unik, path gambar dan anotasi, split, ID kelompok, metadata proyek yang tersedia, dan jumlah unit label valid. Simpan indeks atau anotasi hasil konversi di `artifacts/data/prepared/`. |
| Pelatihan | Dalam `artifacts/runs/<run_id>/`, simpan konfigurasi efektif, log, tabel metrik per epoch, checkpoint terbaik, dan checkpoint terakhir yang dapat dipakai untuk melanjutkan training. Simpan bukti smoke test pada run tersendiri. |
| Evaluasi | Simpan `artifacts/evaluation/protocol.json` dan keluaran di `artifacts/evaluation/<phase>/<split>/<experiment>/`. Setiap hasil mencantumkan ID run, identitas checkpoint, metrik ringkas pada `metrics.json`, tabel metrik per kelas atau irisan, dan prediksi yang bisa dirujuk melalui ID gambar. |
| Inferensi dan visualisasi | Simpan keluaran inferensi dan catatan pengujiannya di `artifacts/predictions/`. Simpan semua PNG yang disebut di bagian 8 di `visualizations/`. |
| Penyerahan | Simpan laporan hasil aktual di `final_report.md`. Sertakan kode sumber aplikasi Streamlit di `app/` dan satu PNG full-page untuk setiap halaman di `screenshots/`. |

## 2. Sumber data dan audit anotasi

- Gunakan tiga paket `dataset/raw/VisDrone2019-DET-{train,val,test-dev}/`. Dalam setiap paket, subfolder bernama sama berisi `images/` dan `annotations/`. Inventaris awal mencatat 6.471 gambar train, 548 validation, dan 1.610 test-dev. Ketiga split memiliki anotasi.
- Parse delapan kolom `left, top, width, height, score, category, truncation, occlusion`, termasuk baris yang mempunyai koma penutup bila ada. Periksa pasangan stem, dimensi gambar, luas box positif, kelas, dan rentang atribut. Simpan koordinat asli beserta metadata, lalu bangun indeks model terpisah.
- Gunakan kelas `1` sampai `10` berturut-turut untuk `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, dan `motor`. Pertahankan informasi `score=0`, kategori `0` (ignored region), kategori `11` (others), occlusion, dan truncation agar aturan evaluasi dapat diterapkan. Catat pemetaan kelas internal dan cara region ignore diperlakukan saat training. [Toolkit VisDrone2019-DET](https://github.com/VisDrone/VisDrone2018-DET-toolkit)
- Hitung kepadatan box, distribusi kelas, area box pada piksel gambar asli, dan occlusion per split. Periksa overlay pada area ignore, adegan padat, pejalan kaki kecil, dan kendaraan di tepi gambar.

## 3. Pembagian data

1. Pertahankan split bawaan. Gunakan train untuk pelatihan, val untuk memilih checkpoint dan parameter, dan test-dev untuk evaluasi akhir. Audit kemiripan frame antar-split dan simpan ID kelompok yang dapat diidentifikasi.
2. Tetapkan definisi objek kecil sebelum eksperimen, misalnya luas box pada gambar asli di bawah `32 × 32` piksel persegi. Catat kelompok occlusion dan dukungan kelas agar irisan dapat dihitung ulang.
3. Simpan konfigurasi evaluator dan uji konversi anotasi pada val sebelum membuka hasil test-dev. Pertahankan citra dan ground truth evaluasi pada koordinat aslinya.

## 4. Pemeriksaan pipeline sebelum pelatihan

1. Gunakan aturan validasi yang sama untuk audit dan konversi. Pertahankan ID gambar yang stabil dan tautkan setiap koreksi atau eksklusi ke sumbernya. Periksa hash file lintas split dan nilai kemiripan kandidat dari metadata, urutan pengambilan, atau gambar. Masukkan gambar berkaitan ke kelompok yang sama saat membuat split internal. Jika kelompok menyentuh holdout yang keanggotaannya dikunci, pertahankan keanggotaan holdout dan keluarkan anggota terkait dari train dan validation.
2. Terapkan augmentasi hanya pada train. Gunakan transformasi deterministik pada validation dan holdout. Gunakan kembali preprocessing model pada CLI inferensi dan dokumentasikan resize, padding, normalisasi, dan pemetaan balik ke dimensi asli.

### Syarat sebelum pelatihan utama

1. Cocokkan ID pada indeks, label hasil konversi, dan `splits.csv`. Setiap gambar valid yang digunakan mempunyai satu ID dan satu split. Hitung ulang jumlah gambar, anotasi valid, negatif valid, dan sampel yang dikeluarkan. Jelaskan selisih terhadap inventaris awal dari daftar masalah.
2. Simpan kriteria pengelompokan, seed, dan hasil pemeriksaan duplikat lintas split. Ulangi `prepare` dengan konfigurasi yang sama dan periksa bahwa keanggotaan serta ID kelompok identik. Simpan SHA-256 `splits.csv` bersama konfigurasi run.
3. Jalankan smoke test pada sampel dari train dan validation. Lakukan minimal satu update optimizer, satu forward validation, pemuatan checkpoint dari proses baru, serta pembuatan satu keluaran inferensi. Periksa nilai loss, ID label, bentuk tensor, dan overlay pada ukuran asli. Lanjutkan pelatihan utama setelah pengecekan lulus.

### Uji khusus proyek

- Lakukan uji konversi dengan gambar validation yang berisi target valid, area ignore, dan objek di tepi. Periksa konsistensi kategori resmi, koordinat, dan atribut setelah konversi. Uji dengan contoh evaluator yang mencakup target valid, prediksi di area ignore, dan prediksi ganda. Bandingkan perlakuannya dengan konfigurasi evaluator yang dipilih.

## 5. Training dan perbandingan model

1. Fine-tune detektor ringan **Ultralytics YOLO** (misalnya varian `n`/`s` dari bobot pretrained resmi Ultralytics) dengan transformasi gambar utuh sebagai baseline. Pilih checkpoint berdasarkan AP validation. Gunakan checkpoint yang sama untuk kedua mode inferensi agar efek tiling dapat dibandingkan.
2. Uji tile yang menjaga lebih banyak detail asli, mulai dari overlap sekitar 20%. Pastikan seluruh gambar tercakup, lacak offset dan padding, petakan box ke gambar asli, lalu gabungkan deteksi tumpang tindih secara global. Uji objek di tepi dan perbatasan tile. Catat ukuran tile, overlap, confidence, NMS, dan cap deteksi.
3. Pilih konfigurasi tile pada validation dengan mempertimbangkan recall objek kecil, AP, dan latensi. Simpan mode yang direkomendasikan beserta alasan dan pertahankan mode gambar utuh sebagai pembanding.

### Pelaksanaan dan pencatatan

- Rekam arsitektur, bobot awal, ukuran input, optimizer, learning rate, batch size, jumlah epoch atau update, aturan penghentian, augmentasi, seed, dan cara pemilihan checkpoint. Simpan checkpoint terbaik berdasarkan validation dan checkpoint terakhir yang dapat dilanjutkan, beserta log train dan validation per epoch.
- Jika perangkat kehabisan memori atau training terputus, lanjutkan dari checkpoint yang cocok atau sesuaikan batch size dan kapasitas model. Bila subset train diperlukan, pilih subset ber-seed yang mewakili irisan utama, rekam cakupannya, lalu jalankan ulang pembanding pada subset yang sama. Catat batasan perangkat dan eksperimen yang benar-benar selesai.

### Penguncian konfigurasi evaluasi

- Simpan anggaran eksperimen dan aturan pemilihan di konfigurasi sebelum pelatihan. Bandingkan eksperimen dengan split, evaluator, dan dukungan kelas yang sama. Untuk varian yang hanya mengubah inferensi, gunakan checkpoint yang sama dengan baseline.
- Gunakan validation untuk menyimpan tabel kandidat model atau pascaproses, metrik pemilihan, aturan jika skor seri, serta konfigurasi terpilih. Isi `artifacts/evaluation/protocol.json` dengan hash split, ID run, jalur dan SHA-256 checkpoint, split evaluasi, versi atau konfigurasi evaluator, parameter preprocessing dan pascaproses, serta konfigurasi untuk setiap pembanding akhir.
- Simpan satu hasil evaluasi per kombinasi fase, split, dan eksperimen. Jalankan ulang dengan protokol yang sama untuk memverifikasi hasil jika diperlukan. Catat kegagalan dan pemulihan pada log. Saat melanjutkan training, gunakan checkpoint terakhir yang cocok dengan konfigurasi dan split. Beri ID baru pada run dengan konfigurasi berbeda dan catat hubungan antar-run.

### Pemilihan model dan pascaproses

- Bandingkan gambar utuh dan tiling dengan satu checkpoint. Uji ukuran tile, overlap, dan parameter penggabungan pada validation. Tetapkan operating point dari validation. Pilih konfigurasi menurut recall objek kecil pada operating point. Jika seri, utamakan AP dan kemudian latensi yang lebih rendah. Catat kandidat dan simpan konfigurasi masing-masing mode sebelum test-dev.

## 6. Evaluasi test-dev dan analisis kesalahan

1. Gunakan evaluator VisDrone yang sesuai dengan toolkit untuk AP IoU 0,50–0,95, AP50, dan AP per kelas. Jika memakai pengganti, verifikasi hasil pada contoh dengan ignored region dan jelaskan perbedaan aturan evaluasi yang tersisa. Gunakan aturan yang sama untuk seluruh perbandingan dan catat batas jumlah deteksi.
2. Hitung recall untuk subset objek kecil serta tiap kelompok oklusi. Pada threshold confidence dan IoU yang terkunci, cocokkan prediksi secara satu-ke-satu, lalu rangkum proporsi ground truth valid yang ditemukan dalam tiap subset. Tampilkan jumlah ground truth per irisan.
3. Ukur latensi median dan sebarannya setelah warm-up pada perangkat, kumpulan gambar, serta presisi komputasi yang sama. Dokumentasikan waktu yang termasuk, terutama tiling dan penggabungan box.
4. Tinjau false negative objek kecil, deteksi ganda di batas tile, kendaraan yang terhalang, dan kelas yang tertukar. Simpan prediksi kedua mode dan beberapa crop pembanding di `artifacts/evaluation/`.

### Rincian metrik dan pemeriksaan

- Simpan keluaran evaluator untuk kedua mode pada test-dev. Untuk metrik recall pada operating point, gunakan IoU 0,50 sebagai nilai awal yang dikunci di protokol. Cocokkan prediksi dengan ground truth valid per kelas terlebih dahulu, lalu rekap pasangan ke irisan objek kecil dan tingkat oklusi. Sertakan dukungan ground truth serta jumlah yang cocok pada tiap irisan. Untuk latensi, jalankan warm-up lalu gunakan urutan gambar dan batas waktu ukur yang sama untuk kedua mode.

## 7. Inferensi dan verifikasi keluaran

Jalankan CLI dari proses baru dengan protokol yang memuat checkpoint dan konfigurasi terpilih. Uji satu gambar valid, satu folder, path yang tidak ditemukan, dan file rusak atau format yang tidak didukung. Pada folder dengan campuran input valid dan rusak, simpan hasil input valid serta status per file. Jaga file sumber dan beri nama keluaran yang unik untuk input yang berpotensi memiliki nama sama.

Catat tiap pengujian di `artifacts/predictions/verification.csv` dengan perintah, status, pesan kesalahan bila ada, dan jalur keluaran. Uji prediksi kosong dengan input yang sesuai atau threshold dari salinan protokol khusus pengujian. Gunakan protokol terpilih untuk menghasilkan contoh final. Hasil yang diharapkan untuk prediksi tanpa deteksi adalah daftar box kosong dan hitungan nol bila proyek menghasilkan hitungan.

Ekspor box dengan kelas resmi dan confidence pada koordinat gambar asli, termasuk mode inferensi yang digunakan. Buat overlay serta keluaran dengan kolom deteksi yang dapat diterima evaluator. Verifikasi bahwa hasil JSON, overlay, dan berkas evaluator cocok pada box yang sama.

## 8. Visualisasi PNG wajib

Simpan semua file berikut di `visualizations/`.

| File PNG | Isi |
| --- | --- |
| `01_class_distribution.png` | Jumlah instance per kelas dan split. |
| `02_area_and_occlusion.png` | Distribusi area box pada gambar asli dan frekuensi tingkat oklusi. |
| `03_training_curves.png` | Loss dan AP validation selama training. |
| `04_full_image_vs_tiling.png` | AP per kelas serta recall objek kecil untuk mode gambar utuh dan tile. |
| `05_latency_comparison.png` | Latensi kedua mode pada perangkat dan kumpulan gambar yang sama. |
| `06_aerial_examples.png` | Ground truth dan prediksi kedua mode dengan perbesaran objek kecil atau tepi tile. |

Buat ulang visualisasi lewat CLI dari metrik dan prediksi yang tersimpan. Ekspor PNG dengan judul, label sumbu, satuan, legenda, dan nama split yang jelas. Gunakan warna dan skala yang konsisten. Sertakan contoh berhasil dan gagal beserta ID gambar dan alasan pemilihannya. Buka semua PNG setelah ekspor dan cocokkan angka, dukungan sampel, dan judul panel dengan data pendukung. Catat temuan tiap PNG di `final_report.md`.

## 9. Aplikasi Streamlit wajib

Buat aplikasi Streamlit agar peninjau dapat memperbesar adegan padat dan membandingkan dua mode inferensi secara interaktif. Tampilkan mode gambar utuh dan tile, box, serta kontrol untuk memeriksa objek kecil pada gambar yang sama. Ikuti langkah berikut.

1. Simpan sumber aplikasi di `app/`, atur dark mode pada semua halaman, dan gunakan checkpoint serta preprocessing CLI yang sudah lolos verifikasi.
2. Uji navigasi dan fitur utama dengan input valid, input tidak valid, hasil kosong, serta perubahan kontrol yang tersedia. Pastikan model dan hasil contoh dapat dimuat saat aplikasi dijalankan dari petunjuk dalam laporan.
3. Buat inventaris halaman. Buka setiap halaman secara bergantian, tampilkan data atau hasil yang representatif, lalu tunggu font, gambar, grafik, dan prediksi selesai dimuat. Ambil satu **screenshot PNG full-page untuk setiap halaman**, dari bagian paling atas sampai bagian paling bawah. Jika ada panel dengan scroll internal, perluas tampilan yang relevan supaya kontennya ikut tertangkap. Simpan dengan nama halaman yang jelas di `screenshots/`.
4. Buka setiap PNG dan cocokkan dengan inventaris halaman. Pastikan dark mode terlihat, seluruh bagian tercakup, serta teks, gambar, dan grafik utuh dan rapi. Ulangi tangkapan yang terpotong, menampilkan area kosong saat loading, atau berisi elemen tumpang tindih. Tautkan seluruh screenshot dan perintah untuk menjalankan aplikasi di laporan.

## 10. Laporan akhir dan verifikasi

Tulis `final_report.md` di folder ini dalam Bahasa Indonesia dengan H1 yang sama dengan judul proyek di atas. Susun isinya dalam urutan berikut.

1. **Ringkasan hasil.** Nyatakan tujuan, model terpilih, hasil utama pada split akhir, dan keterbatasan yang memengaruhi interpretasi.
2. **Data dan kualitas.** Jelaskan format, sumber, aturan label, unit prediksi, jumlah gambar dan anotasi per split, kebijakan eksklusi atau perbaikan, serta hasil pemeriksaan kebocoran.
3. **Metode dan eksperimen.** Jelaskan baseline, perubahan yang diuji, konfigurasi penting, kriteria pemilihan pada validation, perangkat, dan bukti eksekusi.
4. **Hasil dan analisis kesalahan.** Sajikan tabel validation dan test yang berlabel jelas, metrik per kelas atau irisan yang relevan beserta dukungannya, contoh kegagalan, dan batas generalisasi. Tandai metrik tak terdefinisi sebagai `N/A` dengan alasan.
5. **Reproduksi dan artefak.** Sertakan perintah aktual untuk instalasi, audit, persiapan data, train, evaluasi, inferensi, dan ekspor grafik. Tautkan file konfigurasi, manifest split, checkpoint, metrik, prediksi, dan PNG menggunakan jalur relatif. Sertakan petunjuk menjalankan aplikasi Streamlit dan tautan ke screenshot setiap halaman.

Sebelum menyatakan pekerjaan selesai, periksa setiap butir berikut menggunakan artefak yang disebutkan.

- [ ] Dependensi tercatat, konfigurasi dapat dibaca, dan perintah dari root proyek telah dijalankan dengan input yang didokumentasikan.
- [ ] Audit merekonsiliasi jumlah gambar dan anotasi. Manifest split dapat dibuat ulang, pemeriksaan kebocoran tercatat, dan hash split sama dengan yang dipakai run serta evaluator.
- [ ] Smoke test lulus. Baseline dan pembanding sesuai rancangan proyek telah dijalankan. Log, metrik per epoch, checkpoint terbaik, serta checkpoint terakhir tersedia untuk setiap model yang dilatih.
- [ ] Protokol berdasarkan validation tersedia. Checkpoint dan pengaturan yang tercatat dapat dimuat ulang. Semua holdout dan irisan wajib memiliki metrik, jumlah sampel, serta prediksi pada ruang koordinat asli.
- [ ] Uji CLI mencakup input tunggal, folder, kesalahan input, dan keluaran kosong yang dapat diuji. Hasil tertulis cocok dengan overlay atau mask.
- [ ] Semua PNG wajib dibuat ulang dari artefak tersimpan, telah dibuka, dan cocok dengan tabel, split, serta contoh yang dirujuk.
- [ ] Aplikasi Streamlit dapat dijalankan, dark mode berfungsi, dan setiap halaman memiliki PNG full-page yang sudah diperiksa.
- [ ] `final_report.md` melaporkan hasil aktual, batasan, log kegagalan yang berpengaruh, perintah reproduksi, dan tautan relatif yang telah diuji.

Jika suatu tahap gagal, simpan log, perbaiki penyebabnya, dan lanjutkan dari artefak terakhir yang valid. Untuk kendala yang masih menghalangi hasil wajib, tulis tahap, penyebab, upaya pemulihan, dan bukti yang sudah tersedia. Tandai butir yang terdampak sebagai belum selesai.
