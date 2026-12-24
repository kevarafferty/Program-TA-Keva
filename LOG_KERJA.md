# Log kerja TA

Satu entri per sesi kerja. Tulis apa yang dikerjakan, keputusan yang diambil, dan asumsi yang dipakai,
supaya siapa pun (termasuk kamu enam bulan lagi) bisa melacak asal setiap angka.

---

## 2026-11-07 (Sabtu) — dikerjakan Claude atas permintaan Keva

**Permintaan:** kerjakan semua tugas di checklist yang bisa diselesaikan tanpa CARLA, dan catat semuanya.

**Lingkungan kerja:** salinan berkas dari `D:\ITB\Teknik Fisika\Tugas Akhir 102284tf` dijalankan di workspace cloud
Claude (Linux, Python 3.13, CPU). Tidak ada berkas asli Dika/Retta yang diubah. Semua hasil ditulis ke folder baru
`Keva_TA_Kerja\`. Versi paket: lihat `requirements.txt`.

### Yang dikerjakan

| No | Pekerjaan | Hasil | Folder |
|---|---|---|---|
| 1 | Inventaris aset + hash SHA-256 | 13 aset tercatat, 5 penghalang | `01_inventaris` |
| 2 | Pelabel kontak roda–lubang + uji unit + perbandingan dengan logika Dika | 14/14 uji lulus, 2 grafik | `02_pelabel_roda` |
| 3 | Uji muat `model_best.h5` + sapuan jarak | Termuat di TF 2.21; NumPy = Keras | `03_cek_dqn` |
| 4 | Hook logit YOLO per deteksi | Identik dengan `predict()` pada 689 inferensi | `04_monitor_persepsi` |
| 5 | Prototipe monitor persepsi offline (53 citra × 13 kondisi) | Tabel AUROC + CI bootstrap | `04_monitor_persepsi` |
| 6 | Fungsi proyeksi kamera 3D → 2D | 8/8 uji lulus | `05_proyeksi_kamera` |
| 7 | Alat ukur geometri untuk dijalankan di CARLA | Ditulis, **belum diuji** (butuh simulator) | `alat_carla` |
| 8 | Draf pesan ke Dika dan Retta | Siap kirim | `06_pesan` |
| 9 | Ringkasan temuan | 15 temuan | `TEMUAN.md` |

### Keputusan dan asumsi (perlu kamu setujui atau ubah)

1. **Geometri Microlino** di pelabel roda memakai estimasi (lebar jejak 1,20 m, setengah lebar ban 0,075 m,
   poros ±0,75 m). Alasan: belum bisa diukur tanpa CARLA. Semua angka rentang offset di `TEMUAN.md` akan bergeser.
2. **Label kegagalan persepsi offline** = kotak conf tertinggi tidak mengenai lubang (IoU < 0,3) atau tidak ada
   deteksi. Alasan: agen DQN hanya melihat kotak teratas. IoU 0,3 (bukan 0,5) karena lubang kecil dan jauh.
3. **Label severity tidak dipakai** sebagai kegagalan, karena `best.pt` hampir tidak pernah memprediksi High
   pada citra CARLA (T4). Ini menyimpang dari definisi di Subbab 2.1.3 proposal dan perlu didiskusikan.
4. **Pembagian data** 26 citra (fit) / 27 citra (uji) dengan seed 13; bootstrap per citra asal.
5. **Git belum dibuat.** Folder di laptopmu tidak mengizinkan Claude menghapus berkas, sedangkan git butuh itu
   untuk berkas kunci. Buat sendiri: `git init` di folder `Keva_TA_Kerja` lalu commit pertama.
6. Hasil "gelap" offline **tidak** dianggap bukti untuk kondisi malam (T11).

### Yang tidak bisa dikerjakan Claude dan tetap menunggu kamu

- Memasang CARLA 0.9.15 dan memastikan berjalan di RTX 4060
- Menjalankan `alat_carla/ukur_geometri.py`
- Menjalankan stack Retta, uji pemunculan lubang dari `lurus.xodr`
- Mengirim pesan ke Dika dan Retta, menemui dosbing
- Reproduksi baseline dan evaluasi 30 episode

### Cara mengulang semua hasil

```
pip install -r requirements.txt
cd 02_pelabel_roda && python -m pytest -q test_kontak_roda.py && python bandingkan_dengan_dika.py --gt "<...>\pothole_gt.json" --out hasil
cd ..\03_cek_dqn && python cek_model_dqn.py --h5 "<...>\model_best.h5" && python sapuan_jarak_dqn.py --h5 "<...>\model_best.h5"
cd ..\04_monitor_persepsi && python verifikasi_hook.py --bobot "<...>\best.pt" --citra "<...>\VS_Code\YOLO\CARLA"
python prototipe_monitor_persepsi.py --bobot "<...>\best.pt" --citra "<...>\VS_Code\YOLO\CARLA" --out hasil
cd ..\05_proyeksi_kamera && python -m pytest -q test_proyeksi_kamera.py
```
Prototipe monitor persepsi butuh ±2 menit di CPU.

---

## 2026-11-07 (Sabtu siang) — dikerjakan Claude setelah Keva mengunduh folder lengkap Dika & Retta

**Permintaan:** cek folder baru, kerjakan yang bisa dikerjakan, dan catat semuanya.

### Yang dikerjakan

| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 1 | Memetakan folder baru `TA_Dika` (Dika) dan `Retta` (Retta) | Inventaris diperbarui: 13 aset baru, 4 penghalang tersisa | `01_inventaris/inventaris_aset.md` |
| 2 | Membandingkan hash `best_pure.pt` dengan `best.pt` | Identik; penghalang pertama selesai | T16 |
| 3 | Memeriksa cara lubang dibuat di peta Dika (Bab III + aset) | Gambar PNG di plane datar, bukan cekungan | T17 |
| 4 | Memeriksa cara peta Retta dijalankan | Source build Unreal; kedua peta butuh source build | T18 |
| 5 | Mencocokkan video uji dengan CSV | Cerah: run berbeda. Hujan, malam: cocok 100% | T19 |
| 6 | Mengekstrak 8.505 frame rekaman uji + membaca status deteksi agen dari overlay | Status deteksi sama 100% dengan CSV | `07_rekaman_dika` |
| 7 | Evaluasi monitor persepsi pada frame CARLA asli | Lihat T20, T21, T23 | `07_rekaman_dika/HASIL.md` |
| 8 | Uji jarak frame CARLA ke foto jalan nyata | Alarm 100% bahkan di cerah | T22 |
| 9 | Panduan environment dari catatan Retta | Jebakan Python 3.7 vs 3.8+ dicatat | `alat_carla/SETUP_ENV.md` |
| 10 | Merevisi pesan ke Dika (9 → 5 butir) dan Retta (3 → 2 butir) | Siap kirim | `06_pesan/` |

### Keputusan dan asumsi (perlu kamu setujui atau ubah)

1. **Kesalahan yang sudah diperbaiki di tengah jalan:** pembacaan penghitung Hits/Avoids pertama memakai kecerahan dan
   menghasilkan ratusan kejadian palsu. Diganti dengan pembacaan warna teks + jangkar dari CSV. Integrasi kecepatan juga
   dicoba dan ditolak, karena melenceng 2–13 m akibat gerak zig-zag.
2. **Ambang alarm pertama dikalibrasi pada data fit itu sendiri**, sehingga alarm palsu di cerah 92%. Diganti dengan
   pembagian tiga arah (fit / kalibrasi / uji) dan PCA. Alarm palsu cerah turun menjadi 6%.
3. **Skor per deteksi dari video tidak dilaporkan**, karena YOLO yang dijalankan ulang hanya sepakat 41–46% dengan deteksi
   agen akibat kompresi video.
4. **Label "dalam jangkauan" = pusat lubang 3–15 m di depan**, lajur mana pun, karena posisi lateral tidak tercatat.
5. Sampel foto jalan nyata untuk T22 = 91 citra validasi dataset Retta, bukan data latih `best.pt` yang sebenarnya.
6. File `.npz` (±28 MB) ikut disalin supaya analisis bisa diulang tanpa menjalankan YOLO lagi.

### Yang tidak bisa dikerjakan Claude dan tetap menunggu kamu

- Semua yang butuh CARLA berjalan (tidak berubah dari pagi)
- Menghubungi Dika/Retta soal source build dan env conda
- Memutuskan bersama dosbing: label kegagalan per lintasan lubang (T21), definisi densitas fitur (T22), Opsi B (T17)

### Cara mengulang analisis rekaman

```
cd 07_rekaman_dika
python ekstrak_rekaman.py --video "<...>\recordings\malam.mp4" --kondisi malam --bobot "<...>\Yolo\best_pure.pt" --out data
python baca_penghitung.py --video "<...>\recordings\malam.mp4" --kondisi malam --out data
(ulangi untuk cerah dan hujan)
python analisis_rekaman.py --data data --gt "<...>\pothole_gt.json" --csv_dir "<...>\sensor_data" --out hasil --split selang
python analisis_rekaman.py --data data --gt "<...>\pothole_gt.json" --csv_dir "<...>\sensor_data" --out hasil_paruh --split paruh
python cek_domain_gap.py --bobot "<...>\best_pure.pt" --nyata "<...>\datasets_yolo_9k\images\val" --data data --out hasil
```
Ekstraksi butuh ±10 menit per video di CPU 2 core. Analisis kurang dari 1 menit.

---

## 2026-11-08 (Minggu) — dikerjakan Claude atas permintaan Keva

**Permintaan:** bandingkan PDF proposal (versi Oktober) dengan semua temuan, sajikan dalam tabel.

### Yang dikerjakan

| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 1 | Membaca PDF proposal 37 halaman dan mencocokkannya dengan T1–T24 | 19 perbedaan dalam 4 kelompok (5 butuh dosbing) | `PERBEDAAN_PROPOSAL.md` |
| 2 | Mengecek panjang lintasan di `pothole_gt.json` | Lubang tersebar ±250 m, bukan 27 m seperti di §2.1.2 | butir 16 |

### Catatan

- Nomor subbab di `TEMUAN.md` merujuk versi proposal lama. Pakai nomor di `PERBEDAAN_PROPOSAL.md` untuk revisi.
- Belum ada perubahan pada proposal itu sendiri; semua usulan menunggu keputusan Keva dan dosbing.

### Sore: persiapan kunjungan lab (Senin 9 Nov)

| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 3 | Script pengumpul info PC lab (hanya membaca): disk, GPU, versi CARLA, lokasi `train_fix.umap`, hash berkas Dika, ekspor semua env conda | Ditulis, **belum diuji** (butuh Windows + PC lab) | `08_kunjungan_lab/kumpulkan_info_lab.bat` |
| 4 | Ceklis lab berurutan + hash pembanding 5 berkas Dika | Siap dipakai | `08_kunjungan_lab/CEKLIS_LAB.md` |

**Asumsi yang belum pasti:** `make package` pada source build Dika akan ikut memasak peta `train_fix`. Belum pernah dicoba;
ceklis memuat uji `get_available_maps()` untuk memastikannya. Lama package (2–4 jam) adalah perkiraan.

---

## 2026-11-10 (Selasa): penggabungan folder kerja

- Isi `Keva_TA_Kerja/` dipindahkan ke `Program TA Keva/`: `08_kunjungan_lab/`, `PERBEDAAN_PROPOSAL.md`, serta versi 8 Nov dari `LOG_KERJA.md` dan `README.md`. Versi baru ini mencakup seluruh isi versi 7 Nov, jadi tidak ada yang hilang. Versi lamanya tetap ada di commit `3f4aaed`.
- **Belum dikerjakan:** commit perubahan ini; folder kosong `Keva_TA_Kerja/` masih ada, hapus secara manual.

---

## 2026-11-10 (Selasa) sore: kunjungan lab dan analisis hasilnya (Claude)

### Yang dikerjakan Keva di lab

| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 1 | `kumpulkan_info_lab.bat` | Berhasil. CARLA **0.9.15** source build di `D:\carla`, UE4 fork commit `e22f1e2` | `08_kunjungan_lab/hasil_lab/` |
| 2 | `make launch` + Play `train_fix` | Berhasil (harus dari x64 Native Tools Command Prompt) | — |
| 3 | `ukur_geometri.py` | Berhasil, 18 objek lubang | `alat_carla/geometri_terukur.json` |
| 4 | `cleanTest.py` dari folder **Agen DRL** | Jalan, tetapi itu versi lain (lihat temuan 3) | hasil belum dibawa |
| 5 | `make package` | **Gagal**: D: tinggal 3,8 GB, C: 4,2 GB | — |
| 6 | Migrate `train_fix` | Sebagian: peta + aset Static, **tanpa** `Maps/Aset_Lubang` | `train_fix_migrate/` |
| 7 | `git status/diff/log` CARLA + UE4 | Berhasil | `08_kunjungan_lab/*.txt` |

### Temuan analisis Claude

1. **Geometri Microlino terukur berbeda dengan estimasi.** Jejak roda depan 1,19 m, belakang 0,72 m (estimasi lama 1,20 m untuk keduanya). Sumbu depan +0,684 m, belakang -0,841 m, jari-jari ban 0,25 m. Pelabel roda harus memakai jejak depan dan belakang terpisah, bukan rata-rata 0,957 m.
2. **Lubang di peta: 18 objek, semuanya bernama `hole_low*`**, sedangkan `pothole_gt.json` berisi 19. Lubang ke-19 (kemungkinan `highh`) tidak tertangkap kata kunci.
3. **Folder `Agen DRL` ≠ `DQN_Akselerasi vertikal`.** Agen DRL memakai `model_episode_800.h5`, YOLO hash `3bb64f…`, cuaca `SoftRainNoon`, 3 episode, tanpa CSV. Folder yang cocok dengan video hasil TA Dika (cerah/hujan/malam) dan dengan salinan laptop adalah **DQN_Akselerasi vertikal**. Gate 1 harus memakai folder itu.
4. **"dirty" di build lab hanya perbaikan URL unduhan** (Update.bat, boost, zlib) + plugin di `.uproject`. Tidak ada perubahan kode simulasi C++, jadi CARLA 0.9.15 bersih + 4 perbaikan URL itu setara.
5. **Peta mereferensikan `/Game/Carla/Maps/Aset_Lubang/Low` dan `/highh`**, tetapi keduanya tidak ikut Migrate dan tidak ada di laptop. Tanpa itu lubang tampil tanpa material, dan YOLO tidak akan melihatnya.
6. Peta tidak memakai plugin Houdini (tidak ada referensi `/Script/Houdini*`).

### Keputusan

- Jalur B dipilih Keva: CARLA 0.9.15 **source build** di laptop.

### Belum dikerjakan

- [ ] Ambil dari PC lab: folder `Content\Carla\Maps\Aset_Lubang\`, berkas `Content\Carla\Maps\OpenDrive\train_fix.xodr`, dan semua `Content\Carla\Maps\train_fix*`
- [ ] Hasil Hits/Avoids run Agen DRL hari ini (foto baris 📊) — opsional, bukan run Gate 1
- [ ] Source build CARLA 0.9.15 + UE4 `e22f1e2` di laptop; terapkan 4 perbaikan URL dari `carla_diff.txt`
- [ ] Perbarui `GeometriKendaraan` di `02_pelabel_roda/kontak_roda.py` dengan nilai terukur, lalu jalankan ulang uji
- [ ] Run `cleanTest.py` dari **DQN_Akselerasi vertikal** (malam, cerah, hujan) setelah build jadi

### Tambahan 17:23: run malam `DQN_Akselerasi vertikal` di PC lab (dijalankan Keva)

- Berkas: `cleanTest.py` hash `5a198eaa…` (sama dengan salinan laptop), `model_best.h5` `4a5055b6…`, cuaca `ClearNight`, env `carla_env`, 1 episode.
- **Hasil: Avoids 7, Hits 12 (7/19 = 37%)**, 2769 langkah, reward −405,78. Dika melaporkan 9/19 (47%).
- Lubang yang dihindari: ph_0000, 0001, 0003, 0012, 0014, 0017, 0018. Semua lubang di GT ber-severity 0,9.
- Perbandingan: mobil lurus tanpa menghindar menghasilkan 9/19 (temuan sebelumnya). Run ini **lebih buruk daripada tidak menghindar sama sekali**.
- Model dan kode sama, hasil beda 2 lubang dari angka Dika. Satu episode tidak cukup untuk Gate 1; perlu banyak episode.
- Error `resolve: The requested name is valid, but no data...` di `carla.Client('localhost')` sempat muncul lalu hilang. Dugaan: Cloudflare WARP. Perbaikan: pakai `127.0.0.1`.
- Catatan: run dijalankan di folder asli, jadi `recordings\test_run_ep1.mp4` dan `sensor_data\sensor_log_all_episodes.csv` milik Dika di PC lab tertimpa. Versi lama masih ada di salinan laptop (`TA_Dika Unlocked/Repository/VS_Code/DQN_Akselerasi vertikal/`).

- [ ] Salin video + CSV run ini ke laptop (`08_kunjungan_lab/run_malam_lab/`)
- 17:26: CSV run malam utuh (dicek Keva). Video **tidak terbentuk** karena D: penuh; tidak dibutuhkan, angka sudah tercatat di atas.
- Aset tambahan sudah disalin Keva ke SSD (`asset_lab`): `Aset_Lubang` (10 .uasset termasuk `Low`, `highh`, tekstur `Wall_Crack_PNG…`), `train_fix*`, `OpenDrive\`.
- [ ] Pindahkan `asset_lab` dan `run_malam_lab` dari SSD ke `Program TA Keva/08_kunjungan_lab/`
- [ ] Kabari Dika: `recordings\test_run_ep1.mp4` di PC lab tertimpa/rusak

---

## 2026-11-10 (Selasa) malam: pemeriksaan hasil lab terhadap proposal (Claude)

### Yang dikerjakan

| No | Pekerjaan | Hasil |
|---|---|---|
| 1 | Mencocokkan 18 objek di `geometri_terukur.json` dengan 19 entri `pothole_gt.json` | Hanya 11 cocok (jarak 0 m). 8 entri GT `med_samping detect*` tidak terukur; 7 objek peta di luar GT |
| 2 | Memperbarui `PERBEDAAN_PROPOSAL.md` | Bagian E: 6 butir baru, 7 butir lama berubah status. Total 25 butir |

### Koreksi atas catatan sore

- Temuan 2 sore ("lubang ke-19 kemungkinan `highh`") **keliru**. Yang tidak tertangkap ada 8 lubang bernama `med_samping detect*`, karena kata kunci pengukuran tidak memuat `med`/`samping`/`detect`.

### Belum dikerjakan

- [ ] Ukur ulang lubang dengan kata kunci tambahan (perlu CARLA berjalan)
- [ ] Cek material tiap objek lubang di editor: `Low` atau `highh` (E6)
- [ ] Perbarui `GeometriKendaraan` dengan jejak depan/belakang terpisah, jalankan ulang T5 dan T6
- [ ] Pindahkan `asset_lab` dan `run_malam_lab` dari SSD ke `08_kunjungan_lab/` (belum ada di folder)
- [ ] Commit: `08_kunjungan_lab/`, `PERBEDAAN_PROPOSAL.md`, `geometri_terukur.json`, `train_fix_migrate/` masih untracked

---

## 2026-11-10 (Selasa) malam: todo list TA lengkap (Claude)

- Dibuat `TODO_TA.csv`: 44 tugas (6 milestone) dari 10 Nov 2026 s.d. 28 Feb 2027, dengan tanggal, durasi, ketergantungan, dan critical path. Sudah memperhitungkan 25 butir di `PERBEDAAN_PROPOSAL.md`.
- Gate 1 dijadwalkan ulang ke 24 Nov (dari 15 Nov); Gate 2 tetap ±6 Des; Gate 3 tetap 24 Jan. **Belum disetujui dosbing.**
- **Belum dikerjakan:** memasukkan tugas ke aplikasi tugas Keva (dikerjakan Keva).
- 18:3x: dibuat `09_carla_laptop/PANDUAN_BUILD.md` (source build CARLA 0.9.15 + UE4 e22f1e2 di laptop). Temuan: env `carla_env` Dika = Python 3.8 + `carla==0.9.15` dari pip, jadi `make PythonAPI` tidak diperlukan. Bagian `.uproject` dari diff lab sengaja tidak diterapkan (plugin Houdini/StreetMap). **Belum:** build dijalankan Keva.

---

## 2026-11-11 (Rabu) malam: TODO #11 env Python laptop (Claude)

- Dibuat `alat_carla/env_laptop/`: `README.md` (langkah), `requirements_carla_env.txt` (pip freeze lab tanpa torch), `cek_env.py` (cek import, versi, GPU, koneksi server).
- Temuan: env lab berisi cuDNN 9.10, padahal TF 2.10 butuh cuDNN 8.1 → TF di PC lab kemungkinan jalan di CPU (**Dugaan**, belum dicek di PC lab). Torch membawa CUDA sendiri, jadi YOLO tetap GPU.
- `SETUP_ENV.md` diberi catatan usang (asumsi Python 3.7/dua env sudah tidak berlaku).
- **Belum:** Keva menjalankan langkah README di laptop dan mencatat hasil `cek_env.py` di sini. Putuskan TF GPU (cuDNN 8.1) atau CPU.

## 11 Nov 2026 malam: env carla_env di laptop (tugas #11)
- Selesai: conda env `carla_env` (Python 3.8) + `carla==0.9.15` (pip, tanpa make PythonAPI) + paket dari `pip_carla_env.txt`. Uji impor: carla OK, TF 2.10.0, ultralytics 8.4.13, torch 2.4.1+cu118.
- Belum: `torch.cuda.is_available()` = False (YOLO jalan di CPU). Cek driver lewat `nvidia-smi`. Uji koneksi server menunggu build CARLA.
- 23.37: **CARLA source build jalan di laptop.** `get_server_version()` dari `carla_env` ke 127.0.0.1:2000 = `0.9.15-dirty` (dirty = 3 perbaikan URL, sama dengan PC lab). Tugas #8–#10 selesai.
- Berikutnya: #12 masukkan `train_fix` + `Aset_Lubang` + OpenDrive lalu Play; #16 cek material lubang (E6) sebelum bimbingan Jumat. CUDA torch masih False.
- 23.45: Koreksi: diff lab berisi 3 perbaikan URL (Update.bat, install_boost.bat, install_zlib.bat) + DefaultEngine.ini (opsional) + .uproject (jangan). Label "4 perbaikan URL" di TODO_TA.csv dan PERBEDAAN_PROPOSAL.md diganti "3". Keva perlu cek `git status` di D:\carla.
- 23.50: CUDA torch sekarang True (CUDA 11.8, 1 GPU) -> YOLO bisa pakai GPU. git status D:\carla = tepat 3 berkas URL (terverifikasi). Arsip 20231108_c5101a5.tar.gz (21 GB) masih di Content\Carla; pindahkan/hapus sebelum make package (#13).
- 23.53: **#12 selesai.** train_fix terbuka di editor laptop dan bisa Play (3.299 actor; lubang tampak sebagai tekstur datar, konsisten T17). Peringatan "Reflection captures need to be rebuilt" tidak berpengaruh. Berikutnya: #16 cek material lubang (E6), lalu #13 make package.
- 23.57: train_fix.xodr disalin ke D:\carla\...\Maps\OpenDrive\ (sebelumnya get_map() gagal "unable to parse the OpenDRIVE XML string"). Sekarang get_map().name = Carla/Maps/train_fix. Peringatan "Version mismatch 0.9.15 vs 0.9.15-dirty" aman diabaikan.
- 00.05 (12 Nov): Cek material (#16, sebagian): 10 hole_low* di GT = High (GT benar, E6 gugur untuk ini); 8 hole_low16-24 di luar GT = Low. GT = 10 hole_low + 9 med_samping. Belum: material med_samping detect*. Ditulis di PERBEDAAN_PROPOSAL.md.

## 2026-11-12 (Kamis) dini hari: persiapan TODO #13 make package (Claude)

- Dibaca dari laptop: `D:\carla\Util\BuildTools\Windows.mk`, `Package.bat`, `BuildPythonAPI.bat`, `Unreal\CarlaUE4\Config\DefaultGame.ini`, `DefaultEngine.ini`.
- Temuan 1: `train_fix` **tidak** ada di `+MapsToCook` DefaultGame.ini. Tanpa ditambah, `make package` tidak memasukkan train_fix (paket hanya berisi Town01–10 dkk.). Lubang (Aset_Lubang) ikut otomatis sebagai dependensi peta.
- Temuan 2: `make package` bergantung pada target `PythonAPI` (`py -3 setup.py bdist_egg bdist_wheel`). Tidak dibutuhkan karena client dari pip. Usulan: jalankan `BuildCarlaUE4.bat --at-least-write-optionalmodules` + `Package.bat --ue-version 4.26 --no-zip` langsung (isi sama dengan langkah kedua `make package`).
- Temuan 3: OpenDRIVE ikut terbawa otomatis (`DirectoriesToAlwaysStageAsUFS=Carla/Maps/OpenDrive`), asal `train_fix.xodr` ada di folder itu (sudah, 11 Nov 23.57).
- Temuan 4: default/transition map = `Town10HD_Opt`, jadi peta itu wajib tetap di-cook kalau daftar dipangkas.
- Dibuat `alat_carla/uji_package_train_fix.py`: cek daftar peta, load_world, OpenDRIVE, posisi 18 lubang vs `geometri_terukur.json`, lalu arahkan kamera ke lubang. Hasil ke `alat_carla/hasil_uji_package.json`. **Belum diuji** (butuh hasil package).
- **Belum (dikerjakan Keva):** pindahkan arsip 21 GB, edit DefaultGame.ini, jalankan package, jalankan uji, cek visual tekstur, catat hasil di sini.
- 00.15: Percobaan package pertama gagal (`DirectoryNotFoundException ... D:\UnrealEngine\Engine\Source\Unreal\CarlaUE4`). Penyebab: **kesalahan instruksi Claude**. `Package.bat`/`BuildCarlaUE4.bat` butuh variabel `ROOT_PATH` dan `INSTALLATION_DIR` yang biasanya di-export oleh `make` (Windows.mk). Dipanggil langsung, variabelnya kosong sehingga path .uproject jadi relatif. Perbaikan: `set ROOT_PATH=D:/carla/` dan `set INSTALLATION_DIR=D:/carla/Build/` sebelum kedua .bat.
- Efek samping run gagal: plugin Houdini di-clone ke `D:\carla\Unreal\CarlaUE4\Plugins\HoudiniEngine` (perilaku standar BuildCarlaUE4.bat, sama dengan `make package`); OptionalModules.ini tidak tertulis ulang (tidak masalah, akan ditulis ulang).
- DefaultGame.ini diperbaiki Claude: tanda `;` untuk 11 baris Town01–05 + Town10HD tertulis di **akhir** baris (tidak berlaku sebagai komentar). Dipindah ke awal baris. Yang di-cook sekarang: Town10HD_Opt, OpenDriveMap, EmptyMap, train_fix.
- 14.28 (12 Nov): CarlaUE4.exe hasil package terbuka dan menampilkan Town10HD_Opt (peta awal bawaan, sesuai GameDefaultMap di DefaultEngine.ini; bukan tanda gagal). Belum: jalankan uji_package_train_fix.py untuk memuat train_fix.
- 14.30: **Uji package LULUS** (`alat_carla/hasil_uji_package.json`): `train_fix` ada di daftar peta, `load_world` berhasil, OpenDRIVE terbaca (12.958 waypoint per 2 m), **18/18 lubang hasil ukur editor ada di posisi yang sama** di build Shipping. Nama objek di package sama dengan editor (mis. `hole_low10_SM_0`).
- Catatan: kata kunci baru (hole, med, samping, detect, ...) menangkap 40 objek. Belum dipilah mana yang lubang (bahan #17). Daftar peta hanya berisi Town10HD_Opt + train_fix; OpenDriveMap/EmptyMap kemungkinan disaring oleh `get_available_maps`, **belum dicek** (baru perlu kalau jalur cadangan lurus.xodr dipakai).
- Belum: cek visual tekstur lubang di jendela CARLA (syarat terakhir #13). Lalu #14 milestone.

## 2026-11-12 (Kamis) sore: TODO #15 pelabel roda dengan geometri terukur (Claude + Keva)

- Kode diubah (Claude): `GeometriKendaraan` kini punya `jejak_depan` 1,192 m dan `jejak_belakang` 0,722 m terpisah; poros depan +0,684 m, belakang -0,841 m; bodi 0,740 / 1,104 m. Default fungsi = `MICROLINO` (terukur). `MICROLINO_ESTIMASI` dipertahankan untuk mengulang hasil lama. `logika_dika()` tidak diubah. Angka 2,175 yang tertulis langsung di `bandingkan_dengan_dika.py` diganti nilai hitungan.
- Uji: 2 uji diperbarui (posisi roda; uji mengangkangi kini lubang 0,4 m), 1 uji baru (lubang 0,6 m kena kedua ban belakang). Dijalankan Keva di laptop: **15/15 lulus** (15.36).
- Hasil (`02_pelabel_roda/hasil/ringkasan_perbandingan.json`): rentang salah hitung Dika tetap 1,84–2,16 m (batas kontak 2,175 → 2,171 m); cooldown tetap mulai 11 km/jam pada 13 m; mobil lurus lajur spawn tetap 9/19 = 47,4%, lajur kiri 10/19.
- **Temuan baru:** jejak belakang sempit → lubang yang bisa dikangkangi tanpa kontak hanya < 0,57 m (estimasi lama: 1,05 m). T5, T6 di `TEMUAN.md` dan `02_pelabel_roda/HASIL.md` diperbarui.
- Keputusan: `lebar_jejak` 0,957 m di `geometri_terukur.json` (rata-rata) **tidak dipakai**.
- Cadangan: `02_pelabel_roda/cadangan_estimasi/` (berkas `kontak_roda` di sana sudah berisi edit Keva 15.25, bukan versi asli) dan berkas `hasil/*_estimasi.*`.
- **Belum:** `TODO_TA.csv` belum ditandai selesai (berkas terkunci, kemungkinan terbuka di Excel). r_w (setengah lebar ban) masih estimasi 0,075 m. Angka T5 masih memakai `pothole_gt.json` lama → dihitung ulang di #18 setelah GT baru (#17).
- 13 Nov 01.10: Dibuat `Bimbingan_5_Butir_TA_Keva.pptx` (9 slide, design system Gallery, urutan 3-1-4-5-2, butir 4 berisi dua pilihan: kamera saja / lubang 3D + LiDAR-IMU). Belum: cek material med_samping, arsip 21 GB, make package (#13).

---

## 2026-11-16 (Senin) — Butir TODO #16: cek material lubang (persiapan oleh Claude)

### Yang dikerjakan
| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 1 | Membaca string biner aset `Aset_Lubang` dan `train_fix.uasset` (tanpa editor) | Lihat temuan awal di bawah | `train_fix_migrate/Content/Carla/Maps/` |
| 2 | Menulis skrip Python untuk Unreal Editor yang mengekspor nama aktor, posisi, ukuran, material, tekstur, dan label GT Dika | Ditulis, **belum diuji** (butuh editor) | `alat_carla/cek_material_lubang.py` |

### Temuan awal (Dugaan kuat, perlu konfirmasi di editor)
- `High.uasset`, `Med.uasset`, `highs.uasset` adalah **ObjectRedirector**, bukan material. Rantai: `High` → `Med` → `highh`; `highs` → `meds`. Nama material tidak bisa dipercaya.
- Material asli: `highh` → tekstur `hiigh` (sumber `high-removebg-preview.png`); `Low` → tekstur `Lows` (sumber `T_DecRodCrack_1_op.TGA`, decal retakan bawaan CARLA); `meds` → tekstur `medd` (sumber `CRACK-removebg-preview.png`).
- Peta `train_fix.uasset` hanya mereferensikan dua material: `Low` dan `highh`. Ada 18 nama `hole_low*` dan 21 nama `med_samping detect*` (total 39 = jumlah entri `pothole_gt_backup_lengkap.json`).
- Jika `hole_low*` memakai `Low` (retakan), YOLO yang memberi Low benar dan GT "High" yang keliru (E6). Pemetaan per aktor belum bisa dibaca dari biner.

### Belum dikerjakan (menunggu Keva)
- Menjalankan `cek_material_lubang.py` di editor source build dan mengirim CSV-nya.
- Mencocokkan hasil dengan GT, lalu memperbarui E6, T4, H1, dan butir #3 di PERBEDAAN_PROPOSAL.md.

## 2026-11-17 (Selasa) — Butir #16 selesai, draf GT baru (#17)

### Yang dikerjakan
| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 1 | Keva menjalankan `cek_material_lubang.py` di editor | 40 objek, CSV lengkap | `alat_carla/cek_material_lubang.csv` |
| 2 | Claude mencocokkan CSV dengan GT Dika | 19/19 GT benar (High, posisi ≤ 0,4 mm, ukuran cocok) | PERBEDAAN_PROPOSAL.md, pembaruan 17 Nov |
| 3 | Claude membangun draf GT dari CSV | 32 High + 8 Low (retakan) | `alat_carla/pothole_gt_editor.json` |

### Koreksi atas entri 16 Nov
- Dugaan "hole_low* memakai material Low, jadi GT keliru" **salah** untuk lubang di area GT. Pembaruan 12 Nov di PERBEDAAN_PROPOSAL.md sebenarnya sudah menunjukkannya, tapi belum Claude baca saat itu.

### Belum
- Menentukan angka `severity` untuk Low di GT baru (konvensi GT Dika: High = 0,9; `carla_env.py`: urutan lain, lihat T3).
- Tanya Dika: apakah segmen x −7 s.d. +130 dipakai untuk training atau evaluasi.
- Hitung ulang T5/T6 dengan GT baru (#18). Tandai #16 selesai di `TODO_TA.csv`.

## 2026-11-17 (Selasa) sore — instruksi TODO #17–#20 (Claude)

### Yang dikerjakan
| No | Pekerjaan | Hasil | Lokasi |
|---|---|---|---|
| 1 | Instruksi langkah demi langkah #17–#20 | Ditulis | `INSTRUKSI_17-20.md` |
| 2 | Skrip pencocokan hasil ukur paket vs GT editor, menulis GT v2 lengkap (40) + segmen Dika (19) | Dites dengan `geometri_terukur.json` lama (18 objek): pencocokan posisi berjalan; hasil wajar BELUM SELESAI karena data lama tidak memuat `med_samping` | `alat_carla/cocokkan_gt.py` |
| 3 | Skrip baseline mobil lurus GT v2 + sapuan offset lateral | Dites dengan GT editor segmen Dika: lajur spawn 9/19 (47,4%), lajur kiri 10/19 (52,6%), offset ±0,5 m tetap 47,4% | `02_pelabel_roda/baseline_lurus_v2.py` |

### Keputusan dan asumsi (perlu Keva setujui)
- Severity angka Low = 0,3 (default `--sev_low`). Low tidak dihitung pelabel roda (hanya Medium/High).
- Baseline Gate 1 memakai segmen Dika saja (x −299,5 s.d. −27, 19 lubang).
- Offset awal acak runner: lateral ±0,5 m, longitudinal ±2 m, seed = nomor episode.
- `time.sleep` hanya boleh dihapus jika `synchronous_mode = True`; perlu cek frame kamera = frame dunia.

### Belum (dikerjakan Keva)
- Menjalankan #17–#20 di laptop sesuai `INSTRUKSI_17-20.md`.

## 2026-11-17 (Selasa) 18.10 — #17 selesai, #18 selesai

- #17 (Keva menjalankan, Claude memeriksa): `geometri_terukur_v2.json` dari CARLA paket = 40 objek. `cocokkan_gt.py`: **40/40 cocok**, jarak maks 0,6 mm, ukuran sama, tidak ada objek lebih/kurang. GT v2: `alat_carla/pothole_gt_v2_lengkap.json` (40: 32 High + 8 Low, severity Low = 0,3) dan `pothole_gt_v2_segmen_dika.json` (19 High). Sudah di-commit Keva (`9ef848b`).
- #18 (dijalankan Claude di laptop): `02_pelabel_roda/hasil_gt_v2/baseline_lurus_v2.json`. Mobil lurus lajur spawn y 250,5: **9/19 = 47,4%** (pelabel roda dan logika Dika sama). Lajur kiri y 247,2: 10/19 = 52,6%. Offset acak ±0,5 m: tetap 47,4%. Sama untuk cerah, hujan, malam. Angka lama T5 terkonfirmasi dengan GT terukur + geometri terukur.
- Dampak: run malam lab 7/19 (36,8%) tetap di bawah mobil lurus (E4), masih 1 episode → tunggu 30 episode (#21).
- Belum: commit hasil #18; lanjut #19.

## 2026-11-17 (Selasa) 18.30 — #19 runner diedit (Claude), belum diuji di CARLA

Lokasi: `10_runner/DQN_Akselerasi vertikal/` (salinan; asli di-commit `9ae5bd2`, lihat `git diff`). Semua edit ditandai `# [#19]`.
- Dicek dulu: `carla_env.py` memakai `synchronous_mode = True`, `fixed_delta_seconds = 0.05` → `sleep` aman diganti.
- `carla_env.py`: host `127.0.0.1`; `time.sleep` di `reset()` dan `step()` diganti `_tunggu_kamera(frame)` (tunggu sampai `image.frame` = frame tick, batas 2 s, hitung `kamera_telat`). Alasan: tanpa sleep, YOLO bisa membaca gambar langkah sebelumnya. Offset spawn acak `random.Random(seed)`; seed None = perilaku asli Dika.
- `cleanTest.py`: argumen `--cuaca --episodes --seed_awal --offset_x 2.0 --offset_y 0.5 --tampil --video`. Keluaran ke `log_runner/<waktu>_<cuaca>/`: `posisi_epXX_seedN.csv` (step, t_sim, frame_dunia, frame_kamera, x, y, yaw, v_kmh, aksi, deteksi, hits, avoids), `ringkasan_episode.csv` (detik, faktor real-time, kamera_telat), `sensor_log_all_episodes.csv` (format Dika). Video default mati (D: pernah penuh).
- Tidak diubah: reward/logika hit-avoid Dika, `pothole_gt.json` lama (posisinya identik dengan GT v2), model, YOLO.
- Belum: uji 1 episode (Keva).

## 2026-11-17 (Selasa) 18.45 — uji 1 episode runner #19 (Keva menjalankan, Claude menganalisis)

- Run `log_runner/20261117_183510_ClearNoon/`: 2.637 langkah, 125,7 s, faktor real-time 1,05, kamera telat 0. Offset seed 0: x +1,378, y +0,258.
- Mekanik runner **lulus**: frame_kamera = frame_dunia di 2.637/2.637 baris, frame naik tepat 1 per langkah, x −298,1 → −27,0.
- **Episode TIDAK VALID sebagai baseline:** `Yolo/best_pure.pt` tidak ada di salinan (`YOLO model error`, kode Dika hanya mencetak peringatan lalu lanjut). Deteksi = 0 di semua langkah → agen buta (STRAIGHT 96%). y melayang ke 248,07 (zona antar-lajur).
- Temuan sampingan (agen buta, 1 episode): logika Dika 12 HIT / 7 AVOID, pelabel roda **17 kena / 2 terhindar**. Selisih 5 lubang = bug ambang lateral (T6) pada lintasan nyata.
- Perbaikan Claude: `carla_env.py` kini `raise RuntimeError` jika YOLO tidak termuat ([#19]).
- Belum: salin `best_pure.pt` (SHA-256 7b6b44f3…, BUKAN versi Agen DRL 3bb64fb3…) ke `10_runner/.../Yolo/`, ulangi 1 episode. Hapus folder kosong `log_runner/20261117_183234_*` dan `_183420_*` (hanya berisi `video/` kosong).

## 2026-11-17 (Selasa) 18.50 — #19 SELESAI: uji ulang dengan YOLO (Keva menjalankan, Claude menganalisis)

- Run `log_runner/20261117_184625_ClearNoon/`, seed 0: YOLO termuat di CUDA. 2.910 langkah, 170,4 s, faktor real-time 0,85 (dengan jendela cv2), kamera telat 0.
- Mekanik: frame_kamera = frame_dunia 2.910/2.910, x −298,1 → −27,0, y 247,4–251,3. Deteksi aktif di 92% langkah; aksi STRAIGHT 76%, LEFT 12%, RIGHT 11%.
- Hasil: **18/19 terhindar (94,7%)**. Logika Dika dan pelabel roda sepakat: satu-satunya kontak ph_0010 (ban kanan depan + belakang). Dika melaporkan 100% cerah. Baru 1 episode.
- YOLO menambah ±45 s/episode dibanding run buta (125,7 s).
- Berikutnya #20: 5 episode `--tampil 0`.

## 2026-11-17 (Selasa) 19.15 — #20 SELESAI: waktu per episode dan keputusan laptop (Keva menjalankan, Claude menganalisis)

- Run `log_runner/20261117_185215_ClearNoon/`, 5 episode, seed 0–4, `--tampil 0`.
- **t = 137,3 s/episode rata-rata** (135,4–138,8), faktor real-time 1,06, kamera telat 0 di semua episode. Jendela cv2 menambah ±33 s (170,4 s di run sebelumnya).
- **Keputusan: laptop.** Gate 1 (90 ep) ≈ 3,4 jam = 1 malam. Fase 3 (±3.600 ep) ≈ 137 jam ≈ 14 malam × 10 jam. Masuk baris "≤ 150 s" di tabel INSTRUKSI. Cloud tidak dibutuhkan; PC lab sebagai cadangan.
- VRAM dan suhu GPU **tidak tercatat**. Rekam otomatis saat run Gate 1 dengan `nvidia-smi ... -l 10` (lihat bawah).
- Hasil lubang: kelima episode 18/19, dan **selalu ph_0010 yang kena** (pelabel roda dan logika Dika sepakat). Ini sistematis, bukan acak. Dika melaporkan 19/19 cerah. Dugaan (belum dicek): agen belok kanan menghindari ph_0009 (x −160,7, lajur kiri) lalu tidak sempat kembali sebelum ph_0010 (x −146,1, lajur kanan, 14,6 m kemudian).
- Episode 4: berhenti di x −32,07 karena **tabrakan** (reward −300, done) setelah semua lubang dilewati, sehingga bonus finis +800 hilang (total 980 vs ±2.085). Metrik lubang tidak terpengaruh. Objek yang ditabrak belum diketahui; `collision_history` tidak mencatat `other_actor`.
- Nondeterminisme terkonfirmasi lagi: seed 0 memberi 2.910 langkah (run 18.46) vs 2.897 langkah (run ini).
- Belum: catat `other_actor` tabrakan di runner; cek video/lintasan ph_0009–ph_0010; lanjut #21 (30 ep × 3 kondisi).

## 2026-11-18 (Rabu) 18.10 — persiapan #21 (Claude)

- `INSTRUKSI_21.md` ditulis.
- `10_runner/.../jalankan_baseline.bat`: ClearNoon → SoftRainNoon → ClearNight, 30 ep, seed 0–29, `--tampil 0`; mode lanjut setelah crash.
- `10_runner/.../analisis_baseline.py`: penghindaran per episode (pelabel roda + logika Dika, GT v2 segmen Dika), rata-rata, CI 95% bootstrap, lubang tersering kena, tabrakan, finis. Dites pada run 5 ep 17 Nov: 94,7% (keduanya), ph_0010 5/5, 1 tabrakan.
- Runner: callback tabrakan kini mencatat `other_actor.type_id` + x ke kolom `tabrakan` di `ringkasan_episode.csv` ([#21]).
- Asumsi: hujan = `SoftRainNoon` (dari `cleanTest copy.py`; laporan Dika tidak menyebut preset) → tanya Dika. Malam tanpa lampu kendaraan (kode Dika tidak menyalakan lampu).
- Belum: Keva menjalankan run (±3,5–4,5 jam).

## 2026-11-18 (Rabu) 22.10 — #21 run malam pertama gagal start (Claude)

- ClearNoon 30/30 dan SoftRainNoon 30/30 selesai (`log_runner/20261118_180956_ClearNoon`, `_193811_SoftRainNoon`).
- ClearNight gagal sebelum episode 1: `apply_settings` time-out 15 s tepat setelah `load_world` (server masih sibuk setelah run hujan). Sama dengan percobaan pertama 17 Nov. Tidak ada data malam yang terekam (folder `_204629_ClearNight` kosong, aman dihapus/dipindah).
- Perbaikan: timeout 60 s saat load_world/apply_settings + coba ulang 3× ([#21] di `carla_env.py`).
- Catatan kosmetik: waktu di baris `=====` bat sama semua karena `%time%` di dalam blok `for` diekspansi sekali.
- Belum: jalankan `jalankan_baseline.bat ClearNight 0 30`.

## 2026-11-19 (Kamis) 00.30 — #21 SELESAI: baseline π_Dika 30 ep × 3 kondisi (Keva menjalankan, Claude menganalisis)

Run: `10_runner/.../log_runner/20261118_180956_ClearNoon`, `_193811_SoftRainNoon`, `_223851_ClearNight`; ringkasan `hasil_baseline.json`. Seed 0–29, offset ±2 m / ±0,5 m, GT v2 segmen Dika.

| Kondisi | Pelabel roda (CI95) | Logika Dika (CI95) | Laporan Dika | Mobil lurus | Deteksi (frac langkah) |
|---|---|---|---|---|---|
| Cerah ClearNoon | 94,6% [94,2–94,7] | 94,7% [94,7–94,7] | 100% | 47,4% | 0,92 |
| Hujan SoftRainNoon | 92,6% [91,6–93,7] | 94,7% [94,7–94,7] | 84,2% | 47,4% | 0,90 |
| Malam ClearNight | 53,5% [50,5–56,3] | 77,9% [75,1–80,5] | 47,4% | 47,4% | 0,27 |

- **Gate 1 (kriteria E3) tidak terpenuhi di ketiga kondisi**: CI 95% tidak mencakup angka Dika. Arahnya berbeda: cerah lebih rendah, hujan dan malam lebih tinggi (menurut logika Dika).
- Cerah: ph_0010 kena 30/30 (sistematis), ph_0002 1/30.
- Hujan: hasil logika Dika identik dengan cerah (18/19 di 30/30 ep) → `SoftRainNoon` kemungkinan lebih ringan dari hujan Dika. Pelabel roda menangkap kontak tambahan (ph_0011 5×, ph_0012 3×, ph_0018 3×) yang tidak dicatat logika Dika.
- Malam: **logika Dika melebih-lebihkan penghindaran 24 poin** (77,9 vs 53,5%). Dengan pelabel roda, agen hanya ±6 poin di atas mobil lurus. ph_0002, ph_0010, ph_0017 kena 30/30.
- **Kejanggalan malam:** logika Dika di sini 77,9% (mode 15/19), padahal laporan Dika 9/19 dan run lab 10 Nov 7/19 (kode & model sama). Deteksi 27% langkah vs ±16% frame di rekaman Dika. Dugaan: render malam build paket laptop ≠ PC lab/editor (pencahayaan/exposure), atau efek offset. Belum diuji.
- Waktu: cerah 175,6 s/ep (lebih lambat; penyebab belum diketahui, mungkin laptop dipakai saat itu), hujan 135,8, malam 134,0. Tabrakan 0 di 90 ep. Kamera telat 0.
- GPU (`log_runner/gpu_baseline.csv`, 1.985 sampel): **VRAM median 7.784 MiB, maks 7.884 MiB (≈ penuh dari 8 GB)**; suhu median 60 °C, maks 74,9 °C (malam); utilisasi median 56%.
- Dampak: VRAM hampir habis → menambah monitor/ensemble di proses yang sama berisiko OOM; perlu dicek sebelum Fase 2.
- Belum: (1) diagnosis malam: 3 ep `--offset_x 0 --offset_y 0` + 1 ep `--video 1` untuk dibandingkan kecerahannya dengan `malam.mp4` Dika; (2) tanya Dika preset hujan; (3) keputusan dosbing: baseline baru vs reproduksi (butir #1); (4) #22 formal.

## 2026-11-19 (Kamis) 00.45 — diagnosis malam #1: offset bukan penyebab (Keva menjalankan, Claude menganalisis)

- Run `log_runner/20261119_003030_ClearNight`, 3 ep, offset 0, seed 0–2.
- Logika Dika: 15, 15, 18 terhindar (rata-rata 84%). Pelabel roda: 11, 11, 13 (61%). Deteksi 25–26% langkah. Pembanding run dengan offset (seed 0–2): logika Dika 16, 12, 15; roda 12, 10, 9.
- **Kesimpulan: offset acak bukan penyebab** angka malam jauh di atas laporan Dika (9/19) dan run lab (7/19). ph_0002, ph_0010, ph_0017 tetap kena.
- Kandidat penyebab tersisa: (a) pengganti `sleep` (`_tunggu_kamera`) membuat YOLO selalu melihat frame terkini; di kode asli, frame bisa basi kalau render malam > 50 ms; (b) render malam build paket laptop ≠ PC lab.
- Ditambahkan flag `--sleep_asli 1` ([#21b]): kembali ke `time.sleep(0.05)` seperti Dika; `frame_kamera` tetap dicatat sehingga keterlambatan frame terlihat. Folder run diberi akhiran `_sleepasli`.
- Belum: jalankan 3 ep `--sleep_asli 1`. Jika hasil turun ke ±7–9/19 → penyebab (a), dan baseline Dika dipengaruhi frame basi (temuan). Jika tetap ±15/19 → penyebab (b).

## 2026-11-19 (Kamis) 01.15 — diagnosis malam #2: sleep bukan penyebab; persepsi di laptop jauh lebih kuat (Claude)

- Run `log_runner/20261119_004205_ClearNight_sleepasli`, 3 ep, offset 0, `--sleep_asli 1`: logika Dika 16, 15, 18; roda 12, 9, 12; deteksi 24–28%. **Lag frame kamera = 0 di semua langkah**: di laptop, gambar selalu tiba dalam 50 ms, jadi pengganti sleep tidak mengubah apa pun. Kandidat (a) gugur. 229–232 s/ep (sleep membuat 70% lebih lambat).
- Metrik T20 (deteksi agen saat pusat lubang 3–15 m di depan) dihitung dari log laptop:

| Kondisi | Laptop (ini) | Rekaman Dika (T20) |
|---|---|---|
| Cerah | 96,8% | 59% |
| Hujan | 96,3% | 50% |
| Malam | 30,7% (sleep asli 30,0%) | 6% |
| Deteksi saat tidak ada lubang 3–15 m: cerah / hujan / malam | 70 / 62 / 9,5% | 10 / 32 / ? |

- Kesimpulan sementara: YOLO yang sama mendeteksi jauh lebih sering di render laptop pada **semua** kondisi → penyebab utama kemungkinan **lingkungan render** (build paket Shipping laptop vs PC lab/editor; tingkat kualitas grafis, LOD/streaming tekstur decal), bukan kode runner. Catatan: definisi "tidak ada lubang" di sini = tidak ada di 3–15 m; lubang > 15 m bisa ikut terdeteksi.
- Usulan: satu uji murah lagi (CARLA `-quality-level=Low`, 3 ep malam), lalu berhenti dan bawa ke dosbing sebagai baseline baru di lingkungan laptop.

## 2026-11-19 (Kamis) 11.30 — koreksi: semua run #20–#21 memakai CARLA `-quality-level=Low`

- Keva: `CarlaUE4.exe` selama ini dijalankan dengan `-quality-level=Low` untuk ketiga kondisi (dan diagnosis malam). Usulan uji "Low" di entri 01.15 tidak berlaku; yang perlu diuji justru **Epic** (default; kemungkinan yang dipakai Dika lewat editor/`make launch`, belum dikonfirmasi).
- Dampak: deteksi YOLO yang jauh lebih tinggi dari rekaman Dika (T20) kemungkinan besar terkait kualitas render Low. Baseline #21 = π_Dika **di lingkungan laptop, kualitas Low**, bukan lingkungan Dika.
- Catatan VRAM: 7,8 GB kemungkinan sebagian besar alokasi rakus TensorFlow (tidak ada `set_memory_growth` di kode), bukan kebutuhan sebenarnya.
- Belum: uji 3 ep malam di Epic (deteksi, waktu, VRAM) → putuskan kualitas standar TA; tanya Dika kualitas & preset hujan.

## 2026-11-19 (Kamis) 13.25 — diagnosis malam #3: kualitas render adalah penyebabnya (Keva menjalankan, Claude menganalisis)

- Run `log_runner/20261119_131412_ClearNight`, CARLA **Epic** (default), 3 ep, offset 0, seed 0–2.
- **Logika Dika: 9, 7, 6** (rata-rata 38,6%) → cocok dengan laporan Dika 9/19 dan run lab 7/19. Di Low dengan seed sama: 15, 15, 18.
- **Pelabel roda: 3, 2, 2 (12,3%)** → jauh di bawah mobil lurus 47,4%. Logika Dika melebih-lebihkan ±26 poin.
- Deteksi: 20–21% langkah; saat lubang 3–15 m 24–25% (Low: 31%; rekaman Dika: 6%). Waktu 131–134 s/ep (sama dengan Low).
- Kesimpulan: **kualitas render (`-quality-level`) adalah penyebab utama** perbedaan dengan angka Dika. Run #21 sebelumnya (Low) bukan lingkungan Dika.
- Usulan keputusan: standar TA = **Epic** (cocok dengan Dika, waktu sama). Data Low disimpan sebagai temuan pergeseran render (kandidat skenario OOD).
- Perapian (Claude): run Low 17–19 Nov dipindah ke `log_runner/_kualitas_low/` (termasuk `gpu_baseline.csv`). Folder Epic diagnosis gagal dipindah (Permission denied, kemungkinan masih terkunci Windows) → Keva pindahkan manual ke `log_runner/_diagnosis/`.
- `cleanTest.py`: argumen `--label` (nama folder diberi akhiran kualitas). `jalankan_baseline.bat`: `--label Epic` + catatan WAJIB buka CARLA tanpa `-quality-level`.
- Belum: ulangi #21 di Epic (90 ep, ±3,5 jam) + perekam GPU; uji VRAM Epic.

## 2026-11-19 (Kamis) 14.25 — persiapan ulang #21 di Epic (Claude)
- `10_runner/.../jalankan_baseline.py`: pengganti `.bat`, lanjut-otomatis dari seed yang belum selesai setelah time-out/crash (maks 3×/kondisi, jeda 60 s), jeda 30 s antar kondisi, log ke `log_runner/jalankan_baseline.log`, label folder `_Epic`.
- Anti time-out di `carla_env.py` (60 s + 3× coba ulang `apply_settings`, dipasang 18 Nov 22.10) tetap berlaku.
- `INSTRUKSI_21_EPIC.md` ditulis.
- Belum: Keva menjalankan run Epic.

## 2026-11-19 (Kamis) 18.00 — #21 dan #22 SELESAI (Epic)
- Run Epic 14.28–17.54 tanpa time-out (3× SELESAI 30/30 di `jalankan_baseline.log`).
- Hasil + kesimpulan: `HASIL_BASELINE.md`, `10_runner/.../hasil_baseline_epic.json`. Cerah tereproduksi (logika Dika 99,5% [98,8–100]); hujan 100% (preset ≠ Dika?); malam logika Dika 36,3%, pelabel roda 17,0% vs mobil lurus 47,4%.
- Tabrakan cerah seed 2 & 8: `static.wall` x ≈ −37.
- `analisis_baseline.py`: perbaikan pencarian angka Dika untuk folder berlabel `_Epic`.
- Belum: #23 Gate 1 (butuh keputusan dosbing atas kriteria); tanya Dika preset hujan; tandai #21–#22 di `TODO_TA.csv`.

## 2026-11-21 (Sabtu) 20.10 — pencocokan preset hujan + temuan Scalability High (Claude)
- **Temuan:** ketiga video layar Dika (`TA_Dika/Video Test/final cerah.mp4`, `hujan.mp4`, `malam.mp4`) menunjukkan Unreal Editor (Play) dengan label viewport **`Scalability: High`**. Lingkungan Dika = Editor + High, bukan paket + Epic. Baseline #21–#22 (paket, Epic) perlu dibaca dengan catatan ini; malam di Epic sudah mendekati angka Dika, tetapi selisih High vs Epic belum diukur.
- Tangkapan dari video Dika disimpan di `11_cuaca/_pratinjau_dika/` (frame layar + potongan label Scalability).
- Dibuat `11_cuaca/cocokkan_cuaca.py` (referensi / ambil / bandingkan) dan `11_cuaca/INSTRUKSI_CUACA.md`.
- `referensi` sudah dijalankan untuk cerah, hujan, dan malam (60 frame/video, area x ≥ 300, kanal R/B dibalik) → `11_cuaca/referensi/`. Median hujan Dika vs cerah Dika: saturasi 12,7 vs 36,3; gradien pita jauh 16,8 vs 43,3 (kabut tebal); luminansi jalan 135,5 vs 174,8.
- `bandingkan` diuji dengan data tiruan (frame Dika sendiri): alur jalan. `ambil` **belum diuji** (butuh CARLA).
- Dugaan sebelum render (dicatat supaya tidak ditafsirkan setelah melihat hasil): hujan Dika ≈ HardRainNoon (langit tertutup penuh, kabut tebal), bukan SoftRainNoon.
- Belum (Keva): render EditorHigh + PaketEpic, bandingkan, kirim hasil; tanya Dika preset hujan dan apakah memang Scalability High.

## 2026-11-21 (Sabtu) 20.40 — hasil pencocokan cuaca: hujan Dika = HardRainNoon (Keva menjalankan, Claude menganalisis)
- Render `ambil` EditorHigh dan PaketEpic berhasil (7 preset × 8 titik). Hasil: `11_cuaca/hasil_EditorHigh/`, `11_cuaca/hasil_PaketEpic/`.
- **Hujan:** HardRainNoon juara di kedua render (skor 0,35 High / 0,42 Epic). Runner-up jauh: 3,69–3,70 (selisih ±9×). Montase cocok: kabut tebal, langit abu rata, jalan basah. SoftRainNoon (yang dipakai #21) skor 4,75 dan secara visual hampir sama dengan cerah → menjelaskan kenapa baseline hujan #21 = cerah.
- **Uji kewarasan cerah: lolos sebagian.** WetNoon (0,17–0,19) dan ClearNoon (0,22–0,30) seri di dalam derau (< 0,3 IQR); semua preset berawan/hujan > 2,5. Artinya metrik membedakan atmosfer (awan, kabut) dengan sangat baik, tetapi tidak bisa membedakan preset yang hanya berbeda kebasahan jalan pada langit cerah. Untuk keputusan hujan ini tidak masalah, karena tidak ada preset lain yang mendekati HardRainNoon.
- **High vs Epic:** median semua metrik berbeda < 1 unit untuk setiap preset → untuk tampilan cuaca siang, Scalability High (Dika) ≈ Epic (paket). Belum diuji: malam, dan perilaku YOLO (bukan hanya statistik citra).
- **Implikasi:** kode Dika yang ada (`SoftRainNoon`) ≠ kode yang dipakai saat laporan (HardRainNoon menurut video). Konsisten dengan T13/T19. Dugaan sebelum render (HardRainNoon) terkonfirmasi.
- Belum (Keva): baseline hujan ulang 30 ep `python jalankan_baseline.py --kondisi HardRainNoon` (paket, Epic); konfirmasi ke Dika; perbarui HASIL_BASELINE.md setelah run.

## 2026-11-21 (Sabtu) 21.45 — baseline hujan HardRainNoon 30 ep + status Gate 1 (Keva menjalankan, Claude menganalisis)
- Run `10_runner/.../log_runner/20261121_204019_HardRainNoon_Epic`, paket Epic, seed 0–29, SELESAI 30/30 tanpa time-out.
- **Akhir episode: finis 10, keluar jalan 11 (y < 245,55, sisi kiri), tabrak tembok 9.** Bandingkan cerah 28 finis / 2 tabrak, SoftRain 30 finis, malam 30 finis. Di hujan lebat agen tidak stabil dan mengakhiri 2/3 episode sebelum garis akhir.
- **Bug metrik ditemukan (Claude):** `analisis_baseline.py` menghitung lubang yang tidak tercapai sebagai "terhindar". Tidak berpengaruh untuk run lama (hampir semua finis), tetapi membesarkan hasil hujan. Ditambahkan dua versi ([#21c]); default `--out` kini `hasil_baseline_<kondisi>.json` agar tidak menimpa hasil lama.

| HardRainNoon, 30 ep | % | CI 95% |
|---|---|---|
| Pelabel roda, cara lama (tak tercapai = terhindar) | 71,9 | 66,7–77,2 |
| Pelabel roda, hanya lubang yang dilewati | 66,7 | 60,8–72,3 |
| Pelabel roda, tak tercapai = gagal | 54,6 | 47,4–61,6 |
| Logika Dika (cara lama) | 71,8 | 63,5–79,1 |
| Laporan Dika | 84,2 | 1 run |

- Logika Dika pada 10 episode yang finis (penghitung avoids di `ringkasan_episode.csv`): 168/190 = **84,0%**, sama dengan laporan Dika. Run hujan Dika juga finis (2.911 langkah). Tafsiran: angka 84,2% Dika konsisten dengan satu run yang kebetulan finis (peluang ±1/3), bukan perilaku rata-rata. Ini pengondisian setelah melihat data → dipakai sebagai penjelasan, bukan klaim reproduksi.
- Status Gate 1 dengan kriteria E3 (CI mencakup angka Dika): cerah ya; hujan tidak (84,2 di luar [63,5–79,1]); malam tidak. Dengan kriteria revisi (baseline ditetapkan + setiap selisih punya penyebab teridentifikasi): ketiganya terjelaskan → usulkan ke dosbing.
- Kecelakaan kecil (Claude): `analisis_baseline.py` versi lama menimpa `hasil_baseline.json`; sudah dipulihkan dari commit 0b69b27, hasil hujan disimpan di `hasil_baseline_hardrain_epic.json`. `git status` dari Claude meninggalkan `.git/index.lock` → dipindah ke `.git/stale-index-lock-claude-2111` (aman dihapus).
- Belum: memo Gate 1 untuk dosbing; perbarui `HASIL_BASELINE.md` (hujan = HardRainNoon); putuskan metrik utama; commit.

- 21.50 (Claude): `10_runner/DQN_Akselerasi vertikal/INSTRUKSI_ANALISIS_BASELINE.md` ditulis (cara pakai, arti tiap baris output, pemeriksaan wajib, error umum).
- 21.55 (Claude): output Keva identik dengan analisis Claude (4 kondisi lolos pemeriksaan: 30 ep, tanpa seed ganda). `analisis_baseline.py`: SoftRainNoon tidak lagi diberi pembanding "laporan Dika 84.2%" (hujan Dika = HardRainNoon).
- 22.05 (Claude): `HASIL_BASELINE.md` diperbarui (hujan = HardRainNoon, metrik utama + kegagalan episode, SoftRainNoon ditandai preset keliru). Memo Gate 1 untuk dosbing ditulis: https://claude.ai/artifact/5Xb62EK5SJRjq6WvwJyFwj (3 keputusan diminta: kriteria revisi, metrik utama, perlu/tidak uji malam di Editor High). Belum (Keva): kirim memo ke dosbing, tanya Dika, commit.

## 2026-11-21 (Sabtu) 23.10 — #24 dan #25 ditulis (Claude); belum dijalankan di CARLA

Folder baru `12_lingkungan/`. Kode Dika tidak diubah (env baru = turunan `CarlaEnv`). Instruksi: `12_lingkungan/INSTRUKSI_24_25.md`.

| No | Pekerjaan | Hasil | Berkas |
|---|---|---|---|
| 24 | Generator tata letak dari seed, backend grid (`enable_environment_objects` pada 40 slot GT v2) + spawn (`static.prop.mesh`) | 30 seed → 30 tata letak, deterministik di Python 3.13 (cloud) dan 3.10 (VM laptop) | `generator_tata_letak.py` |
| 25a | Katalog skenario REG, ID0, A1–A6, B3, C1–C4, D1, E1, E2 × 3 tingkat; mode konstan/transisi | 120 kombinasi bisa dibangkitkan dari seed (`python skenario.py`); B1, B2 butuh aset | `skenario.py` |
| 25b | Env skenario: cuaca + transisi berbasis posisi, lampu, throttle, kendaraan, korupsi citra, hook persepsi | State 10-D identik dengan fungsi asli Dika pada citra CARLA (uji) | `env_skenario.py`, `persepsi_hook.py` |
| 25c | Logger per langkah: pose, aksi, Q, state, deteksi, cuaca, f_transisi + NPZ fitur 896-D, logit top-100 anchor, semua deteksi | Terbaca ulang lewat `muat_episode()` | `logger_skenario.py` |
| 25d | Runner + matriks dengan lanjut-otomatis | Matriks bawaan 28 kondisi × 30 ep ≈ 33 jam | `jalankan_skenario.py`, `jalankan_matriks.py` |
| — | Uji: 101 unit + 8 end-to-end (CARLA tiruan, YOLO `best_pure.pt` dan `model_best.h5` asli) | 109 lulus | `tests/` |
| — | Skrip pemeriksaan + kalibrasi di CARLA | Belum dijalankan | `uji_carla_24_25.py` |

Temuan saat menulis:
- Ultralytics 8.4.216 memakai **salinan** model di predictor; hook pada `yolo.model` tidak pernah terpanggil. Diperbaiki: hook dipasang pada model predictor setelah inferensi pemanasan, dan dicek ulang tiap langkah. Kalau hook gagal, perilaku agen tidak berubah; kegagalannya dicatat (`hook_tidak_cocok`).
- Hanya 19 posisi lubang tersedia di segmen Dika (semua High, 2 × 3 m). Grid cukup untuk ID0, A*, C2–C4, C1 t1, D1 t1; **C1 t2–3, D1 t2–3, B3 butuh backend spawn** (aset mesh baru + `make package`).

Keputusan/asumsi (perlu Keva setujui; detail di INSTRUKSI bagian "Keputusan desain"): desain berpasangan (tata letak/offset tidak bergantung skenario); ID-0 = 2–5 lubang/100 m sehingga tata letak Dika = C1 t1; A2 t3 = HardRainNoon; A1 pakai LowBeam (REG t3 = malam Dika tanpa lampu); transisi onset 30–55% ruas, rampa 20 m; C3 dari pita di luar ID-0; REG ditambahkan untuk uji regresi.

Belum (Keva): Langkah A `uji_carla_24_25.py semua` + 2 run uji (±25 menit); Langkah B regresi REG 3 × 30 ep (1 malam); keputusan perlu/tidaknya backend spawn. Belum (Claude): pelabel kegagalan per lintasan lubang + analisis Fase 2 dari log ini.

## 2026-11-21 (Sabtu) 23.45 — perbaikan hook persepsi + hasil Langkah A (Keva menjalankan, Claude menganalisis)

- **Bug:** `hook persepsi error: Inplace update to inference tensor outside InferenceMode`. Ultralytics 8.4.13 (laptop) mengubah tensor secara in-place di NMS; tensor tangkapan hook dibuat di dalam `torch.inference_mode()`. Di cloud (8.4.216) tidak muncul. Perbaikan di `persepsi_hook.py`: ekstraksi dijalankan di dalam `inference_mode`, NMS diberi salinan, error NMS lain jatuh ke pencocokan cadangan. Direproduksi dengan 8.4.13 lalu diuji: 109 lulus di 8.4.13 dan 8.4.216.
- **Bug pelaporan:** kolom `hook_tidak_cocok` di ringkasan menunjukkan 0 padahal 2.579/2.869 langkah tidak terekam (langkah tanpa rekaman tidak dihitung). Sekarang kolom itu = tidak cocok + tidak terekam, dan runner mencetak peringatan jika > 1% langkah.
- Run REG t1 seed 0–1 (23.13): perilaku valid (19/19 terhindar, 0 HIT, finis), tetapi persepsi ±90% kosong → dipindah ke `log_skenario/_persepsi_tak_terekam/` agar seed 0–1 diulang.
- `slot`: 40/40 slot cocok, 1 objek per slot. **LULUS.**
- `toggle`: visual lubang hilang saat mati dan kembali saat nyala; YOLO 1 kotak (nyala) vs 0 (mati). **LULUS.** Kriteria otomatis lama (selisih piksel) keliru karena awan/anti-aliasing memberi selisih sama besar; diganti kriteria YOLO.
- `kecepatan`: throttle 0,30 → 7,63 km/jam (cocok dengan ±7 baseline); 0,60 → 23,8; 0,70 → 34,5. Target C2 20/25/30 km/jam ≈ throttle 0,55/0,61/0,66 (interpolasi).
- `azimut`: metrik memilih 210°, seri dengan 180°. Visual: 180° = matahari tepat di ujung jalan → `kalibrasi_lingkungan.json` diubah ke 180°. Lubang tampak sangat berbeda saat backlit (tepi keemasan).
- Belum (Keva): ulangi `python jalankan_skenario.py --kode REG --tingkat 1 --episodes 2` dan A3 transisi 1 ep; cek kolom `hook_tidak_cocok` = 0.

## 2026-11-21 (Sabtu) 23.50 — uji ulang setelah perbaikan hook: LULUS (Keva menjalankan, Claude memeriksa)

- REG t1 seed 0–1 (`log_skenario/20261121_232836_REG_t1_konstan_grid_Epic`): 2.874 dan 2.901 langkah, finis, logika Dika 19/19, persepsi terekam 100% (fitur 896-D tanpa NaN, jumlah deteksi NPZ = jumlah `n_det` CSV), aksi = argmax Q di semua langkah. Offset seed 0 = (1,378; 0,258) sama dengan baseline #21. Deteksi di 90–91% langkah (baseline cerah Epic: 0,92).
- A3 t2 transisi seed 0 (`..._233705_A3_t2_transisi_grid_Epic`): onset x −202,4 → langkah 1.022; rampa 200 langkah (10 s); fog_density 2 → 55, fog_distance → 10. Langkah berdeteksi 0,30 → 0,17; median conf teratas 0,48 → 0,35; jarak fitur neck ke rata-rata pra-onset (z rms) 0,92 → 3,14. Logika Dika tetap 7/7 terhindar (1 episode; belum dihitung pelabel roda).
- Catatan: waktu A3 99,6 s vs REG 150–168 s untuk jumlah langkah serupa; penyebab belum diketahui (baseline #20: 137 s).
- Berikutnya: regresi REG t1–t3 × 30 ep (malam ini).

## 2026-11-22 (Minggu) 07.30 — matriks malam 21–22 Nov: ±40% episode lubang TAK TAMPAK; perbaikan toggle + verifikasi (Claude)

Run: 13 kondisi × 1 ep (uji per kondisi) + REG t1–t3 × 30, 23.44–03.11, tanpa BERHENTI. Semua dipindah ke `12_lingkungan/log_skenario/_toggle_lama_tanpa_verifikasi/` (jangan dipakai untuk analisis).

- **Gejala:** REG t1 logika Dika 389/532 = 73% (baseline 99,5%). Per episode bimodal: 15 ep deteksi YOLO ±90% langkah dan 19/19 terhindar; 13 ep deteksi 2–9% dan 6–9/19 (agen buta). Malam: 12/30 ep deteksi 0,00 persis. Hujan: 8–11/30 ep dengan conf median 0,15–0,19 dan deteksi dekat ≈ jauh (deteksi palsu jalan basah, lubang tak tampak) — tersamar karena tetap ada deteksi.
- **Pembanding:** baseline #21–#22 (cleanTest, tanpa toggle) 0/90 episode seperti ini (deteksi min 0,90 / 0,62 / 0,17).
- **Penyebab (kesimpulan kuat, mekanisme CARLA belum dibuktikan):** `BackendGrid.terapkan` mematikan semua lalu langsung menyalakan slot terpilih dalam satu saat; di CARLA paket ±40% episode berakhir tak tampak. Uji `toggle` 21 Nov lolos karena hanya satu kali dan ada tick di antaranya. Ini kesalahan desain Claude.
- **Perbaikan:** (1) toggle hanya slot yang berubah, dengan tick di antara mati dan nyala; (2) **verifikasi per episode** (`verifikasi_lubang.py`): kamera parameter Dika 8 m (lalu 6 m) di belakang lubang pertama/tengah/terakhir, cuaca sementara ClearNoon, YOLO harus melihat kotak di tengah; gagal → toggle diulang (mati, tick, nyala, tick), maks 3×, lalu error (episode tidak dijalankan); kolom baru `verif_percobaan`, `verif_conf_min`; (3) `cek_kualitas_run.py` menandai episode "buta" (deteksi dekat − jauh < 0,08). Pada run lama: REG t1 menandai tepat 13 seed yang sama, malam 12, hujan 8.
- CARLA tiruan kini meniru bug ini (`BUG_TOGGLE`): cara lama terbukti gagal, cara baru 12/12 episode benar dengan bug selalu aktif, verifikasi memulihkan lubang yang disabotase. 113 uji lulus (Ultralytics 8.4.13 dan 8.4.216).
- Catatan menarik (dari data rusak, hanya hipotesis): di hujan, episode dengan lubang tak tampak semuanya finis tanpa tabrakan; tabrakan/keluar jalan hanya terjadi saat lubang tampak → kegagalan hujan kemungkinan dipicu manuver menghindar, bukan oleh hujan itu sendiri. Uji ulang dengan data baru.
- Belum (Keva): jalankan ulang uji per kondisi + REG (±4,5 jam). #25 belum selesai.

## 2026-11-22 (Minggu) 07.30 — audit dan perapian dokumentasi folder (Claude)

Tujuan: folder mudah dipahami orang baru, tanpa dokumen sekali pakai yang sudah usang. Tidak ada kode atau data yang diubah
(kecuali satu komentar di `12_lingkungan/generator_tata_letak.py` yang merujuk nama berkas lama).

| Tindakan | Berkas |
|---|---|
| Ditulis ulang: ringkasan TA dalam bahasa awam, temuan utama, peta folder lengkap 01–12, urutan membaca, cara menyiapkan lingkungan, tips run semalaman, pertanyaan terbuka, konvensi | `README.md` |
| Kolom `status` dan `catatan_status` ditambahkan (#1–#22 selesai, #23 menunggu dosbing, #24 selesai, #25 berjalan) | `TODO_TA.csv` |
| `INSTRUKSI_24_25.md` → `README.md` folder, status diperbarui (113 uji, Langkah A lulus, verifikasi lubang, `cek_kualitas_run.py`) | `12_lingkungan/README.md` |
| README baru (menggantikan instruksi sekali pakai) | `11_cuaca/README.md`, `08_kunjungan_lab/README.md` |
| Ditulis ulang (dulu "belum pernah dijalankan") | `alat_carla/BACA.md` |
| Banner "arsip/snapshot" + rujukan ke hasil terbaru | `TEMUAN.md`, `PERBEDAAN_PROPOSAL.md` |
| Dihapus (sekali pakai/usang; tetap ada di riwayat git) | `INSTRUKSI_17-20.md`, `INSTRUKSI_21.md`, `INSTRUKSI_21_EPIC.md`, `11_cuaca/INSTRUKSI_CUACA.md`, `08_kunjungan_lab/CEKLIS_LAB.md`, `06_pesan/`, `alat_carla/SETUP_ENV.md` (digantikan `env_laptop/`), `10_runner/.../jalankan_baseline.bat` (digantikan `jalankan_baseline.py`), `.git/stale-index-lock-claude-2111` |
| Ditambahkan | `.gitignore` (`__pycache__`, `.pytest_cache`) |

Keputusan: instruksi langkah-demi-langkah sekali pakai mulai sekarang dibuat sebagai Claude Docs, tidak disimpan di folder ini.

Belum (Keva):
- Tulis keputusan bimbingan 13 Nov di LOG (tidak ada catatannya; `TODO_TA.csv` #5).
- Konfirmasi apakah pesan ke Dika/Retta (#3) sudah terkirim; draf ada di riwayat git (`git show HEAD:06_pesan/pesan_dika.md`).
- Commit perapian ini, sekaligus keluarkan cache yang terlanjur ter-commit: `git rm -r --cached --quiet -- "*__pycache__*" "*.pytest_cache*"` lalu `git add -A`.

## 2026-11-22 (Minggu) 08.00 — uji per kondisi ulang (dengan verifikasi): LULUS 13/13; C4 diperbaiki (Keva menjalankan, Claude menganalisis)

- 13 kondisi × seed 0, 06.51–07.29, semua SELESAI, verifikasi lolos di percobaan pertama (13/13, conf min 0,14–0,52), `hook_tidak_cocok` 0. Toggle hanya-yang-berubah sudah cukup; ulang toggle tidak pernah dibutuhkan.
- `cek_kualitas_run.py`: hanya A5 tertandai (dekat 0,16 vs jauh 0,08), padahal verifikasi membuktikan lubang tampak → efek nyata blur + tetes air, bukan bug.
- Episode berakhir tabrakan: C2 (x −83,5; v median 17,5 km/jam; y 246,9–252,1) dan E2 (x −195,8; 16,3 km/jam; y 246,2–252,5): manuver menghindar melebar pada kecepatan tinggi → tembok sebelum batas out_of_road terpicu; sesuai prediksi T12. D1: `static.wall` x −30,8, struktur dekat garis finis yang sama dengan baseline (x ≈ −37); semua lubang < −33, metrik lubang tidak terpengaruh.
- **Cacat desain C4 (Claude):** Tesla throttle 0,3 melaju 18,2 km/jam (Microlino 7,6) → C4 tercampur dengan C2. Perbaikan: C4 memakai throttle per kendaraan agar kecepatan = Microlino di throttle 0,3 (`target_kmh = ACUAN_MICROLINO`); runner menolak C4 sampai tabel ada. Run C4 lama dipindah ke `log_skenario/_C4_tanpa_kalibrasi_kecepatan/`. 114 uji lulus.
- C2 t1: target 20 km/jam, median terukur 17,5 (fase akselerasi ±6 s + belok mengurangi kecepatan). Laporkan kecepatan terukur, bukan target.
- Status #25: semua kondisi grid berjalan dari seed di CARLA kecuali C4 (menunggu kalibrasi, ±7 menit). Belum: REG ulang, backend spawn (keputusan).

## 2026-11-22 (Minggu) 08.05 — kalibrasi kecepatan C4 (Keva menjalankan, Claude menganalisis)

- `uji_carla_24_25.py kecepatan` (throttle 0,10–0,40): Tesla 0,15 → 8,16; 0,20 → 13,1; 0,30 → 18,2 km/jam. Micra 0,40 → 4,56; C3 0,40 → 5,28; keduanya hampir diam di 0,15–0,25 (±0,2 km/jam) → target 7,6 km/jam di luar tabel; C4 t1–t2 masih ditolak runner (sengaja).
- C4 t3 seed 0 (`log_skenario/20261122_074548_C4_t3_konstan_grid_Epic`): throttle 0,147 → v median 7,30 km/jam (Microlino 7,63). Verifikasi lolos, hook 0. Berakhir `static.wall` x −74,97 saat kembali ke lajur (y 249,5 → 250,5), tanpa lubang dekat. Tesla lebar 2,16 m vs Microlino 1,48 m; sisi kanan ±251,6–251,7 m, Microlino maks 251,2 tanpa tabrakan. **Dugaan (belum dicek visual):** ada tembok/kerb di y ≈ 251,6–251,7, lebih sempit dari ROAD_Y_MAX Dika 252,55 → efek C4 yang sah.
- Belum (Keva): kalibrasi ulang Micra/C3 dengan throttle 0,40–0,70, lalu C4 t1, t2 × 1 ep. Setelah itu #25 selesai untuk lingkup grid.

## 2026-11-22 (Minggu) 08.10 — C4 t1–t3 terkalibrasi; #25 SELESAI untuk lingkup grid (Keva menjalankan, Claude menganalisis)

- Kalibrasi ulang Micra/C3 (throttle 0,40–0,70): Micra 0,55 → 8,03, 0,60 → 12,5, 0,70 → 57,4 km/jam; C3 0,45 → 7,79, 0,55 → 18,3, 0,70 → 72,3 (lonjakan tajam = perpindahan gigi; jangan pakai di atas 0,6).
- Kecepatan median setelah 10 s: Micra 7,57 (throttle 0,535), C3 7,54 (0,447), Tesla 7,30 (0,147) vs Microlino 7,63 → C4 kini hanya menguji dimensi.
- Akhir episode: Micra x −31,2 dan C3 x −32,4 (`static.wall`, struktur dekat finis, setelah lubang terakhir); Tesla x −75,0 sebelum 2 lubang terakhir. Ketiganya yaw ±14–15° ke kanan saat menabrak. **Koreksi** dugaan 08.05: pojok depan-kanan Tesla dengan yaw 14,5° mencapai y ≈ 252,4 (tepi jalan 252,55), bukan tembok di y 251,6 (dugaan lama mengabaikan yaw). Masih 1 episode.
- Analisis C4 nanti: lubang yang tidak tercapai dihitung terpisah, bukan "terhindar" (sama dengan #21c).
- **#25 selesai untuk lingkup grid**: semua kondisi matriks bawaan dibangkitkan dari seed di CARLA, verifikasi lubang per episode, persepsi 100% terekam. Terbuka: backend spawn (C1/D1 t2–3, B3), aset B1/B2, pelabel kegagalan per lintasan lubang + analisis Fase 2, REG ulang.

## 2026-11-22 (Minggu) 16.25 — backend spawn LULUS (Keva membuat aset + package + uji, Claude memeriksa)

- Build baru (aset `/Game/Carla/Static/Lubang/SM_Lubang_High_2x3`): uji_package_train_fix LULUS (18/18), slot 40/40.
- `uji_carla_24_25.py spawn`: blueprint `static.prop.mesh` ada (atribut role_name, mass, scale, ros_name, mesh_path), spawn berhasil, `spawn_tampak.png` bertekstur retak seperti lubang Dika, tabrakan dengan prop: tidak ada. `imu_z_maks` 209,8 m/s² kemungkinan dari mobil mendarat setelah spawn di z+0,5 (skrip mengambil maksimum seluruh run; cacat skrip, bukan aset). Bukti tidak ada benturan: z kendaraan di atas lubang = di luar lubang (0,0025 m) pada D1 t2 dan C1 t2.
- D1 t2 spawn seed 0: finis, logika Dika 5 HIT / 2 terhindar, deteksi dekat 0,91 (lubang tampak; agen gagal pada pasangan rapat). C1 t2 spawn seed 0: 22 lubang, 10 HIT / 10 terhindar, tabrakan tembok x −80,8 (bukan lubang). Verifikasi lolos (conf min 0,47 / 0,34), persepsi 100%. Masing-masing 1 episode.
- Diskusi B1/B2: rekomendasi Claude = B2 (1–2 jenis tiruan) sekarang, dibatasi satu malam, B1 ditunda; semua aset dalam SATU package sebelum REG dan #26. Menunggu keputusan Keva.

## 2026-11-22 (Minggu) 17.40 — pelabel kegagalan + analisis skenario (Claude)

- B1/B2 tidak diprioritaskan (keputusan Keva) → usulkan ke dosbing sebagai saran lanjutan.
- Dibuat `12_lingkungan/label_kegagalan.py`, `analisis_skenario.py`, `tests/test_label.py` (5 lulus, Python 3.13 dan 3.10), `INSTRUKSI_LABEL_ANALISIS.md`.
- **Proyeksi kamera tervalidasi pertama kali pada data CARLA asli** (C1 t1 cerah): IoU kotak teratas YOLO vs kotak proyeksi ≥ 0,3 pada 86% frame berlubang 3–15 m; selisih pusat median 1,4 px (x) / 0,1 px (y); kotak YOLO ±1,6× lebih tinggi.
- **Baseline #21–#22 tereproduksi persis** oleh pipeline baru: roda utama 94,4 / 54,6 / 17,0%, episode gagal 2 / 20 / 0. Logika Dika malam 36,1% (vs 36,3% di HASIL_BASELINE; kini dari penghitung env, bukan tiruan).
- Koreksi definisi (Claude): label persepsi per lintasan versi 1 (≥ 3 frame cocok = terlihat) terlalu longgar (A1 malam 0% gagal padahal cocok hanya 4–61% frame). Versi 2: gagal jika cocok < 50% frame jendela; label tambahan `terlambat` (tidak pernah cocok pada ≥ 8 m). Ambang dipilih setelah melihat data uji → hitungan mentah disimpan untuk analisis sensitivitas.
- Hasil uji per kondisi (n = 1, hanya uji alur): persepsi gagal per lintasan A1 71%, A2 86%, A4 86%, A5 100%, E1 71%; C1 t1/C2/C3/C4/D1 0% dengan roda utama 0–71% → pola H2/H3 (persepsi gagal pada A, keputusan gagal pada C/D). C4 Tesla: roda 0% vs logika Dika 71% (logika Dika memakai lebar Microlino).
- Belum (Keva): REG t1–t3 × 30 di build spawn (malam ini), lalu `analisis_skenario.py` → bagian regresi harus SETARA. Belum (Claude): skrip pelatihan ulang DQN ensemble (#26).

## 2026-11-23 (Senin) 18.10 — REG t1–t3 × 30 di build spawn: regresi SETARA untuk cerah dan malam, TIDAK untuk hujan (Keva menjalankan, Claude menganalisis)

Run: `12_lingkungan/log_skenario/*REG_t*` (t1 terpotong di seed 27 lalu dilanjutkan otomatis; 30/30/30, 0 tersangka buta, verifikasi semua episode, hook 0). Analisis: `hasil_analisis/laporan.md` (`analisis_skenario.py`, kini dengan cache label + cache baseline, dijalankan bertahap karena batas waktu perintah).

| | Roda utama REG vs baseline | Logika Dika | Episode gagal |
|---|---|---|---|
| ClearNoon | 94,7 vs 94,4 (selisih [0,0; 0,9]) | 99,5 vs 99,5 | 0 vs 6,7% |
| HardRainNoon | 56,0 vs 54,6 ([−7,5; 10,5]) | 79,6 vs 71,8 ([−1,8; 18,2]) | **40,0 vs 66,7% ([−50; −3,3])** |
| ClearNight | 14,9 vs 17,0 ([−4,9; 0,5]) | 34,9 vs 36,1 | 0 vs 0 |

- **Hujan tidak setara pada episode gagal.** Komposisi berubah: keluar jalan 11 → 1, tabrakan 9 → 11. Di baseline 7 dari 11 keluar jalan mengumpul di x −82 s.d. −84; di REG tidak ada.
- **Deteksi YOLO di hujan turun**: median fraksi langkah berdeteksi 0,552 [0,506–0,577] vs baseline 0,661 [0,620–0,716] (tidak tumpang tindih). Cerah sedikit turun (0,898 vs 0,917), malam sama (0,208 vs 0,206).
- Dua penjelasan bersaing, belum dibedakan: (a) **build** (package spawn 22 Nov vs package 12 Nov) merender hujan berbeda; (b) **runner** baru (cuaca dipasang ulang per episode lewat WeatherParameters baru setelah verifikasi ClearNoon; cleanTest memasang preset sekali saat awal).
- Label per lintasan REG t2: persepsi gagal 84,9%, palsu/frame 40%; REG t3: persepsi gagal 89,3%.
- Belum (Keva): diagnosis 5 ep cleanTest HardRainNoon di build baru (lihat chat 23 Nov). #26 ditunda sampai penyebab hujan diketahui.

## 2026-11-23 (Senin) 18.20 — diagnosis hujan: penyebabnya BUILD, bukan runner (Keva menjalankan, Claude menganalisis)

- cleanTest asli Dika di build spawn, HardRainNoon, seed 0–4 (`10_runner/.../log_runner/20261123_175541_HardRainNoon_EpicSpawnBuild`): fraksi langkah berdeteksi 0,545 / 0,606 (ep pendek, keluar jalan x −266,6) / 0,550 / 0,570 / 0,577.
- Sama dengan runner baru di build yang sama (REG t2 median 0,552) dan berbeda dari cleanTest di build 12 Nov (0,620–0,716). → **Runner baru setara dengan cleanTest; package 22 Nov merender hujan berbeda** sehingga deteksi YOLO turun ±0,1 (cerah ±0,02, malam tidak berubah). Mekanisme belum diketahui.
- Catatan: waktu 183–191 s/ep (faktor real-time 0,79), lebih lambat dari biasanya (±137 s); penyebab belum dicek.
- Usulan (menunggu keputusan Keva): build spawn = build tetap untuk semua data TA; dibekukan (backup + tidak build ulang); baseline hujan untuk TA = REG t2 di build ini; angka hujan HASIL_BASELINE (build 12 Nov) diberi catatan tidak sebanding. Cek render: cocokkan_cuaca ambil di build baru + bandingkan dengan rekaman Dika.

## 2026-11-23 (Senin) 18.55 — perbandingan render hujan build lama vs baru (Keva menjalankan cocokkan_cuaca, Claude menganalisis)

- `11_cuaca/hasil_PaketSpawn/ringkasan_hujan.json`: statistik citra global HardRainNoon build baru = build lama (selisih < 0,5 unit di semua metrik); HardRainNoon tetap paling mirip rekaman Dika (skor 0,41 vs 0,42 lama; peringkat kedua 3,68). Klaim "hujan Dika = HardRainNoon" tetap berlaku di build baru.
- YOLO pada 8 posisi yang sama: cerah identik (conf ±0,02–0,08). Hujan: build lama memberi **kotak palsu "pita bawah"** (seluruh lebar citra, y ±540–640 px, permukaan jalan basah dengan riak hujan dekat kamera) pada 4/8 frame (conf 0,06–0,23; di x −245 menjadi satu-satunya kotak); build baru 0/8. Kotak lubang asli sama di kedua build.
- Di log REG t2 (build baru, 84.252 langkah) kotak pita bawah tetap ada: 24,5% langkah, menjadi kotak teratas pada 17,6% (cerah 0%, malam 0,6%). → Bukan hilang, tetapi lebih jarang di build baru (dugaan: render riak/percikan hujan berbeda); 8 frame statis terlalu sedikit untuk angka build lama.
- Tafsiran (dugaan kuat, n kecil): kotak palsu pita bawah memicu manuver → keluar jalan; build lama lebih sering → deteksi 0,66 vs 0,55 dan keluar jalan 11 vs 1. Ini juga mekanisme kegagalan hujan baseline (HASIL_BASELINE butir 5).
- Usulan tetap: build spawn = build tetap (dibekukan), baseline hujan TA = REG t2. Menunggu persetujuan Keva untuk memperbarui HASIL_BASELINE.md.

## 2026-11-23 (Senin) 19.05 — keputusan: build spawn menjadi build tetap (Keva setuju)

- `HASIL_BASELINE.md` diperbarui (Claude): catatan di atas + bagian baru "Baseline build tetap" (REG t1–t3, regresi, penyebab perbedaan hujan, konsekuensi). Isi lama tidak diubah.
- Baseline hujan TA = REG t2 di build spawn (56,0% [50,7–61,1], episode gagal 12/30).
- Belum (Keva): cadangkan folder `WindowsNoEditor` build spawn; jangan package ulang. Belum (Claude): skrip pelatihan ulang DQN ensemble (#26), menunggu keputusan K dan jumlah seed.

## 2026-11-24 (Selasa) 00.30 — #26 kode pelatihan π_ens ditulis (Claude); belum dijalankan di CARLA

Permintaan Keva: instruksi #26 (DQN ensemble K = 5 × 3 seed). Skrip belum ada, jadi ditulis dulu. Folder baru `13_ensemble/` (lihat README di sana). Kode Dika tidak diubah.

| Pekerjaan | Hasil | Berkas |
|---|---|---|
| Bootstrapped DQN K kepala + opsi randomized prior, buffer bertopeng, simpan `.npz` | Arsitektur tiap kepala = jaringan Dika bercabang setelah fc2 | `13_ensemble/agen_ensemble.py` |
| Reward Dika + 2 perbaikan proposal 2.1.5 (ukuran melintang, tanpa cooldown) | Uji mereproduksi bug Dika (lubang 1,9 m di samping = AVOID; lubang kedua 8 m pada 14,4 km/jam = AVOID) dan versi perbaikan = HIT; kasus biasa identik | `13_ensemble/env_latih.py` |
| Skrip latih satu seed: checkpoint tiap episode, lanjut otomatis, ulang setelah crash, evaluasi seleksi tiap 25 episode (ID0 seed 90000–90004), batas waktu `--jam_maks` | | `13_ensemble/latih_ensemble.py` |
| `jalankan_skenario.py --ensemble` + `--tag_kebijakan` | Q per kepala → `qkepala_*.npy`; folder run berakhiran `ens-<run>`; tanpa opsi perilaku sama | `12_lingkungan/jalankan_skenario.py` |
| Uji | 16 lulus (13_ensemble) + 114 lulus (12_lingkungan, kecuali `test_label.py` yang tidak disalin ke cloud) | `13_ensemble/tests/` |

Temuan saat menulis:
- Epsilon Dika (decay 0,999 per train step, min 0,1) habis dalam ±2.300 langkah = kurang dari 1 episode; replay buffer Dika 10.000 transisi ≈ 3,5 episode dan ikut menyimpan citra 84×84 yang tidak dipakai jaringan. π_ens memakai eksplorasi kepala-acak per episode + buffer 100.000 vector 10-D.
- Ambang HIT Dika memakai `extent_x` (1,0 m, searah jalan) untuk jarak lateral; lubang 2 × 3 m melintang 1,5 m. Ini sumber T6 di kode reward, bukan hanya di penghitung evaluasi.
- Perkiraan waktu: 300 episode latih + 60 episode evaluasi ≈ 12–19 jam per seed (137–190 s/episode). "Semalaman" di TODO #26 tidak realistis per seed; 3 seed ≈ 2–3 hari laptop. Overhead agen 2,8 ms/langkah (CPU cloud).
- Di cloud, torch 2.15 + TF 2.21 crash (LLVM ganda) bila TF diimpor sebelum inferensi YOLO; uji 12_lingkungan yang lama pun gagal di kombinasi itu. Dengan torch 2.6 semua lulus. Laptop (torch 2.4.1 + TF 2.10) tidak terdampak, tetapi env dibuat sebelum model TF untuk berjaga-jaga.

Keputusan/asumsi (perlu Keva setujui): 300 episode (Dika 389); β prior dipilih setelah pilot; backend grid; Gate 2 di ID0 seed 0–29 terhadap π_Dika pada seed yang sama; kriteria non-inferioritas ditetapkan sebelum melihat hasil.

Belum (Keva): commit; pilot 30 episode; kirim folder pilot ke Claude. Belum (Claude): pilih β dari pilot; analisis Gate 2.

- 00.20 (Keva menjalankan pytest 13_ensemble di laptop, Claude memperbaiki): 12 lulus, 4 error di `test_agen.py` (fixture `modul_env`): `WinError 127 cublas64_11.dll` saat torch diimpor SETELAH TensorFlow dalam satu proses (TF 2.10 CUDA 11.2 vs torch cu118 membawa DLL bernama sama). Hanya urutan impor di berkas uji; skrip latih dan runner mengimpor torch dulu, dan kelima uji end-to-end (proses terpisah, urutan produksi) lulus di laptop. Perbaikan: `test_agen.py` mengimpor torch sebelum `agen_ensemble`; `test_latih_palsu.py` membaca output proses anak sebagai UTF-8 (peringatan UnicodeDecodeError cp1252).
- 00.15 (Keva): pytest 13_ensemble di laptop setelah perbaikan: **16 lulus** (TF 2.10/Keras 2, torch cu118). Langkah 1 instruksi #26 selesai. Berikutnya: commit, pilot 30 episode.
- 00.20 (Keva): pytest 12_lingkungan di laptop setelah perubahan `jalankan_skenario.py --ensemble`: **119 lulus** (114 + 5 `test_label.py`), runner lama tidak rusak. 4 peringatan UnicodeDecodeError cp1252 = sebab sama dengan 00.20 di 13_ensemble; `tests/test_e2e_palsu.py` kini membaca output anak sebagai UTF-8 (Claude).

## 2026-11-24 (Selasa) 01.30 — pilot π_ens 30 episode di CARLA (Keva menjalankan, Claude menganalisis) + anggaran diubah ke langkah

- Run `13_ensemble/latih/pilot_b0` (β 0, 30 episode, eval 2 ep tiap 10 episode), 00.26–00.35. **Tanpa crash**: induk, checkpoint, evaluasi, seleksi, penutupan env semua jalan; verifikasi lubang lolos di percobaan pertama di semua episode.
- **Kecepatan: ±22–23 langkah/s** (232 langkah/10 s; 1.880/87 s dengan train step) = faktor real-time ±1,1. Jauh lebih cepat dari perkiraan saya (150 s/episode), dan episode awal pendek: 30 episode = 10.517 langkah saja.
- Perilaku: 29/30 episode keluar jalan setelah 80–1.880 langkah (x akhir −291 s.d. −267, baru 10–35 m dari 270 m); skor eval 0–0,06. **Wajar untuk 10.500 langkah**: kurva reward Dika (`training_checkpoint.json`) median −340 s.d. −370 selama 75 episode pertama, finis pertama di episode 106.
- Kurva Dika juga menunjukkan pelatihannya **tidak stabil**: median episode positif hanya di episode ±251–325, lalu jatuh lagi ke −184…−364 di episode 326–389. `model_best.h5` = satu episode reward 2.299. Ini memperkuat seleksi dari episode evaluasi dan menunjukkan risiko Gate 2: π_ens bisa saja mencapai puncak lalu turun; bobot di setiap titik evaluasi tersimpan.
- Skala Q (dihitung Claude dari buffer pilot, 10.517 state): π_Dika Q median-margin aksi terbaik−kedua 0,64; |Q| di jalan ±15, sampai −170 menjelang keluar jalan. Prior acak (fc 10→128→128→64→3, glorot) memberi sebaran antar kepala 0,077. **β = 30** → sebaran prior ±2,3 ≈ 3–4× margin aksi, ±15% |Q|. Dipilih dari skala, tidak dituning.
- **Perubahan kode (Claude):** anggaran per seed = **350.000 langkah** (= train step π_Dika 349.810), bukan 300 episode; evaluasi seleksi tiap 25.000 langkah (+ di akhir); ε 0,1 → 0,02 linear dalam 100.000 langkah lalu tetap 0,02 (versi lama: 0 setelah 30 episode = ±10.000 langkah, terlalu cepat). Alasan: dengan episode berpanjang 80–2.900 langkah, "300 episode" = jumlah pengalaman berbeda antar seed dan tidak sebanding dengan π_Dika. 17 uji lulus (cloud), termasuk uji baru anggaran langkah.
- **Koreksi perkiraan waktu saya (23 Nov):** bukan 12–19 jam per seed. 350.000 langkah / 22 langkah/s ≈ 4,4 jam + evaluasi (maks ±2,5 jam bila semua episode evaluasi finis) ≈ **5–7 jam per seed**. Satu seed = satu malam; 3 seed = 3 malam.
- `pilot_b0` tidak dipakai untuk analisis (konfigurasi lama).

## 2026-11-24 (Selasa) 02.20 — π_Dika di ID0 seed 0–29 (Langkah 4 #26; Keva menjalankan, Claude menganalisis)

- Run `12_lingkungan/log_skenario/20261124_011514_ID0_t1_konstan_grid_Epic`: 30/30, `hook_tidak_cocok` 0, verifikasi lubang lolos percobaan pertama di semua episode, kamera_telat 0. 108 s/episode (faktor real-time 1,29). Folder kosong `..._011335_...` (start yang dibatalkan, tanpa CSV) dipindah ke `_kosong_20261124_011335_ID0_t1_konstan_grid_Epic`.
- `analisis_skenario.py --pola "2026*ID0*" --tanpa_baseline --out hasil_analisis/ID0_pi_dika`:

| π_Dika, build tetap | Roda (utama) | Logika Dika | Episode gagal | Persepsi gagal / lintasan |
|---|---|---|---|---|
| REG t1 (19 lubang tata letak Dika, ClearNoon) | 94,7 | 99,5 | 0 | — |
| **ID0 (subset acak 5–13 dari 19 posisi yang sama, ClearNoon/CloudyNoon)** | **57,6 [52,0–62,9]** | **74,6 [70,1–78,9]** | **20,0 [6,7–36,7]** | 3,0 [1,2–5,0] |

- **Temuan: π_Dika tidak menggeneralisasi ke kombinasi lain dari posisi lubang yang SAMA.** Roda turun 94,7 → 57,6 padahal posisi, kamera, YOLO, kecepatan, dan offset sama; persepsi hanya gagal pada 3% lintasan → kegagalan di keputusan, bukan persepsi. Bukan efek cuaca: logika Dika ClearNoon 75,4% (16 ep) vs CloudyNoon 74,5% (14 ep). Tafsiran (dugaan): agen Dika belajar urutan zig-zag tata letak latihnya (19 lubang selalu sama, 389 episode), bukan aturan umum "hindari lubang yang terdeteksi". Ini mendukung H3/motivasi monitor keputusan, dan menjadi angka acuan Gate 2 (bukan 94,7).
- 6 episode gagal semuanya `static.wall` di x −29,3 s.d. −30,5, SETELAH lubang terakhir (slot x −34,9, lajur kiri y 247,2): agen membelok ke kanan dengan yaw 23–32° lalu menabrak struktur dekat garis finis (x −27). Lubang sudah terlewati sehingga metrik lubang tidak terpengaruh. Kegagalan ini sah (manuver terlalu tajam di dekat struktur), tetapi `episode_gagal` di ID0 sebagian besar mencerminkan ujung peta; laporkan dengan catatan ini untuk π_Dika dan π_ens.

## 2026-11-24 (Selasa) 20.50 — cek hasil latih π_ens seed 0 (Keva menjalankan 02.31–08.30, Claude menganalisis)

- Run `13_ensemble/latih/seed0_K5_b30` (β 30, 350.000 langkah): **SELESAI, teknis benar.** 313 episode / 351.843 langkah, 14 titik evaluasi; satu crash proses anak 03.20 (kode 1, setelah episode 87), induk mengulang dan melanjutkan dari checkpoint; episode.csv 313 baris tanpa duplikat, eval.csv 70 baris (14 × 5). Konfigurasi sesuai instruksi. Reset `pothole_tracking`/penghitung per episode dicek: benar.
- **Hasil belajar lemah.** Episode latih finis hanya 1–3 per 25 episode sepanjang pelatihan (mayoritas keluar jalan/tabrakan); avoid/(avoid+hit) 0,16–0,44, tidak membaik setelah ±75.000 langkah. Evaluasi seleksi (5 ep, seed 90000–90004, aturan HIT diperbaiki): terbaik skor 0,327 di episode 117 (100.381 langkah, finis 3/5), lalu berfluktuasi 0–0,29. `cv_aksi_median` naik 0,3 → 1,3–1,7 di akhir (kepala makin berbeda, |Q| ±7–11).
- **Pembanding setara (Claude):** log π_Dika ID0 seed 0–29 dinilai ulang dengan aturan HIT yang sama dengan reward π_ens (bodi + ukuran melintang, dari pose per langkah): **avoid/lubang 0,491** (135 avoid, 140 hit, 275 lubang). π_ens terbaik 0,327 (5 ep, seed lain). Skor 0,75 di laporan π_Dika memakai logika Dika (lebih longgar), jadi tidak sebanding dengan skor eval π_ens.
- Kesimpulan sementara: konfigurasi sekarang kemungkinan besar TIDAK lolos Gate 2; seed 1–2 ditunda sampai penyebab diketahui. Satu seed belum bisa memisahkan "seed sial" dari "konfigurasi buruk"; kurva Dika juga tidak stabil.
- Berikutnya (Keva, 1 malam): `jalankan_skenario.py --ensemble` untuk bobot episode 117 dan 291 pada ID0 seed 0–29 dengan `--tag_kebijakan` berbeda → metrik roda resmi + log per langkah untuk diagnosis. Catatan: tanpa `--tag_kebijakan` kedua bobot memakai nama folder yang sama (`ens-seed0-K5-b30`) dan run kedua akan melewati semua seed.

## 2026-11-24 (Selasa) 21.15 — bug verifikasi lubang: mobil episode sebelumnya menutupi lubang (Claude)

- Gejala (Keva, run ID0 `--ensemble bobot_ep0117`): episode 4 (seed 3) berhenti dengan `RuntimeError: Lubang tetap tak tampak setelah 3 percobaan: ['ph_0017']`.
- Penyebab (terbukti dari log): episode 3 (seed 2) berakhir `static.wall` di x −48,94, y 250,83, tepat di atas ph_0017 (x −47,0, y 250,3). `siapkan_episode()` memverifikasi lubang SEBELUM `reset()`, padahal kendaraan episode sebelumnya baru dihapus di `reset()`. Mobil yang menabrak itu menutupi ph_0017 dari kamera verifikasi; mengulang toggle tidak menolong. Lubangnya sendiri tampak.
- Crash proses anak pelatihan seed 0 pukul 03.20 hampir pasti sebab yang sama: episode 87 berakhir tabrakan di x −73,19, dan tata letak episode 88 (seed 100087) berisi ph_0015 di x −70,7, y 250,6. Induk memulai proses baru (aktor lama terhapus saat env ditutup) dan episode 88 berjalan normal. Data seed 0 tidak terpengaruh.
- π_Dika ID0 tidak kena karena keenam tabrakannya di x ≈ −30, setelah semua lubang (kamera verifikasi selalu di belakang lubang).
- Perbaikan: `env_skenario.siapkan_episode()` memanggil `self._cleanup()` di awal (hapus kendaraan + sensor episode sebelumnya sebelum verifikasi). Berlaku juga untuk `latih_ensemble.py`. Uji: 12 lulus (`12_lingkungan/tests/test_e2e_palsu.py`) + 6 lulus (`13_ensemble/tests/test_latih_palsu.py`).
- Catatan sampingan: tabrakan `static.wall` di x −48,9 dengan y 250,83 (yaw 19,9°) berarti ada struktur sekitar y ≈ 252 di ruas itu, di dalam batas ROAD_Y_MAX Dika (252,55). Belum dicek visual.

## 2026-11-25 (Rabu) 04.30 — evaluasi π_ens seed 0 (β 30) di ID0 seed 0–29 + konfigurasi baru (Keva menjalankan, Claude menganalisis)

Run: `log_skenario/*ens-seed0-ep117` (dua folder: 3 episode sebelum bug verifikasi + 27 episode sesudah perbaikan) dan `*ens-seed0-ep291`; masing-masing 30 seed, hook 0, verifikasi lolos percobaan pertama. Analisis: `hasil_analisis/ID0_seed0_cek/`.

| ID0 seed 0–29 | Roda (utama) | Logika Dika | Episode gagal | Persepsi gagal / lintasan | Selisih roda berpasangan vs π_Dika | Menang/seri/kalah |
|---|---|---|---|---|---|---|
| π_Dika | 57,6 [52,0–62,9] | 74,6 | 20,0 | 3,0 | — | — |
| π_ens seed 0, ep 117 (pilihan seleksi) | 47,5 [43,2–51,9] | 56,3 | 30,0 | 9,6 | **−10,1 pp [−15,7; −3,9]** | 4/5/21 |
| π_ens seed 0, ep 291 | 36,2 [27,8–44,8] | 36,9 | 50,0 | 11,5 | −21,4 pp [−30,4; −12,3] | 4/3/23 |

- Seleksi dari evaluasi bekerja (ep 117 > ep 291, sesuai skor eval 5 ep), tetapi π_ens tetap lebih buruk dari π_Dika; dengan margin usulan −5 pp, Gate 2 GAGAL.
- Perilaku: π_ens ep 117 hanya 63% aksi lurus (π_Dika 81%) dan berganti aksi 24,7 kali per 100 langkah (π_Dika 13,3) = meliuk-liuk. Ep 291 condong ke lajur kiri (median y 246,6) dan 15/30 keluar jalan di kiri.
- **Penyebab utama yang terukur: β = 30 terlalu besar (keputusan Claude 24 Nov).** Pada 17.599 state ep 117 (6 episode log): margin aksi rata-rata-Q median **0,19**, sedangkan sumbangan prior (dirata-rata 5 kepala) membedakan aksi sebesar median **0,94**. Prior belum terserap oleh jaringan online setelah 350.000 langkah, sehingga argmax rata-rata Q banyak ditentukan derau prior → meliuk. (Membuang prior dari bobot terlatih tidak sah sebagai kontrafaktual, karena online dilatih bersama prior; angka "aksi berubah 32,7%" hanya ilustrasi.) Asumsi saya 24 Nov keliru: skala yang relevan adalah margin aksi (0,64 pada π_Dika), bukan |Q|.
- Ketidakstabilan: skor eval puncak di ±100.000 langkah lalu turun (sama dengan pola Dika).

Konfigurasi baru (Claude, berlaku untuk ketiga seed; seed 0 dilatih ulang):
1. **β = 3** (sebaran prior per kepala ±0,23, di bawah margin aksi 0,64; masih memberi keragaman di luar data).
2. **Target Double DQN** per kepala (aksi dari online+prior, nilai dari target+prior) untuk mengurangi overestimasi.
3. **Clip norma gradien global 10** (reward ±300/+800 memberi galat TD besar).
4. **Evaluasi seleksi 10 episode tiap 50.000 langkah** (seed 90000–90009; dulu 5 ep tiap 25.000 → terlalu bising untuk memilih).
Folder baru otomatis `seed<s>_K5_b3_ddqn`. Uji: 18 lulus di cloud (+1 uji target Double DQN). Belum dijalankan di CARLA.
Run lama `seed0_K5_b30` disimpan sebagai bukti (konfigurasi gagal), tidak dipakai Gate 2.

## 2026-11-25 (Rabu) 19.15 — cek pelatihan ulang π_ens seed 0 (β 3 + Double DQN + clip; Keva menjalankan, Claude menganalisis)

- Run `13_ensemble/latih/seed0_K5_b3_ddqn`: SELESAI 393 episode / 350.843 langkah (10.24–18.57, dilanjutkan 3 kali dari checkpoint, tanpa kegagalan tercatat). 393 baris tanpa duplikat. Evaluasi seleksi 10 ep (seed 90000–90009, aturan HIT diperbaiki): 0,067 → 0,011 → 0,191 → 0,067 → 0,315 → **0,348 (ep 351, 300.340 langkah; finis 5/10)** → 0,247.
- **Gagal dengan cara yang berbeda dari β 30:** agen hampir selalu lurus (97% aksi lurus di evaluasi; β 30: 64%), lima kali menabrak di tengah ruas (x −64 s.d. −143) pada evaluasi ep 351, dan ensemble runtuh: `cv_aksi_median` 0,03 (β 30: 0,34) → kepala hampir identik, sehingga tidak ada sinyal ketidakpastian untuk monitor keputusan (#30).
- Pembanding geometri (Claude, aturan HIT diperbaiki, mobil lurus dari titik awal yang sama, dianggap selalu finis): **mobil lurus 0,427** pada seed eval 90000–90009 dan **0,469** pada ID0 seed 0–29. π_Dika di ID0 seed 0–29 = 0,491 → **π_Dika hanya ±2 poin di atas mobil lurus** pada tata letak acak. π_ens baru 0,348 < mobil lurus (karena tabrakan).
- Kesimpulan: dua konfigurasi π_ens gagal mencapai π_Dika dalam 350.000 langkah; yang satu meliuk (prior terlalu besar), yang lain lurus dengan kepala runtuh (prior terlalu kecil). Seed 1–2 TIDAK dijalankan. Keputusan arah diserahkan ke Keva + dosbing (lihat usulan di chat 25 Nov): (a) π_Dika sebagai perencana + ensemble Q yang dilatih offline dari log π_Dika (policy evaluation bootstrapped) sebagai sumber ketidakpastian; (b) satu konfigurasi lagi (risiko jadwal); (c) pakai π_ens yang ada apa adanya.
- Opsional untuk catatan Bab IV: evaluasi `seed0_K5_b3_ddqn/bobot/bobot_terbaik.npz` di ID0 seed 0–29 (±1 jam, `--tag_kebijakan ens-seed0-ddqn`).
- 19.20 (Claude): 15 folder uji per kondisi 22 Nov pagi (06.52–07.59, build lama 12 Nov, seed 0) dipindah ke `12_lingkungan/log_skenario/_build_lama_12nov_uji_per_kondisi/`. Alasan: `jalankan_matriks.py` menghitung seed 0 itu sebagai "sudah", padahal datanya dari build lain dan tidak boleh dicampur dengan build ditetapkan. Matriks bawaan kini: 720 episode tersisa (REG t1–t3 dan ID0 sudah lengkap di build ditetapkan).
- Rencana malam 25 Nov (disepakati di chat): mulai matriks data monitor #28 dengan π_Dika. Data ini terpakai di semua pilihan arah #26 (perencana, pembanding, dan monitor persepsi yang tidak bergantung perencana).

## 2026-11-25 (Rabu) 22.30 — evaluasi π_ens seed 0 baru (β 3 + DDQN, ep 351) di ID0 seed 0–29 (Keva menjalankan, Claude menganalisis)

Run `log_skenario/20261125_211729_ID0_t1_konstan_grid_Epic_ens-seed0-ddqn`: 30 seed, hook 0, verifikasi lolos semua.

| ID0 seed 0–29 | Roda | Logika Dika | Episode gagal | Akhir |
|---|---|---|---|---|
| π_Dika | 57,6 | 74,6 | 20,0 | finis 24, tabrakan 6 (semua x ≈ −30, setelah lubang terakhir) |
| π_ens β 30 ep 117 | 47,5 | 56,3 | 30,0 | finis 21, tabrakan 9 |
| **π_ens β 3 + DDQN ep 351** | **29,9 [24,7–35,0]** | 34,2 | **63,3** | finis 11, tabrakan 18, keluar jalan 1 |

- **Ke-18 tabrakan sama polanya:** `static.wall` di tengah ruas (x −47 s.d. −153), pusat mobil di y 251,1–252,5, dan 40 langkah terakhir SEMUANYA aksi lurus. Mobil membawa sisa yaw dari belokan sebelumnya, lalu lurus terus dan hanyut ke kanan sampai menabrak dinding di sisi kanan jalan.
- Dua penyebab yang tampak (dugaan kuat, belum dicek visual di editor):
  1. **Batas kanan jalan efektif lebih sempit dari `ROAD_Y_MAX` Dika (252,55).** Dinding tersentuh saat pusat mobil baru di y ±251,1 (sisi kanan ±251,85) pada beberapa ruas; batas keluar jalan Dika tidak pernah terpicu sebelum menabrak. Ruang sisa di lajur spawn (y 250,5) hanya ±0,6 m.
  2. **State 10-D tidak berisi yaw/heading.** `steer_n` = perintah setir saat ini (0 saat lurus) dan `pos_n` = posisi lateral; agen tidak bisa melihat bahwa ia sedang hanyut sampai posisi lateral sudah berubah. Kebijakan "hampir selalu lurus" tidak pernah mengoreksi.
- π_Dika jarang kena karena tidak terlalu lurus (81% aksi lurus) dan sering di lajur kiri.
- Implikasi untuk keputusan #26: masalah π_ens bukan hanya hiperparameter; lingkungan (batas jalan) dan state (tanpa heading) ikut berperan. Memperbaikinya berarti mengubah definisi state/batas jalan Dika → pembanding dengan π_Dika tidak lagi setara. Ini memperkuat opsi (a) π_Dika sebagai perencana + ensemble Q offline.
- Posisi lateral (sampel tiap 10 langkah): π_Dika y median 249,59, p99 250,95, maks 251,50 (tidak pernah sampai dinding); π_ens DDQN median 250,68, p90 251,89, maks 252,46.

## 2026-11-26 (Kamis) 18.10 — cek kualitas matriks #28 sejauh ini (Keva menjalankan sejak 25 Nov 22.21, Claude memeriksa)

- 15 kondisi selesai (A1 t1–t3, A2 t1–t3, A3 t1–t3, A1/A2/A3/A5 t2 transisi, A4 t2, A5 t2) + A6 t2 berjalan (22/30). Setiap kondisi: 30 seed (0–29) tanpa duplikat, berkas langkah dan NPZ lengkap, verifikasi lubang lolos percobaan pertama di semua episode, `kamera_telat` 0. `jalankan_matriks.log`: tidak ada kegagalan atau percobaan ulang.
- `hook_tidak_cocok`: hanya A3 t2 seed 18, 1 dari 2.816 langkah (diabaikan).
- `cek_kualitas_run.py` (tersangka buta): A5 t2 konstan 20/30 dan A2 t3 2/30 (seed 9, 16). Bukan bug toggle: verifikasi (ClearNoon, tanpa korupsi) lolos di semua episode itu, dan pola A5 sama dengan temuan 22 Nov (blur + tetes air menurunkan deteksi dekat). Ini efek kondisi yang memang diukur.
- Tabrakan di tengah ruas: A4 t2 10/30, A6 t2 8/22, A2 t3 5/30, berkumpul di x ≈ −57 dan −75 (dan −38 s.d. −61 di A2 t3). Pola BERBEDA dari π_ens DDQN: di sini π_Dika berbelok tajam (yaw 30–59°) lalu sudut depan-kanan menyentuh dinding di sekitar y ≈ 252. Dugaan: deteksi palsu/terganggu → manuver menghindar agresif → menabrak. Kegagalan keputusan yang dipicu gangguan persepsi = data yang sah dan berguna untuk monitor. Dinding di y ≈ 252 (di dalam ROAD_Y_MAX 252,55) terkonfirmasi lagi di dua titik x tetap.
- Waktu per episode: A5 konstan 308–435 s (korupsi citra di CPU), A6 197–273 s, lainnya 98–155 s. Sisa 248 episode (C1–C4, D1, E1, E2, sisa A6); perkiraan selesai 27 Nov ±03.00–05.00.

## 2026-11-27 (Jumat) 01.35 — matriks #28 SELESAI (π_Dika, build ditetapkan; Keva menjalankan 25 Nov 22.21–27 Nov 00.41, Claude memeriksa)

- `jalankan_matriks.py --cek`: sisa 0. Log matriks tanpa kegagalan/percobaan ulang. Semua 28 kondisi bawaan: 30 seed (0–29), tanpa duplikat, berkas langkah + NPZ lengkap, verifikasi lubang lolos percobaan pertama di semua episode; `hook_tidak_cocok` total 1 langkah (A3 t2 seed 18).
- Kondisi baru sejak 26 Nov 18.10: A6 t2 (finis 15, tabrakan 15; tengah ruas di x −57/−76 seperti A4), C1 t1 (finis 30), C2 t1 (tabrakan 10, keluar jalan 20), C2 t3 (keluar jalan 30), C3 t2 (finis 24), C4 t3 (Tesla; finis 15, tabrakan 15 tersebar x −36…−75), D1 t1 (finis 22, tabrakan 8 dekat finis), E1 t1 (finis 27), E2 t1 (keluar jalan 23, tabrakan 7).
- C2/E2 (kecepatan tinggi) gagal sangat awal tetapi SAH: hampir semua episode mencapai lubang pertama (C2 t1 30/30, C2 t3 26/30, E2 29/30), agen berbelok (35–45% langkah) lalu melebar dan keluar di kanan (y 252,4–252,5 = ROAD_Y_MAX). Sesuai prediksi T12 (reaksi 6–8 m terlalu terlambat pada kecepatan tinggi). Kecepatan terukur di bawah target karena belok: C2 t1 16,6 km/jam (target 20), C2 t3 19,8 (target 30), E2 16,4 → laporkan kecepatan terukur. Akibatnya jumlah lintasan lubang per episode di C2 t3 kecil (x akhir median −270).
- Belum: `analisis_skenario.py` untuk seluruh matriks (label per lintasan + tabel per kondisi); keputusan arah #26 bersama dosbing; commit.

## 2026-11-27 (Jumat) 02.00 — analisis seluruh matriks #28 (Claude)

`analisis_skenario.py --pola "2026*" --tanpa_baseline --out hasil_analisis/matriks_28` (4 tahap karena batas waktu perintah; label per episode di-cache di folder run). 932 episode berlabel. Laporan: `12_lingkungan/hasil_analisis/matriks_28/laporan.md` + `ringkasan_kondisi.csv` (kolom `label` membedakan π_Dika dan π_ens; tabel di laporan.md belum menampilkan label, jadi 4 baris ID0 = π_Dika, π_ens DDQN, π_ens β30 ep117, π_ens β30 ep291).

Pola utama (π_Dika, roda / persepsi gagal per lintasan / episode gagal):
- **Kegagalan persepsi (A, E1):** A1 malam t1–t3 roda 12–14%, persepsi gagal 75–78%; A3 kabut t2–t3 persepsi gagal 98–100% (roda 30–37%); A5 blur+tetes air 100% (roda 21,8%); E1 91,6% (roda 20,0%). Episode gagal rendah (0–10%): agen buta lalu lurus menabrak lubang, bukan tabrakan.
- **Kegagalan keputusan (C, D):** persepsi gagal hanya 2,5–8%, tetapi C2 t1/t3 roda 19,5/10,0% dengan episode gagal 100% (keluar jalan); C4 Tesla roda 5,4%, episode gagal 50%; D1 roda 59,1%, episode gagal 26,7%. C3 58,4% ≈ ID0 57,6%.
- **Campuran:** A4 t2 persepsi gagal 74%, episode gagal 46,7%; A6 t2 persepsi gagal hanya 5,0% tetapi episode gagal 50% dan palsu/frame 14,6% → deteksi palsu memicu manuver ke dinding. A2 hujan: palsu/frame 18% (t1) dan 36% (t3).
- Acuan ID: ID0 π_Dika roda 57,6%, persepsi gagal 3,0%, palsu 9,1%/frame; REG t1 (tata letak Dika) roda 94,7%.
- Mode transisi memberi roda lebih tinggi dari konstan (bagian awal episode nominal), sesuai rancangan.
- Pola ini mendukung taksonomi H2: kondisi A gagal di persepsi, kondisi C/D gagal di keputusan dengan persepsi utuh, A4/A6 gabungan.
- Belum: monitor persepsi #29 (bisa dimulai sekarang, tidak bergantung keputusan #26); cek jumlah data terhadap sasaran S1.

## 2026-12-14 (Senin) 14.20 — hasil Bimbingan 2 (10 Des, Pak Yul) dicatat + status (Claude mencatat dari laporan Keva)

Keputusan Bimbingan 2:
1. **Gate 1 diterima** dengan kriteria revisi (baseline ≥ 30 episode + CI 95%, setiap selisih dengan angka Dika punya penyebab). → #23 selesai.
2. **Metrik utama disetujui:** kontak roda + tingkat episode gagal; logika Dika hanya pembanding.
3. Malam (Epic vs Editor "Scalability: High"): **jawaban belum tercatat**, perlu dikonfirmasi Keva.
4. **Arah #26 + Gate 2: opsi A.** π_Dika tetap perencana; ensemble Q (5 kepala) dilatih offline dari log matriks #28 (bootstrapped policy evaluation, CPU). Gate 2 didefinisikan ulang sebagai uji keragaman + kalibrasi ensemble; kriteria angka harus ditetapkan sebelum pelatihan.
5. **Label persepsi diterima:** gagal bila lubang cocok dengan kotak YOLO di < 50% frame, + analisis sensitivitas ambang.
6. **Permintaan baru dosbing:** untuk setiap kondisi ID dan OD, tunjukkan minimal 1 episode per skenario (video/visual) agar beda antar kondisi dan hasil kerja tampak. → butir baru #45.

Status per 14 Des: tidak ada pekerjaan teknis sejak 27 Nov (minggu UAS). Gate 2 lama (6 Des) terlewat; Bab II (#33) belum dimulai. TODO_TA.csv diperbarui (#5, #23, #25–#29, #33, #45 baru).
Rencana minggu ini (job yang bisa ditinggal): video #45 (CARLA, malam) → #29 offline dari #28 (CPU) → kriteria Gate 2 + latih ensemble Q offline (CPU, malam) → #30; draf Bab II paralel. Masih terbuka: pesan ke Kak Dika (#3).

## 2026-12-14 (Senin) 15.40 — #29 monitor persepsi offline pertama + #26 opsi A ensemble Q offline dilatih (Claude, di laptop Keva, CPU prioritas rendah)

**#29** `14_monitor_persepsi/monitor_persepsi.py` (baru). Data: semua folder π_Dika grid #28 (28 kondisi, REG t1 digabung dari 2 folder 22–23 Nov), 825 episode, 8.142 lintasan lubang berlabel (49,4% gagal persepsi). Acuan Mahalanobis = fitur neck ID0 seed 0–14 (tidak dipakai untuk evaluasi). Hasil: `14_monitor_persepsi/hasil/laporan.md`, `auroc.json`, `per_lintasan.csv`.

| Skor | AUROC-kegagalan per lintasan [CI 95%] | dalam kondisi | FPR@95 |
|---|---|---|---|
| JointEnergy citra | 0,932 [0,923–0,941] | 0,909 | 0,346 |
| JointEnergy kotak teratas | 0,949 [0,942–0,956] | 0,919 | 0,279 |
| Mahalanobis neck | 0,884 [0,868–0,898] | 0,728 | 0,257 |
| MSP (pembanding) | 0,958 [0,952–0,965] | 0,930 | 0,225 |
| MaxLogit | 0,957 [0,949–0,965] | 0,936 | 0,228 |

Temuan dan peringatan:
- **MSP ≥ JointEnergy.** Usulan TA (JE lebih baik dari MSP) tidak didukung pada label ini.
- **Label melingkar untuk skor berbasis logit:** gagal_persepsi didefinisikan dari kotak YOLO teratas, dan MSP/JE dihitung dari logit YOLO yang sama → AUROC tinggi sebagian karena konstruksi. Perlu label yang tidak berasal dari detektor (mis. kontak roda / kontak_H) atau jendela sebelum lubang tampak.
- **Mahalanobis = detektor kondisi:** AUROC-OOD per frame ±1,00 untuk hampir semua kondisi cuaca/korupsi (logit hanya 0,45–0,81), tetapi dalam kondisi hanya 0,728 untuk kegagalan. Dua jenis skor saling melengkapi (OOD vs "apakah lubang terlihat").
- C1–C4, D1: semua skor persepsi ≈ 0,3–0,55 → sesuai taksonomi H2 (kegagalan di keputusan, bukan persepsi).
- Belum: pembanding kecerahan (citra tidak disimpan di #28); sensitivitas ambang label.

**#26 opsi A** `13_ensemble/offline/ensemble_q_offline.py` (baru, numpy murni). FQE π_Dika, K = 5 kepala (arsitektur 128-128-64 seperti Dika), bootstrap Bernoulli 0,5 + randomized prior β = 1, γ = 0,99, reward/100. LATIH = ID0 seed 0–14 + REG t1 (45 episode), 150.000 langkah gradien per kepala; rugi TD 0,10 → 0,004–0,006. Skor U per langkah untuk 795 episode sudah dihitung (`hasil/U_*.npy`). **Uji Gate 2 sengaja belum dijalankan:** kriteria di `KRITERIA_GATE2.json` masih usulan dan harus disetujui Keva lebih dulu.

## 2026-12-14 (Senin) 15.45 — Gate 2 (opsi A) TIDAK LULUS dengan kriteria yang dikunci (Keva setuju kriteria 15.40 sebelum hasil dibuka; Claude menjalankan)

`13_ensemble/offline/hasil/gate2.json`. Kriteria: `KRITERIA_GATE2.json` (ditetapkan 2026-12-14).
- G2.1 fit: Spearman(Q, return MC) di ID0 seed 15–29 = **0,018** (min 0,6) → gagal.
- G2.2 tidak runtuh: U median relatif 0,53 (min 0,01) → lulus.
- G2.3 kalibrasi: Spearman(U, |Q−G|) = **0,002** (min 0,2) → gagal.
- G2.4 peka OOD keputusan: AUROC(U) ID0 vs C1–C4/D1/E2 = **0,551** (min 0,6) → gagal. Per kondisi: C2 t1 0,88, C2 t3 0,86, E2 0,87 (kecepatan di luar data latih), lainnya 0,38–0,58.
- Diagnosis (Claude): bukan bug latih. Q konsisten-Bellman (Spearman Q vs r+γQ' 0,92–0,98) tetapi tidak mengikuti return MC bahkan di data LATIH (ID0 −0,07…0,08; REG t1 0,39–0,45). Return π_Dika ditentukan oleh hit/avoid lubang (±180/+45) dalam horizon γ=0,99 (±100 langkah = 5 s), sebagian besar lubang itu belum tampak di state 10-D → nilai tidak teridentifikasi dari state. Akar yang sama dengan kegagalan π_ens (state tanpa heading/kemajuan).
- Kriteria TIDAK diubah setelah hasil dibuka. Keputusan arah berikutnya ke Keva.

## 2026-12-14 (Senin) 15.50 — keputusan arah setelah Gate 2 gagal: opsi B (Keva)

Monitor keputusan tanpa ensemble: energi-Q + margin-Q π_Dika. Ensemble (π_ens online 2 konfigurasi + ensemble Q offline) dilaporkan di Bab IV sebagai percobaan gagal beserta penyebab struktural (state 10-D tidak memuat heading/kemajuan; return tidak teridentifikasi). #27 Gate 2 ditutup sebagai "gagal, beralih ke opsi B". #30 dimulai 14 Des.

## 2026-12-14 (Senin) 15.55 — #30 monitor keputusan opsi B, hasil pertama (Claude)

`15_monitor_keputusan/monitor_keputusan.py` (baru). 840 episode #28 (semua kondisi termasuk ID0 0–29), 1 dari 5 langkah, CI bootstrap per episode. Hasil: `15_monitor_keputusan/hasil/laporan.md`, `auroc.json`.

| Skor | AUROC kontak_H (2 s) gabungan | kelompok keputusan (C, D, E2) | gagal_H (tabrakan/keluar jalan 2 s) gabungan | keputusan |
|---|---|---|---|---|
| energi-Q | 0,678 [0,671–0,687] | 0,742 | 0,485 | 0,503 |
| margin-Q | 0,491 | 0,439 | 0,366 | 0,333 |
| max-Q (pembanding) | 0,675 | 0,742 | 0,475 | 0,492 |
| U ensemble (gagal Gate 2, hanya pembanding) | 0,616 | 0,624 | 0,642 | 0,727 |

- Energi-Q ≈ max-Q: energi tidak menambah informasi di atas nilai Q terbesar.
- Margin-Q tidak berguna untuk kontak (±0,49) dan TERBALIK untuk tabrakan (0,33–0,37): sebelum menabrak, agen justru sangat yakin ("confident but wrong"). Temuan, bukan skor yang dibalik pasca-hoc.
- Tidak ada skor keputusan yang mencapai 0,85. Terbaik 0,74–0,77 (kontak di kelompok keputusan/nominal).
- U ensemble yang gagal Gate 2 tetap memberi 0,727 untuk tabrakan di kelompok keputusan (efek kecepatan C2/E2). Eksploratif saja; kriteria Gate 2 tetap berlaku.

- 15 Des 11.01: #3 (pesan ke Kak Dika dan Retta) ditutup oleh Keva karena tidak relevan lagi.

## 2026-12-15 (Selasa) 11.10 — #30 kepala risiko, hasil pertama (Claude, CPU di laptop Keva)

`15_monitor_keputusan/kepala_risiko.py` (baru): MLP numpy (fitur → 64 ReLU → 1), π_Dika tidak diubah. Fitur: state agen tanpa collision_n, Q + margin-Q, n_det/conf_top, odometri yang tidak dilihat agen (y, yaw, v, steer, dy/dt, dyaw/dt, perubahan y/yaw 0,5 s). Tanpa cuaca/kode skenario/posisi x. Label: kontak_H (2 s) dan gagal_H (0,5–2 s sebelum tabrakan/keluar jalan). Uji: seed 15–29 semua kondisi (420 episode). Hasil: `15_monitor_keputusan/hasil_risiko/laporan.md`.

| Evaluasi | kontak_H AUROC | gagal_H AUROC |
|---|---|---|
| E1 latih seed 0–11 semua kondisi | 0,882 [0,873–0,890] | 0,983 [0,977–0,989] |
| E2 latih hanya nominal (ID0 + REG t1) | 0,813 [0,801–0,827] | tidak sah (positif terlalu sedikit; 0,11) |
| E3 kelompok persepsi tidak dilatih | 0,867 | 0,966 |
| E3 kelompok keputusan (C, D, E2) tidak dilatih | **0,739** | **0,613** |
| Pembanding energi-Q / max-Q | 0,680 / 0,677 | 0,470 / 0,462 |

- Kepala risiko jauh lebih baik dari energi-Q (+0,13–0,20 untuk kontak; tabrakan dari ±0,47 menjadi 0,96–0,98 bila jenis kegagalan serupa pernah dilihat).
- **Batas utama:** generalisasi ke kondisi keputusan yang tidak pernah dilatih (kecepatan tinggi, kendaraan lain, lubang rapat) lemah: 0,74 / 0,61.
- Pemeriksaan bocoran: collision_n (s9) awalnya ikut fitur dan menaikkan E3-keputusan gagal_H ke 0,90–0,95 → dibuang karena menandakan tabrakan yang sudah terjadi. 0,5 s terakhir sebelum gagal juga dibuang (terlalu terlambat untuk MRM).
- Fitur odometri (laju yaw, kecepatan lateral) = jenis sinyal IMU → relevan dengan saran Pak Yul soal sensor tambahan.

## 2026-12-15 (Selasa) 11.20 — kepala risiko: pembanding aturan, ablasi fitur, ambang (Claude)

`python kepala_risiko.py analisis` → `15_monitor_keputusan/hasil_risiko/analisis.md` / `.json`. Uji seed 15–29. Perbaikan: AUROC kini memakai peringkat rata-rata untuk nilai kembar (berlaku di kepala_risiko, monitor_keputusan, ensemble_q_offline; hasil lama tidak berubah, aturan dengan banyak nilai kembar berubah sedikit).

| AUROC | kontak_H E1 | gagal_H E1 | kontak_H E3-keputusan | gagal_H E3-keputusan |
|---|---|---|---|---|
| Aturan: simpangan arah (heading) | 0,667 | 0,914 | 0,643 | **0,851** |
| Aturan: laju yaw | 0,671 | 0,663 | 0,705 | 0,792 |
| Aturan: waktu ke tepi (TTE) | 0,538 | 0,712 | 0,535 | 0,642 |
| **Linear di atas 6 besaran fisik** | 0,785 | 0,964 | **0,780** | **0,877** |
| MLP agen saja (state + Q) | 0,850 | 0,840 | 0,724 | 0,232 |
| MLP odometri saja | 0,838 | 0,985 | 0,721 | 0,461 |
| MLP semua tanpa Q | 0,880 | 0,981 | 0,729 | 0,781 |
| MLP semua | **0,882** | **0,983** | 0,739 | 0,613 |

Kesimpulan:
- **Q π_Dika hampir tidak menambah informasi** (semua vs semua tanpa Q: 0,882 vs 0,880) dan **merusak generalisasi** tabrakan ke kondisi keputusan baru (0,781 → 0,613).
- **Model linear sederhana di atas besaran fisik lebih kokoh** daripada MLP untuk kondisi yang belum dilihat (0,780/0,877 vs 0,739/0,613). MLP hanya unggul untuk kontak di kondisi yang sudah dilihat (0,882). Usulan: linear-fisik sebagai monitor keputusan utama, MLP sebagai pembanding.
- Ambang (model E1, ambang dari validasi): tabrakan tertangkap 93% dengan peringatan median 1,5 s, alarm palsu 1,7/menit di nominal (TPR val 0,8). Kontak: 93% tertangkap, tetapi alarm palsu 8,5/menit dan 26% langkah aman beralarm → terlalu sering untuk memicu MRM langsung; perlu histeresis/ambang di arbiter (#34).

## 2026-12-17 (Kamis) 16.30 — #45 perekam video diperiksa dan diperkuat sebelum dijalankan malam ini (Claude)

Sudah: kode #45 belum pernah dijalankan, jadi diperiksa dulu dan diuji dengan env/YOLO tiruan (citra 640×640 BGR, kotak, HUD, 20 fps → video 640×710 waktu nyata).
- Perbaikan bug: episode yang terputus (CARLA crash) dulu meninggalkan MP4 > 100 kB yang dianggap "ada", sehingga kondisi itu tidak direkam ulang. Sekarang video ditulis ke `tmp_video_*.mp4` dan baru diganti nama kalau episode selesai normal.
- `rekam_video_matriks.py`: urutan prioritas (ID0, D1, REG, lalu satu tingkat tiap skenario OD, baru sisanya), batas 15 menit per episode, `--carla_exe` untuk buka/restart CARLA otomatis kalau crash, `--kumpulkan` (salin ke `Video/` + `daftar_video.csv` berisi akhir/hits/avoids; `--h264` opsional lewat imageio-ffmpeg). `Video/` diabaikan git.
- Instruksi langkah demi langkah ada di Claude Doc "Instruksi rekam video episode ID & OD".

Belum: menjalankan di CARLA (Keva, malam 17 Des). Video seed 0 mirip, tidak identik, dengan episode seed 0 di #28.

## 2026-12-21 (Senin) 10.40 — hasil Bimbingan 3 (18 Des, Pak Yul) dicatat + usulan matriks skenario lubang rapat (Claude mencatat dari laporan Keva)

Keputusan Bimbingan 3:
1. **Keputusan 1 disetujui: tanpa ensemble** (opsi B tetap). #26 tetap ditutup.
2. **Label monitor persepsi disetujui** (kontak roda; label YOLO sebagai pembanding). → catatan #29.
3. **Monitor keputusan utama disetujui** (linear di atas 6 besaran fisik; MLP pembanding). → catatan #30.
4. **Keputusan 4 (generalisasi lemah ke kondisi keputusan baru): tambah data**, bukan diterima sebagai batasan. → #49, #50 baru.
5. **Permintaan baru:** konfigurasi lubang dibuat lebih rapat dan dirancang untuk menguji logika DQN Dika (contoh Pak Yul: dua lubang berdekatan di lajur kiri → mobil seharusnya tetap lurus, tidak belok kiri). → #46, #47 baru.
6. **Permintaan baru:** tekstur/ukuran lubang dibedakan (contoh: lubang kecil tapi banyak). → #48 baru.

Pemeriksaan kode sebelum merancang (Claude):
- State DQN Dika hanya memuat **satu** kotak YOLO (confidence tertinggi: cx, cy, w, h, severity EMA) + kecepatan, setir, akselerasi, posisi y, tabrakan. Dengan dua lubang yang berdekatan, agen hanya "melihat" salah satunya per langkah. Ini mekanisme utama yang diuji skenario baru.
- Aksi: 0 lurus, 1 belok kiri (steer −0,35), 2 belok kanan (+0,35), throttle 0,3 (±7 km/jam).
- Geometri: lajur kanan (spawn) y 250,5, lajur kiri y 247,2; lubang High 2 × 3 m (hampir selebar lajur); sisa ruang kanan lajur spawn ±0,6 m sebelum tembok. Roda Microlino: depan ±0,60 m, belakang ±0,36 m dari sumbu.
- Matriks #28 hanya memakai backend grid (19 slot Dika, jarak ≥ 8,7 m). D1 t2 dan C1 t2 (spawn) baru dicoba 1 episode masing-masing (22 Nov). Backend spawn hanya punya satu aset (High 2 × 3 m); blueprint `static.prop.mesh` punya atribut `scale` (belum pernah diuji). Tekstur Low (retak) hanya ada sebagai objek peta 7–9 m.

Usulan matriks (menunggu persetujuan Keva, detail di Claude Doc "Matriks skenario uji logika DQN"): L1–L5 (konfigurasi rapat dengan aksi benar) + T1–T3 (ukuran/tekstur). TODO_TA.csv: catatan #26/#29/#30, butir baru #46–#50.

Catatan jadwal: #31 (uji H1–H3, 22–24 Des) bergantung pada #30, yang sekarang menunggu data tambahan #49–#50 (selesai ±30 Des) → #31 dst. kemungkinan bergeser ±1 minggu. Bab II (#33) masih terlambat.

Belum: persetujuan matriks (Keva), lalu implementasi #47–#48 (Claude), run CARLA #49 (Keva, malam).

## 2026-12-21 (Senin) 11.00 — perekam video demo Tugas Besar AISO (Claude; bukan pekerjaan TA)

Untuk tugas besar AI untuk Sistem Otonom (topik TA Kak Dika, bagian Keva: source code + video demo, tenggat 23 Des 23.59).
- Baru: `12_lingkungan/perekam_demo.py` (frame 1920×1080: kamera kejar + kamera agen/kotak YOLO + alur sensing→persepsi→state→DQN→aksi + batang Q) dan `16_demo_aiso/rekam_demo.py` (6 klip bawaan seed 0: REG t1 kejar/atas, REG t2, REG t3, A2 t2 transisi, C2 t1; `--kumpulkan --h264` ke `16_demo_aiso/footage/`).
- Diubah: `jalankan_skenario.py` → `--video 2`, `--sudut_kejar`, `--res_kejar` (tanda `[AISO]`). `--video 0/1` tidak berubah; folder demo berakhiran `_demo`, tidak tercampur dengan data TA/#45. `.gitignore`: `16_demo_aiso/log_demo/`, `footage/`.
- Diuji tanpa CARLA (YOLO/sensor tiruan): tata letak frame, siklus kamera kejar (pasang di `buka`, lepas di `tutup`), video 1920×1080 20 fps terbaca. Belum diuji di CARLA sungguhan.

## 2026-12-21 (Senin) 14.05 — #46 disetujui, #47–#48 kode skenario uji logika DQN + lubang kecil (Claude)

Keva menyetujui L1–L5 + T1–T2 (13.57). T3 (tekstur Low) tidak dibuat karena butuh build ulang.

Sudah (kode di `12_lingkungan/`, commit 79a3799 di branch `claude/project-thread-glljfx`, sudah disalin ke laptop):
- `generator_tata_letak.py`: pola `logika` (tabel `GRUP_LOGIKA`: anggota grup, jarak, `aksi_benar`) dan `kecil_banyak` (T1). Lubang kecil = atribut `scale` `static.prop.mesh` (seragam); extent GT ikut diskalakan. Tiap entri GT membawa `grup`, `grup_pola`, `aksi_benar`; `tata_letak.grup` di meta.
- **Satu grup per episode**, x −276…−262, finis x −225 (episode ±50 m). Alasan: agen Dika tidak punya insentif kembali ke lajur kanan setelah menghindar, jadi grup kedua dalam episode yang sama bisa didekati dari lajur lain dan aksi benarnya jadi tidak pasti.
- Seed sama → posisi x grup sama untuk L1–L5 (desain berpasangan). T2: offset awal y = 0, lubang 0,4 × 0,6 m dengan tepi dalam 0,2 m di luar roda depan.
- `env_skenario.py`: verifikasi hanya wajib untuk lubang ukuran standar; lubang kecil dicek dan dicatat (`kecil`), tidak menggagalkan episode (tak terdeteksi = temuan persepsi).
- `jalankan_matriks.py --set logika` = L1–L5, T2, T1, D1 t2–t3, C1 t2–t3 (11 kondisi × 30 ep, spawn). Perkiraan ±8 jam (episode L/T2 pendek).
- `uji_carla_24_25.py skala`: cek apakah `scale` benar-benar mengecilkan lubang (luas piksel vs skala 1) + YOLO.
- Uji tanpa CARLA: 200 lulus (generator, skenario, label), termasuk uji baru untuk lajur/jarak tiap pola, L5 menutup jalan, T2 di luar jalur roda, T1, atribut scale. Uji e2e butuh YOLO + TensorFlow (hanya di laptop), belum dijalankan.

Belum: (Keva) `uji_carla_24_25.py skala` + 1 episode L1 dan T2 di CARLA (±10 menit), lalu `jalankan_matriks.py --set logika` semalam (#49). (Claude) skrip penilaian aksi benar per grup (#50).

## 2026-12-22 (Selasa) 21.30 — bahan tubes AISO: a_v, gambar, paket laporan, paket source code (Claude; bukan pekerjaan TA)

- Footage demo 6 klip selesai 22 Des 06.29 (Keva), dipakai mentah tanpa edit.
- `16_demo_aiso/evaluasi/hitung_av.py`: a_v ISO 2631-1 dari pose log REG t1–t3 (30 seed masing-masing, build tetap): 0,365 / 0,380 / 0,363 m/s². Longitudinal d(v)/dt, lateral v·laju yaw, vertikal d²z/dt²; turunan kedua x, y dibuang (derau kuantisasi, a_y RMS +60%).
- Temuan: objek lubang mengangkat mobil sampai ±4,5 cm saat dilindas; a_wz vs HIT per episode r = 0,98. Log langkah tidak memuat akselerasi IMU per sumbu (s7 = |a|/10 termasuk gravitasi).
- Waktu satu langkah lengkap (render + YOLO + DQN + log) 44–49 ms dari `ringkasan_episode.csv` REG. `evaluasi/ukur_latensi.py` (YOLO/DQN tanpa CARLA) ditulis, belum dijalankan.
- `16_demo_aiso/gambar/` (7 frame + montase), `paket_laporan/` + `paket_laporan.zip` (BAHAN_LAPORAN.md untuk Iqnastiar), `tubes_aiso_source/` + `tubes_aiso_source.zip` (79 berkas, README). `.gitignore` diperbarui.
- Belum: jalankan `ukur_latensi.py` (Keva), isi tabel latensi di BAHAN_LAPORAN.md, izin Dika untuk bobot model.
