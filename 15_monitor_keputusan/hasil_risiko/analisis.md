# Kepala risiko — pembanding aturan, ablasi, ambang

Dibuat 2026-12-15 04:13. Uji = seed 15–29. AUROC [CI 95%].

## E1 tata letak baru

| Skor | kontak_H | gagal_H |
|---|---|---|
| aturan: jarak ke tepi | 0.335 [0.323, 0.345] | 0.522 [0.489, 0.557] |
| aturan: waktu ke tepi (TTE) | 0.538 [0.53, 0.546] | 0.712 [0.68, 0.748] |
| aturan: simpangan arah | 0.667 [0.655, 0.68] | 0.914 [0.898, 0.931] |
| aturan: laju yaw | 0.671 [0.66, 0.683] | 0.663 [0.611, 0.714] |
| aturan: lubang di jalur (kotak YOLO) | 0.482 [0.473, 0.49] | 0.408 [0.393, 0.426] |
| linear di atas besaran fisik | 0.785 [0.773, 0.796] | 0.964 [0.956, 0.974] |
| MLP: agen (state + Q) | 0.850 [0.842, 0.86] | 0.840 [0.808, 0.871] |
| MLP: odometri saja | 0.838 [0.826, 0.847] | 0.985 [0.98, 0.99] |
| MLP: semua tanpa Q | 0.880 [0.872, 0.889] | 0.981 [0.974, 0.987] |
| MLP: semua | 0.882 [0.874, 0.89] | 0.983 [0.976, 0.989] |

## E3 kelompok keputusan tidak dilatih

| Skor | kontak_H | gagal_H |
|---|---|---|
| aturan: jarak ke tepi | 0.364 [0.344, 0.388] | 0.616 [0.584, 0.65] |
| aturan: waktu ke tepi (TTE) | 0.535 [0.504, 0.561] | 0.642 [0.601, 0.67] |
| aturan: simpangan arah | 0.643 [0.593, 0.691] | 0.851 [0.828, 0.872] |
| aturan: laju yaw | 0.705 [0.671, 0.732] | 0.792 [0.732, 0.852] |
| aturan: lubang di jalur (kotak YOLO) | 0.506 [0.482, 0.532] | 0.347 [0.323, 0.372] |
| linear di atas besaran fisik | 0.780 [0.753, 0.807] | 0.877 [0.855, 0.892] |
| MLP: agen (state + Q) | 0.724 [0.646, 0.768] | 0.232 [0.151, 0.299] |
| MLP: odometri saja | 0.721 [0.643, 0.766] | 0.461 [0.391, 0.535] |
| MLP: semua tanpa Q | 0.729 [0.651, 0.774] | 0.781 [0.729, 0.83] |
| MLP: semua | 0.739 [0.659, 0.785] | 0.613 [0.561, 0.674] |

## Ambang (model E1 semua fitur; ambang dari validasi seed 12–14, diukur di uji)

| Label | TPR target (val) | kejadian tertangkap (uji) | waktu peringatan median | langkah aman beralarm | alarm palsu/menit (nominal) |
|---|---|---|---|---|---|
| kontak_H | 0.8 | 0.929 (n=2791) | 2.0 s | 0.258 | 8.45 |
| kontak_H | 0.9 | 0.968 (n=2791) | 2.0 s | 0.431 | 11.74 |
| gagal_H | 0.8 | 0.929 (n=112) | 1.5 s | 0.047 | 1.66 |
| gagal_H | 0.9 | 0.955 (n=112) | 1.5 s | 0.086 | 4.00 |
