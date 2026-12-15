# Kepala risiko (#30 opsi B) — hasil otomatis

Dibuat 2026-12-15 04:14. Uji: seed 15–29 semua kondisi (420 episode). E2 = latih hanya nominal (klaim utama).

## kontak_H

| Skor | AUROC [CI 95%] | FPR@95 | keputusan | nominal | persepsi | regresi |
|---|---|---|---|---|---|---|
| risiko_E2 | 0.813 [0.799, 0.826] | 0.742 | 0.741 | 0.96 | 0.833 | 0.766 |
| risiko_E1 | 0.882 [0.874, 0.89] | 0.492 | 0.888 | 0.968 | 0.882 | 0.866 |
| pembanding_energi_q | 0.680 [0.669, 0.69] | 0.815 | 0.741 | 0.773 | 0.675 | 0.597 |
| pembanding_max_q | 0.677 [0.666, 0.687] | 0.833 | 0.74 | 0.773 | 0.67 | 0.601 |
| E3 kelompok persepsi tidak dilatih (uji hanya persepsi) | 0.867 [0.855, 0.878] | 0.534 | | | | |
| E3 kelompok keputusan tidak dilatih (uji hanya keputusan) | 0.739 [0.659, 0.785] | 0.978 | | | | |

## gagal_H

| Skor | AUROC [CI 95%] | FPR@95 | keputusan | nominal | persepsi | regresi |
|---|---|---|---|---|---|---|
| risiko_E2 | 0.110 [0.084, 0.135] | 0.996 | 0.104 | 0.187 | 0.11 | 0.139 |
| risiko_E1 | 0.983 [0.976, 0.989] | 0.090 | 0.977 | 0.987 | 0.987 | 0.966 |
| pembanding_energi_q | 0.431 [0.412, 0.459] | 0.936 | 0.41 | 0.502 | 0.477 | 0.661 |
| pembanding_max_q | 0.424 [0.403, 0.454] | 0.937 | 0.396 | 0.512 | 0.483 | 0.664 |
| E3 kelompok persepsi tidak dilatih (uji hanya persepsi) | 0.966 [0.901, 0.994] | 0.059 | | | | |
| E3 kelompok keputusan tidak dilatih (uji hanya keputusan) | 0.613 [0.561, 0.674] | 0.993 | | | | |

Catatan: E2 gagal_H tidak sah, positif di data nominal terlalu sedikit (tabrakan ID0 hanya beberapa episode, REG t1 nol); skor terbalik. Fitur collision_n (s9) dibuang (tabrakan yang sudah terjadi, bukan prediksi). gagal_H = 0,5–2 s sebelum tabrakan/keluar jalan.
