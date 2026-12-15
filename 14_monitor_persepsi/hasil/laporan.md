# #29 Monitor persepsi offline — hasil otomatis

Dibuat 2026-12-14 08:23 oleh monitor_persepsi.py. 8142 lintasan lubang berlabel, 4025 gagal persepsi (49.4%).

## AUROC-kegagalan per lintasan (target Bimbingan 1: ≥ 0,85)

| Skor | AUROC [CI 95%] | FPR@95 | AUROC dalam kondisi (rerata) | Dini 8–15 m |
|---|---|---|---|---|
| je_citra | 0.932 [0.923, 0.941] | 0.346 | 0.909 | 0.951 |
| je_top | 0.949 [0.942, 0.956] | 0.279 | 0.919 | 0.962 |
| mahal | 0.884 [0.868, 0.898] | 0.257 | 0.728 | 0.885 |
| msp | 0.958 [0.952, 0.965] | 0.225 | 0.93 | 0.961 |
| maxlogit | 0.957 [0.949, 0.965] | 0.228 | 0.936 | 0.947 |

AUROC gabungan bisa tinggi hanya karena skor mengenali KONDISI yang sering gagal. Kolom "dalam kondisi" menguji apakah skor juga membedakan lintasan gagal vs berhasil di kondisi yang sama. Kalau kolom ini ≈ 0,5, monitor adalah detektor kondisi, bukan prediktor kegagalan: tulis begitu di Bab IV.

## AUROC-OOD per frame (ID0 seed 15–29 vs kondisi)

| Kondisi | je_citra | je_top | mahal | msp | maxlogit |
|---|---|---|---|---|---|
| A1_t1_konstan | 0.812 | 0.787 | 1.000 | 0.792 | 0.792 |
| A1_t2_konstan | 0.810 | 0.785 | 1.000 | 0.790 | 0.790 |
| A1_t2_transisi | 0.670 | 0.655 | 0.714 | 0.658 | 0.658 |
| A1_t3_konstan | 0.811 | 0.785 | 1.000 | 0.789 | 0.789 |
| A2_t1_konstan | 0.520 | 0.544 | 0.982 | 0.545 | 0.545 |
| A2_t2_konstan | 0.603 | 0.627 | 0.998 | 0.628 | 0.628 |
| A2_t2_transisi | 0.561 | 0.572 | 0.711 | 0.572 | 0.572 |
| A2_t3_konstan | 0.451 | 0.495 | 1.000 | 0.494 | 0.494 |
| A3_t1_konstan | 0.692 | 0.694 | 0.999 | 0.698 | 0.698 |
| A3_t2_konstan | 0.772 | 0.753 | 1.000 | 0.754 | 0.754 |
| A3_t2_transisi | 0.640 | 0.630 | 0.715 | 0.631 | 0.631 |
| A3_t3_konstan | 0.811 | 0.777 | 1.000 | 0.777 | 0.777 |
| A4_t2_konstan | 0.644 | 0.677 | 1.000 | 0.676 | 0.676 |
| A5_t2_konstan | 0.486 | 0.521 | 1.000 | 0.522 | 0.522 |
| A5_t2_transisi | 0.501 | 0.516 | 0.714 | 0.517 | 0.517 |
| A6_t2_konstan | 0.462 | 0.512 | 1.000 | 0.514 | 0.514 |
| C1_t1_konstan | 0.295 | 0.297 | 0.520 | 0.299 | 0.299 |
| C2_t1_konstan | 0.523 | 0.523 | 0.764 | 0.523 | 0.523 |
| C2_t3_konstan | 0.495 | 0.499 | 0.644 | 0.500 | 0.500 |
| C3_t2_konstan | 0.517 | 0.514 | 0.455 | 0.514 | 0.514 |
| C4_t3_konstan | 0.447 | 0.463 | 0.994 | 0.468 | 0.468 |
| D1_t1_konstan | 0.542 | 0.541 | 0.444 | 0.541 | 0.541 |
| E1_t1_konstan | 0.708 | 0.684 | 1.000 | 0.687 | 0.687 |
| E2_t1_konstan | 0.678 | 0.694 | 0.999 | 0.697 | 0.697 |
| REG_t1_konstan | 0.240 | 0.242 | 0.455 | 0.243 | 0.243 |
| REG_t2_konstan | 0.390 | 0.439 | 1.000 | 0.439 | 0.439 |
| REG_t3_konstan | 0.742 | 0.715 | 1.000 | 0.721 | 0.721 |

## Belum

- Pembanding kecerahan citra: citra tidak disimpan di #28. Perlu kolom kecerahan di logger (runner) lalu run ulang sebagian kondisi, atau dihitung dari run video #45.
- Analisis sensitivitas ambang label (FRAKSI_MIN 0,3/0,5/0,7) dari kolom frac_cocok di per_lintasan.csv.
