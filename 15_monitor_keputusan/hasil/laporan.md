# #30 Monitor keputusan offline (opsi B) — hasil otomatis

Dibuat 2026-12-15 04:15. Label horizon 2 s; 1 dari 5 langkah; CI 95% bootstrap per episode.

## kontak_H

| Skor | Gabungan [CI] | keputusan | nominal | persepsi | regresi |
|---|---|---|---|---|---|
| energi_q | 0.678 [0.671, 0.687] | 0.742 | 0.769 | 0.673 | 0.604 |
| margin_q | 0.491 [0.485, 0.497] | 0.439 | 0.564 | 0.505 | 0.486 |
| max_q | 0.675 [0.668, 0.684] | 0.742 | 0.771 | 0.667 | 0.608 |
| u_ens | 0.616 [0.607, 0.624] | 0.624 | 0.710 | 0.637 | 0.523 |

## gagal_H

| Skor | Gabungan [CI] | keputusan | nominal | persepsi | regresi |
|---|---|---|---|---|---|
| energi_q | 0.485 [0.466, 0.504] | 0.503 | 0.461 | 0.491 | 0.620 |
| margin_q | 0.366 [0.351, 0.381] | 0.333 | 0.398 | 0.429 | 0.382 |
| max_q | 0.475 [0.458, 0.494] | 0.492 | 0.466 | 0.487 | 0.621 |
| u_ens | 0.642 [0.608, 0.673] | 0.727 | 0.287 | 0.443 | 0.494 |

u_ens berasal dari ensemble Q offline yang GAGAL Gate 2 (14 Des); dilaporkan sebagai pembanding, bukan usulan.
