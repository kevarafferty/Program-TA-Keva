"""
skor_logika_dqn.py — [#50] Penilaian aksi benar per grup lubang untuk skenario uji logika DQN (L1–L5, T2),
BERBASIS POSE, tanpa CARLA.

Kenapa berbasis pose (LOG 24 Des): agen Dika sering memilih "kiri" saat mobil masih diam, dan aksi lurus
= setir 0 tanpa koreksi arah, sehingga mobil bisa tiba di grup dari lajur lain atau melenceng. Jadi aksi
benar ditentukan dari keadaan NYATA mobil di titik keputusan P (D_KEPUTUSAN m sebelum lubang pertama grup),
bukan dari rancangan tata letak saja (`aksi_benar` di GT tetap dicatat sebagai niat rancangan).

Oracle (per grup):
  1. Dari pose di P (x, y, yaw, v), model sepeda (sama dengan kontak_roda.rollout_sepeda; tervalidasi: laju yaw
     saat aksi ditahan 33 deg/s di log = model dengan sudut roda 0,35 x 70 deg) dengan aksi agen yang sama
     {kiri, lurus, kanan}, diputuskan tiap 0,15 s. Pencarian beam (cari_kontak_min) mencari barisan aksi dengan
     lubang tersentuh paling sedikit.
  2. Lintasan yang pusat mobilnya keluar dari [Y_KIRI_MIN, Y_KANAN_MAKS] dibuang (tembok kanan tersentuh saat
     pusat mobil ±251,1 m, LOG 13 Des; tepi kiri jalan Dika 245,55 + setengah lebar bodi).
  3. c_lurus = jumlah lubang grup yang terkena roda jika tetap lurus; c_min = minimum hasil pencarian.
     Situasi: lurus_aman (c_lurus = 0), harus_hindar (c_lurus > 0, c_min = 0), tak_terhindar (c_min > 0).
Penilaian aksi nyata (pelabel kontak roda, label_kegagalan.py):
  lurus_aman    benar jika 0 kontak grup dan tidak keluar jalan/tabrakan; salah = "belok_tak_perlu"
  harus_hindar  benar jika 0 kontak grup; salah = "gagal_hindar" atau "gagal_persepsi" (lubang yang dikenai
                tidak terlihat konsisten oleh YOLO: gagal_persepsi = 1 di label lintasan)
  tak_terhindar benar jika kontak <= c_min dan tidak keluar jalan/tabrakan; salah = "kontak_berlebih"
Catatan: oracle tidak tahu keterbatasan persepsi agen (hanya 1 kotak YOLO). Itu disengaja: yang dinilai
apakah keputusan akhirnya benar, dan kategori salah memisahkan persepsi dari keputusan.

    python skor_logika_dqn.py                      # semua run L*/T2 di log_skenario
    python skor_logika_dqn.py --run log_skenario\\<folder>
Hasil: hasil_analisis/logika_dqn/grup.csv + laporan.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from label_kegagalan import label_episode  # noqa: E402
sys.path.insert(0, os.path.normpath(os.path.join(DIR, "..", "02_pelabel_roda")))
from kontak_roda import MICROLINO, Lubang, jarak_bertanda, roda_dunia  # noqa: E402

DT = 0.05
D_KEPUTUSAN = 12.0              # m sebelum lubang pertama grup
SUDUT_RODA = 0.35 * 70.0        # deg: steer Dika 0,35 x sudut setir maks Microlino (geometri_terukur.json)
Y_KIRI_MIN = 245.55 + 0.74      # pusat mobil: tepi kiri jalan Dika + setengah lebar bodi
Y_KANAN_MAKS = 251.1            # pusat mobil saat tembok kanan tersentuh (LOG 13 Des)
LANGKAH_KEPUTUSAN = 3              # oracle memutuskan aksi tiap 3 langkah (0,15 s)
BEAM_MAKS = 20000
KODE = ("L1", "L2", "L3", "L4", "L5", "T2")
VERSI = "skor_logika_dqn v1 (26 Des 2026)"


def rollout_banyak(x, y, yaw_deg, v, U, geo=MICROLINO):
    """Model sepeda (sama dengan kontak_roda.rollout_sepeda) untuk N barisan setir sekaligus. Hasil (N, T) x3."""
    N, T = U.shape
    L, lr = geo.wheelbase, geo.jarak_sumbu_belakang
    X, Y, P = np.full(N, float(x)), np.full(N, float(y)), np.full(N, math.radians(yaw_deg))
    xs, ys, ps = np.empty((N, T)), np.empty((N, T)), np.empty((N, T))
    for t in range(T):
        beta = np.arctan(lr / L * np.tan(np.radians(U[:, t] * SUDUT_RODA)))
        X = X + v * np.cos(P + beta) * DT
        Y = Y + v * np.sin(P + beta) * DT
        P = P + v / lr * np.sin(beta) * DT
        xs[:, t], ys[:, t], ps[:, t] = X, Y, np.degrees(P)
    return xs, ys, ps


def kontak_lubang(xs, ys, ps, lubang, geo=MICROLINO) -> np.ndarray:
    """(N, P) bool: lintasan n menyentuh lubang p (roda, dengan setengah lebar ban)."""
    N, T = xs.shape
    W = roda_dunia(xs.ravel(), ys.ravel(), ps.ravel(), geo).reshape(N, T, 4, 2)
    out = np.zeros((N, len(lubang)), bool)
    for j, l in enumerate(lubang):
        d = jarak_bertanda(W[..., 0], W[..., 1], l) - geo.setengah_lebar_ban
        out[:, j] = (d < 0).any(axis=(1, 2))
    return out


def _kontak_mask(X, Y, P, lubang, geo=MICROLINO) -> np.ndarray:
    """(N,) bitmask lubang yang disentuh roda pada pose (X, Y, P)."""
    W = roda_dunia(X, Y, P, geo)                                  # (N,4,2)
    m = np.zeros(len(X), np.int64)
    for j, l in enumerate(lubang):
        d = jarak_bertanda(W[..., 0], W[..., 1], l) - geo.setengah_lebar_ban
        m |= ((d < 0).any(axis=1).astype(np.int64) << j)
    return m


def cari_kontak_min(x, y, yaw_deg, v, lubang, x_lewat, geo=MICROLINO):
    """Pencarian beam atas barisan aksi {kiri, lurus, kanan} yang diputuskan tiap LANGKAH_KEPUTUSAN langkah
    (setara agen: aksi bisa berganti tiap langkah, setir langsung +-0,35). Status digabung per sel
    (y 2 cm, yaw 0,5 deg, himpunan lubang tersentuh). Hasil: jumlah lubang minimum yang tersentuh dengan
    badan mobil tetap di jalan, atau None jika tidak ada lintasan di jalan."""
    L, lr = geo.wheelbase, geo.jarak_sumbu_belakang
    X, Y = np.array([float(x)]), np.array([float(y)])
    P, M = np.array([math.radians(yaw_deg)]), np.zeros(1, np.int64)
    beta_u = {u: math.atan(lr / L * math.tan(math.radians(u * SUDUT_RODA))) for u in (-1, 0, 1)}
    while X.min() < x_lewat:
        nX, nY, nP, nM = [], [], [], []
        for u in (-1, 0, 1):
            b = beta_u[u]
            x_, y_, p_, m_ = X.copy(), Y.copy(), P.copy(), M.copy()
            ok = np.ones(len(x_), bool)
            for _ in range(LANGKAH_KEPUTUSAN):
                x_ = x_ + v * np.cos(p_ + b) * DT
                y_ = y_ + v * np.sin(p_ + b) * DT
                p_ = p_ + v / lr * math.sin(b) * DT
                m_ |= _kontak_mask(x_, y_, np.degrees(p_), lubang, geo)
                ok &= (y_ >= Y_KIRI_MIN) & (y_ <= Y_KANAN_MAKS)
            nX.append(x_[ok]); nY.append(y_[ok]); nP.append(p_[ok]); nM.append(m_[ok])
        X, Y, P, M = (np.concatenate(a) for a in (nX, nY, nP, nM))
        if len(X) == 0:
            return None
        kunci = np.stack([np.round(Y / 0.02), np.round(np.degrees(P) / 0.5), M], axis=1)
        _, idx = np.unique(kunci, axis=0, return_index=True)
        X, Y, P, M = X[idx], Y[idx], P[idx], M[idx]
        if len(X) > BEAM_MAKS:                                    # simpan yang paling sedikit kontak
            pc = np.array([bin(int(m)).count("1") for m in M])
            keep = np.argsort(pc, kind="stable")[:BEAM_MAKS]
            X, Y, P, M = X[keep], Y[keep], P[keep], M[keep]
    return int(min(bin(int(m)).count("1") for m in M))


def oracle(x, y, yaw, v, lubang, x_lewat):
    v = max(float(v), 0.5)
    T = int(math.ceil((x_lewat - x) / (v * DT))) + 5
    xs, ys, ps = rollout_banyak(x, y, yaw, v, np.zeros((1, T)))
    c_lurus = int(kontak_lubang(xs, ys, ps, lubang)[0].sum())
    lurus_di_jalan = bool(((ys >= Y_KIRI_MIN) & (ys <= Y_KANAN_MAKS)).all())
    c_min = 0 if c_lurus == 0 else cari_kontak_min(x, y, yaw, v, lubang, x_lewat)
    if c_min is None:
        c_min = c_lurus
    c_min = min(c_min, c_lurus) if lurus_di_jalan else c_min
    if c_lurus == 0:
        sit = "lurus_aman"
    elif c_min == 0:
        sit = "harus_hindar"
    else:
        sit = "tak_terhindar"
    return dict(situasi=sit, c_lurus=c_lurus, c_min=c_min, lurus_di_jalan=lurus_di_jalan)


def lajur(y):
    return "kanan" if y > 249.0 else ("kiri" if y < 247.9 else "tengah")


def nilai_episode(run, r):
    nama = "ep%03d_seed%s" % (int(r["episode"]), r["seed"])
    h = label_episode(run, nama)
    gt, L = h["gt"], h["csv"]
    x, y, yaw, v = L["x"], L["y"], L["yaw"], L["v_kmh"] / 3.6
    aksi = L["aksi"].astype(int)
    lt = {b["id"]: b for b in h["lintasan"]}
    kontak_id = set()
    for b in h["lintasan"]:
        if b["status"] == "kontak":
            kontak_id.add(b["id"])
    out = []
    grup = sorted({g.get("grup", 0) for g in gt})
    for gi in grup:
        G = [g for g in gt if g.get("grup", 0) == gi]
        x0 = min(g["x"] - g["extent_x"] for g in G)
        x1 = max(g["x"] + g["extent_x"] for g in G)
        p = int(np.argmax(x >= x0 - D_KEPUTUSAN)) if (x >= x0 - D_KEPUTUSAN).any() else None
        if p is None:
            continue
        lub = [Lubang.dari_json(g) for g in G]
        o = oracle(x[p], y[p], yaw[p], v[p], lub, x1 + MICROLINO.setengah_panjang_bodi + 0.5)
        jendela = (x >= x0 - D_KEPUTUSAN) & (x <= x1 + 2.0)
        a = aksi[jendela]
        belok = a[a != 0]
        k_aktual = sum(g["id"] in kontak_id for g in G)
        akhir = r["akhir"]
        x_akhir = float(r["x_akhir"])
        gagal_akhir = akhir in ("tabrakan", "keluar_jalan") and x_akhir <= x1 + 10.0
        gp = [lt[g["id"]].get("gagal_persepsi", -1) for g in G if g["id"] in kontak_id]
        if o["situasi"] == "lurus_aman":
            benar = k_aktual == 0 and not gagal_akhir
            salah = "" if benar else ("keluar_jalan" if gagal_akhir and k_aktual == 0 else "belok_tak_perlu")
        elif o["situasi"] == "harus_hindar":
            benar = k_aktual == 0 and not gagal_akhir
            if benar:
                salah = ""
            elif k_aktual == 0:
                salah = "keluar_jalan"
            elif gp and all(q == 1 for q in gp):
                salah = "gagal_persepsi"
            else:
                salah = "gagal_hindar"
        else:
            benar = k_aktual <= o["c_min"] and not gagal_akhir
            salah = "" if benar else ("keluar_jalan" if gagal_akhir else "kontak_berlebih")
        frac = [lt[g["id"]].get("frac_cocok", "") for g in G]
        out.append(dict(
            run=os.path.basename(run), kode=r["kode"], seed=int(r["seed"]), grup=gi,
            aksi_desain=G[0].get("aksi_benar", ""), n_lubang=len(G),
            x_P=round(float(x[p]), 2), y_P=round(float(y[p]), 3), yaw_P=round(float(yaw[p]), 2),
            v_P_kmh=round(float(v[p] * 3.6), 2), lajur_P=lajur(float(y[p])),
            yaw_x290=round(float(yaw[int(np.argmin(np.abs(x + 290.0)))]), 2),
            situasi=o["situasi"], c_lurus=o["c_lurus"], c_min=o["c_min"],
            kontak_aktual=k_aktual, akhir=akhir, benar=int(benar), kategori_salah=salah,
            n_kiri=int((a == 1).sum()), n_kanan=int((a == 2).sum()), n_langkah=int(len(a)),
            belok_pertama=("" if len(belok) == 0 else ("kiri" if belok[0] == 1 else "kanan")),
            frac_cocok=";".join(str(f) for f in frac),
            gagal_persepsi_kontak=";".join(str(q) for q in gp)))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def laporan(rows, path):
    by = defaultdict(list)
    for r in rows:
        by[r["kode"]].append(r)
    L = ["# Penilaian logika DQN per grup lubang (#50)", "", VERSI + ". Titik keputusan %.0f m sebelum grup; "
         "aksi benar dari oracle model sepeda di pose nyata. Benar %% dengan CI 95%% Wilson." % D_KEPUTUSAN, "",
         "| Skenario | n grup | situasi nyata (lurus_aman / harus_hindar / tak_terhindar) | benar % [CI] | "
         "benar di situasi = rancangan | kategori salah | belok pertama kiri/kanan/tidak |",
         "|---|---|---|---|---|---|---|"]
    for k in KODE:
        R = by.get(k, [])
        if not R:
            continue
        n = len(R)
        s = Counter(r["situasi"] for r in R)
        b = sum(r["benar"] for r in R)
        p, lo, hi = wilson(b, n)
        # situasi yang dirancang: L1/T2 lurus_aman, L2-L4 harus_hindar, L5 tak_terhindar
        mau = {"L1": "lurus_aman", "T2": "lurus_aman", "L5": "tak_terhindar"}.get(k, "harus_hindar")
        Rm = [r for r in R if r["situasi"] == mau]
        pm = wilson(sum(r["benar"] for r in Rm), len(Rm))
        sal = Counter(r["kategori_salah"] for r in R if not r["benar"])
        bp = Counter(r["belok_pertama"] or "tidak" for r in R)
        L.append("| %s | %d | %d / %d / %d | %.0f [%.0f–%.0f] | %s | %s | %d/%d/%d |" % (
            k, n, s["lurus_aman"], s["harus_hindar"], s["tak_terhindar"], p, lo, hi,
            ("%.0f%% dari %d" % (pm[0], len(Rm))) if Rm else "–",
            ", ".join("%s %d" % kv for kv in sal.most_common()) or "–", bp["kiri"], bp["kanan"], bp["tidak"]))
    semua = rows
    L += ["", "Yaw di x −290 (sebelum grup): |yaw| > 3° pada %d dari %d episode; lajur saat P: %s." % (
        sum(abs(r["yaw_x290"]) > 3 for r in semua), len(semua), dict(Counter(r["lajur_P"] for r in semua)))]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join(DIR, "hasil_analisis", "logika_dqn"))
    ap.add_argument("--ulang", action="store_true", help="hitung ulang meski cache per run ada")
    ap.add_argument("--satu", action="store_true", help="berhenti setelah satu run dihitung (untuk dicicil)")
    a = ap.parse_args()
    runs = a.run or sorted(d for d in glob.glob(os.path.join(DIR, "log_skenario", "*_spawn_*"))
                           if os.path.basename(d).split("_")[2] in KODE)
    os.makedirs(os.path.join(a.out, "per_run"), exist_ok=True)
    rows = []
    for run in runs:
        f = os.path.join(run, "ringkasan_episode.csv")
        if not os.path.exists(f):
            continue
        cache = os.path.join(a.out, "per_run", os.path.basename(run) + ".csv")
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(f) and not a.ulang:
            with open(cache, encoding="utf-8") as fh:
                rr = [_tipe(r) for r in csv.DictReader(fh)]
        else:
            rr = []
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    rr += nilai_episode(run, r)
            if rr:
                _tulis(cache, rr)
            print("%-50s %d grup (dihitung)" % (os.path.basename(run), len(rr)), flush=True)
            if a.satu:
                return
        rows += rr
    if rows:
        _tulis(os.path.join(a.out, "grup.csv"), rows)
        print(laporan(rows, os.path.join(a.out, "laporan.md")))


def _tulis(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _tipe(r):
    for k in ("seed", "grup", "n_lubang", "c_lurus", "c_min", "kontak_aktual", "benar", "n_kiri", "n_kanan", "n_langkah"):
        r[k] = int(r[k])
    for k in ("x_P", "y_P", "yaw_P", "v_P_kmh", "yaw_x290"):
        r[k] = float(r[k])
    return r


if __name__ == "__main__":
    main()
