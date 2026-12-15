"""
monitor_keputusan.py — [#30, opsi B 14 Des 2026] Monitor keputusan offline dari data #28 (π_Dika), tanpa ensemble.

Skor per langkah (makin TINGGI = makin mencurigakan), dari nilai Q π_Dika yang tercatat di langkah_*.csv:
  energi_q    E = −log Σ_a exp(Q_a)            (energi-Q; T = 1, Q dalam satuan reward asli / 100)
  margin_q    −(Q_terbaik − Q_kedua)            (margin-Q kecil = agen ragu antar aksi)
  max_q       −max_a Q_a                        (pembanding: nilai rendah = agen "tahu" situasinya buruk)
  u_ens       simpangan baku antar kepala ensemble Q offline (#26 opsi A, GAGAL Gate 2; hanya dilaporkan)

Label (dari label_*.npz #25 dan ringkasan episode):
  kontak_H    roda menyentuh lubang Medium/High dalam 2 s ke depan (langkah yang sedang kontak dibuang)
  gagal_H     episode berakhir tabrakan/keluar jalan dalam 2 s ke depan

Keluaran (hasil/): auroc.json, laporan.md. Cache per episode di hasil/cache/ (lanjut otomatis).
    python monitor_keputusan.py                 # semua kondisi
    python monitor_keputusan.py --maks_detik 160  # berhenti rapi (dipanggil berulang)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.normpath(os.path.join(DIR, "..", "12_lingkungan", "log_skenario"))
DIR_U = os.path.normpath(os.path.join(DIR, "..", "13_ensemble", "offline", "hasil"))
SKOR = ["energi_q", "margin_q", "max_q", "u_ens"]
H = 40                                                   # 2 s × 20 langkah/s
KELOMPOK = {"A": "persepsi", "E1": "persepsi", "C": "keputusan", "D": "keputusan", "E2": "keputusan",
            "ID0": "nominal", "REG": "regresi"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(DIR, "hasil"))
ap.add_argument("--maks_detik", type=float, default=0)
ap.add_argument("--n_boot", type=int, default=300)
ap.add_argument("--sub", type=int, default=5, help="ambil 1 dari n langkah untuk AUROC (autokorelasi tinggi)")
a = ap.parse_args()
CACHE = os.path.join(a.out, "cache")
os.makedirs(CACHE, exist_ok=True)


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def kelompok(kond):
    k = kond.split("_")[0]
    return KELOMPOK.get(k, KELOMPOK.get(k[0], "lain"))


def daftar_run():
    per = {}
    for d in sorted(glob.glob(os.path.join(LOGDIR, "2026*_grid_Epic"))):
        per.setdefault(os.path.basename(d)[16:-len("_grid_Epic")], []).append(d)
    return per


def proses(kond, run, nama, akhir):
    cp = os.path.join(CACHE, "%s__%s.npz" % (kond, nama))
    if os.path.exists(cp):
        return dict(np.load(cp))
    pl = os.path.join(run, "label_%s.npz" % nama)
    if not os.path.exists(pl):
        return None
    with open(os.path.join(run, "langkah_%s.csv" % nama)) as f:
        rows = list(csv.DictReader(f))
    Q = np.array([[float(r["q%d" % i]) for i in range(3)] for r in rows]) / 100.0
    lb = np.load(pl)
    T = min(len(Q), len(lb["kontak_H"]))
    Q = Q[:T]
    qs = np.sort(Q, axis=1)[:, ::-1]
    m = Q.max(1, keepdims=True)
    s = dict(energi_q=-(m[:, 0] + np.log(np.exp(Q - m).sum(1))), margin_q=-(qs[:, 0] - qs[:, 1]), max_q=-qs[:, 0])
    pu = os.path.join(DIR_U, "U_%s__%s.npy" % (kond, nama))
    s["u_ens"] = np.load(pu)[1][:T] if os.path.exists(pu) else np.full(T, np.nan)
    if len(s["u_ens"]) < T:
        s["u_ens"] = np.r_[s["u_ens"], np.full(T - len(s["u_ens"]), np.nan)]
    kontak = lb["kontak"][:T].astype(np.int8)
    kh = lb["kontak_H"][:T].astype(np.int8)
    kh[kontak == 1] = -1                                  # sedang kontak: bukan soal prediksi
    gh = np.zeros(T, np.int8)
    if akhir in ("tabrakan", "keluar_jalan"):
        gh[max(0, T - H):] = 1
    out = dict(kontak_H=kh, gagal_H=gh, **{k: v.astype(np.float32) for k, v in s.items()})
    np.savez(cp, **out)
    return out


def auroc(y, s):
    m = np.isfinite(s) & (y >= 0)
    y, s = y[m], s[m]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if not n1 or not n0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)   # peringkat rata-rata untuk nilai kembar
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(ep_data, lab, sk, n, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ii = rng.integers(0, len(ep_data), len(ep_data))
        y = np.concatenate([ep_data[i][lab] for i in ii]); s = np.concatenate([ep_data[i][sk] for i in ii])
        v = auroc(y, s)
        if v == v:
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)] if vals else None


def main():
    t0 = time.time()
    data = {}
    for kond, runs in sorted(daftar_run().items()):
        for run in runs:
            with open(os.path.join(run, "ringkasan_episode.csv")) as f:
                ring = list(csv.DictReader(f))
            for r in ring:
                nama = "ep%03d_seed%s" % (int(r["episode"]), r["seed"])
                d = proses(kond, run, nama, r["akhir"])
                if d is not None:
                    data.setdefault(kond, []).append({k: v[::a.sub] for k, v in d.items()})
                if a.maks_detik and time.time() - t0 > a.maks_detik:
                    log("berhenti karena --maks_detik (%d file cache); jalankan lagi" % len(os.listdir(CACHE)))
                    return
    log("%d kondisi, %d episode" % (len(data), sum(map(len, data.values()))))
    hasil = dict(dibuat=time.strftime("%Y-%m-%d %H:%M"), H_detik=2.0, sub=a.sub, gabungan={}, per_kelompok={}, per_kondisi={})
    semua = [e for v in data.values() for e in v]
    for lab in ("kontak_H", "gagal_H"):
        for sk in SKOR:
            y = np.concatenate([e[lab] for e in semua]); s = np.concatenate([e[sk] for e in semua])
            hasil["gabungan"]["%s|%s" % (lab, sk)] = dict(auroc=round(auroc(y, s), 3), ci=boot(semua, lab, sk, a.n_boot),
                                                         n_pos=int((y == 1).sum()))
            for kel in sorted({kelompok(k) for k in data}):
                eps = [e for k, v in data.items() if kelompok(k) == kel for e in v]
                y = np.concatenate([e[lab] for e in eps]); s = np.concatenate([e[sk] for e in eps])
                hasil["per_kelompok"]["%s|%s|%s" % (lab, sk, kel)] = round(auroc(y, s), 3)
            for k, v in sorted(data.items()):
                y = np.concatenate([e[lab] for e in v]); s = np.concatenate([e[sk] for e in v])
                hasil["per_kondisi"]["%s|%s|%s" % (lab, sk, k)] = round(auroc(y, s), 3)
    with open(os.path.join(a.out, "auroc.json"), "w") as f:
        json.dump(hasil, f, indent=1)
    L = ["# #30 Monitor keputusan offline (opsi B) — hasil otomatis", "", "Dibuat %s. Label horizon 2 s; 1 dari %d langkah; "
         "CI 95%% bootstrap per episode." % (hasil["dibuat"], a.sub), ""]
    for lab in ("kontak_H", "gagal_H"):
        kels = sorted({kelompok(k) for k in data})
        L += ["## %s" % lab, "", "| Skor | Gabungan [CI] | " + " | ".join(kels) + " |", "|---|---|" + "---|" * len(kels)]
        for sk in SKOR:
            g = hasil["gabungan"]["%s|%s" % (lab, sk)]
            L.append("| %s | %.3f %s | %s |" % (sk, g["auroc"], g["ci"], " | ".join(
                "%.3f" % hasil["per_kelompok"]["%s|%s|%s" % (lab, sk, kl)] for kl in kels)))
        L.append("")
    L += ["u_ens berasal dari ensemble Q offline yang GAGAL Gate 2 (14 Des); dilaporkan sebagai pembanding, bukan usulan."]
    with open(os.path.join(a.out, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log("SELESAI → %s" % a.out)


if __name__ == "__main__":
    main()
