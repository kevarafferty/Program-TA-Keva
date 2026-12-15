"""
monitor_persepsi.py — [#29] Monitor persepsi offline dari data matriks #28 (π_Dika, build ditetapkan). Tanpa CARLA, CPU.

Skor (semua: makin TINGGI = makin mencurigakan), per langkah, dari inferensi YOLO yang sama dengan agen:
  je_citra    −rata-rata JointEnergy 100 anchor teratas (S_JE = Σ_c log(1+e^f_c))        [usulan TA]
  je_top      −JointEnergy anchor dengan logit tertinggi                                    [usulan TA]
  mahal       jarak Mahalanobis fitur neck 896-D ke acuan ID (ID0 seed 0–14)                [usulan TA]
  msp         1 − sigmoid(logit tertinggi)                                                  [pembanding wajib]
  maxlogit    −logit tertinggi                                                              [pembanding]
  kecerahan   BELUM: citra tidak disimpan di #28 (lihat laporan)                            [pembanding wajib]

Unit evaluasi utama = lintasan lubang (label T21, lintasan_*.csv): gagal_persepsi 1/0; −1 dibuang.
Skor lintasan = rata-rata skor langkah saat lubang 3–15 m di depan (jendela label). Varian "dini" = 8–15 m.

Keluaran (hasil/): per_lintasan.csv, auroc.json, laporan.md. Cache per episode di hasil/cache/ → bisa dilanjutkan.
Evaluasi tidak memakai ID0 seed 0–14 (dipakai untuk fit acuan Mahalanobis).

    python monitor_persepsi.py                       # semua kondisi #28 (±1–3 jam di laptop, CPU)
    python monitor_persepsi.py --kondisi ID0_t1_konstan A1_t2_konstan --maks_ep 5   # uji cepat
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
SKOR = ["je_citra", "je_top", "mahal", "msp", "maxlogit"]
JENDELA = (3.0, 15.0)
JENDELA_DINI = (8.0, 15.0)
SEED_FIT = range(0, 15)

ap = argparse.ArgumentParser()
ap.add_argument("--kondisi", nargs="*", default=None, help="mis. A1_t2_konstan; bawaan: semua folder π_Dika #28")
ap.add_argument("--maks_ep", type=int, default=0, help="0 = semua")
ap.add_argument("--out", default=os.path.join(DIR, "hasil"))
ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--subsampel_fit", type=int, default=5, help="ambil 1 dari n langkah untuk fit Mahalanobis")
a = ap.parse_args()
CACHE = os.path.join(a.out, "cache")
os.makedirs(CACHE, exist_ok=True)


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------- daftar run
def daftar_run():
    """Folder π_Dika backend grid (tanpa akhiran kebijakan/video), digabung per kondisi. Build lama sudah dipindah
    ke folder _build_lama_*; REG t1 terbagi dua folder (22 Nov 16.52 terpotong di seed 27, dilanjutkan 23 Nov)."""
    per = {}
    for d in sorted(glob.glob(os.path.join(LOGDIR, "2026*_grid_Epic"))):
        b = os.path.basename(d)
        per.setdefault(b[16:-len("_grid_Epic")], []).append(d)
    if a.kondisi:
        per = {k: v for k, v in per.items() if k in a.kondisi}
    return per


def episode_di(runs):
    eps = []
    for run in runs:
        with open(os.path.join(run, "ringkasan_episode.csv")) as f:
            eps += [("ep%03d_seed%s" % (int(r["episode"]), r["seed"]), int(r["seed"]), run) for r in csv.DictReader(f)]
    return eps[:a.maks_ep] if a.maks_ep else eps


def baca_langkah(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
            for k in ("x", "y", "yaw", "step")}


# ---------------------------------------------------------------- skor per langkah
def skor_logit(topk):
    """topk (T, K, 3) float16 → dict skor (T,). Baris NaN (persepsi tak terekam) → NaN."""
    lg = topk.astype(np.float64)
    je = np.logaddexp(0.0, lg).sum(axis=-1)                    # (T, K)
    mx = lg.max(axis=-1)                                       # (T, K)
    imax = np.argmax(np.nan_to_num(mx, nan=-1e9), axis=1)
    r = np.arange(len(lg))
    top = mx[r, imax]
    return dict(je_citra=-np.nanmean(je, axis=1) if lg.shape[1] else np.full(len(lg), np.nan),
                je_top=-je[r, imax], msp=1.0 - 1.0 / (1.0 + np.exp(-top)), maxlogit=-top)


class Mahalanobis:
    def fit(self, X):
        X = X[np.isfinite(X).all(axis=1)].astype(np.float64)
        self.mu = X.mean(axis=0)
        C = np.cov(X - self.mu, rowvar=False)
        d = C.shape[0]
        C += (1e-3 * np.trace(C) / d) * np.eye(d)              # penyusutan kecil supaya invers stabil
        self.P = np.linalg.inv(C)
        self.n = len(X)
        return self

    def skor(self, X):
        X = X.astype(np.float64)
        D = X - self.mu
        s = np.einsum("ij,jk,ik->i", D, self.P, D)
        s[~np.isfinite(X).all(axis=1)] = np.nan
        return s


# ---------------------------------------------------------------- lintasan
def jendela_lubang(L, gt, rentang):
    """dict id → indeks langkah saat lubang berada rentang[0]–rentang[1] m di depan."""
    th = np.radians(L["yaw"])
    fx, fy = np.cos(th), np.sin(th)
    out = {}
    for g in gt:
        maju = fx * (g["x"] - L["x"]) + fy * (g["y"] - L["y"])
        out[g["id"]] = np.where((maju >= rentang[0]) & (maju <= rentang[1]))[0]
    return out


def proses_episode(kond, run, nama, seed, maha):
    cp = os.path.join(CACHE, "%s__%s.json" % (kond, nama))
    if os.path.exists(cp):
        with open(cp) as f:
            return json.load(f)
    p_npz = os.path.join(run, "persepsi_%s.npz" % nama)
    p_lt = os.path.join(run, "lintasan_%s.csv" % nama)
    if not (os.path.exists(p_npz) and os.path.exists(p_lt)):
        log("  lewati %s %s (npz/lintasan tidak ada)" % (kond, nama))
        return None
    z = np.load(p_npz)
    s = skor_logit(z["topk_logit"])
    s["mahal"] = maha.skor(z["fitur"])
    L = baca_langkah(os.path.join(run, "langkah_%s.csv" % nama))
    with open(os.path.join(run, "gt_%s.json" % nama), encoding="utf-8") as f:
        gt = json.load(f)
    with open(p_lt) as f:
        lt = list(csv.DictReader(f))
    T = min(len(L["x"]), len(s["msp"]))
    for k in s:
        s[k] = s[k][:T]
    for k in L:
        L[k] = L[k][:T]
    j1, j2 = jendela_lubang(L, gt, JENDELA), jendela_lubang(L, gt, JENDELA_DINI)
    baris = []
    for b in lt:
        if b.get("gagal_persepsi", "") in ("", "-1"):
            continue
        r = dict(kondisi=kond, episode=nama, seed=seed, id=b["id"], status=b["status"],
                 gagal=int(b["gagal_persepsi"]), frac_cocok=b.get("frac_cocok", ""))
        for k in SKOR:
            for suf, jj in (("", j1), ("_dini", j2)):
                idx = jj.get(b["id"], np.array([], int))
                v = s[k][idx] if len(idx) else np.array([np.nan])
                r[k + suf] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        baris.append(r)
    # sampel frame untuk AUROC-OOD (1 dari 10 langkah)
    fr = {k: [float(x) if np.isfinite(x) else None for x in s[k][::10]] for k in SKOR}
    hasil = dict(lintasan=baris, frame=fr)
    with open(cp, "w") as f:
        json.dump(hasil, f)
    return hasil


# ---------------------------------------------------------------- metrik
def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    from_rank = _rank(s)
    return float((from_rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _rank(s):
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    ss = s[o]
    i = 0
    while i < len(ss):                                         # rata-rata peringkat untuk nilai kembar
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return r


def fpr95(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    thr = np.quantile(s[y == 1], 0.05)                          # 95% kegagalan tertangkap
    return float((s[y == 0] >= thr).mean())


def boot_ci(y, s, grup, n, seed=0):
    rng = np.random.default_rng(seed)
    y, s, grup = np.asarray(y), np.asarray(s, dtype=float), np.asarray(grup)
    ug = np.unique(grup)
    idx = {g: np.where(grup == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        v = auroc(y[ii], s[ii])
        if v == v:
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)] if vals else None


# ---------------------------------------------------------------- utama
def main():
    runs = daftar_run()
    if "ID0_t1_konstan" not in runs:
        sys.exit("Folder ID0_t1_konstan π_Dika tidak ditemukan di %s" % LOGDIR)
    log("%d kondisi: %s" % (len(runs), ", ".join(sorted(runs))))

    # 1) fit acuan Mahalanobis di ID0 seed 0–14
    p_maha = os.path.join(CACHE, "_mahalanobis.npz")
    maha = Mahalanobis()
    if os.path.exists(p_maha):
        z = np.load(p_maha)
        maha.mu, maha.P, maha.n = z["mu"], z["P"], int(z["n"])
    else:
        X = []
        for nama, seed, run in episode_di(runs["ID0_t1_konstan"]):
            if seed in SEED_FIT:
                f = np.load(os.path.join(run, "persepsi_%s.npz" % nama))["fitur"]
                X.append(f[::a.subsampel_fit])
        maha.fit(np.concatenate(X))
        np.savez(p_maha, mu=maha.mu, P=maha.P, n=maha.n)
    log("Mahalanobis: fit dari %d frame ID0 seed 0–14" % maha.n)

    # 2) skor semua episode
    semua, frame = [], {}
    for kond in sorted(runs):
        eps = episode_di(runs[kond])
        log("%s: %d episode" % (kond, len(eps)))
        for nama, seed, run in eps:
            if kond == "ID0_t1_konstan" and seed in SEED_FIT:
                continue
            h = proses_episode(kond, run, nama, seed, maha)
            if h is None:
                continue
            semua += h["lintasan"]
            for k in SKOR:
                frame.setdefault(kond, {}).setdefault(k, []).extend(v for v in h["frame"][k] if v is not None)

    with open(os.path.join(a.out, "per_lintasan.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(semua[0].keys()))
        w.writeheader()
        w.writerows(semua)

    # 3) AUROC-kegagalan per lintasan
    y = np.array([r["gagal"] for r in semua])
    grup = np.array(["%s|%s" % (r["kondisi"], r["episode"]) for r in semua])
    kond_arr = np.array([r["kondisi"] for r in semua])
    hasil = dict(n_lintasan=len(semua), n_gagal=int(y.sum()), kegagalan={}, per_kondisi={}, ood={},
                 catatan="unit = lintasan lubang; CI 95% bootstrap per episode; ID0 seed 0–14 hanya untuk fit")
    for k in SKOR:
        for suf in ("", "_dini"):
            s = np.array([r[k + suf] if r[k + suf] is not None else np.nan for r in semua], dtype=float)
            hasil["kegagalan"][k + suf] = dict(auroc=round(auroc(y, s), 3), ci=boot_ci(y, s, grup, a.n_boot),
                                               fpr95=round(fpr95(y, s), 3))
            # dalam kondisi: memisahkan "mendeteksi kondisi" dari "memprediksi kegagalan"
            per, bobot = {}, []
            for kd in np.unique(kond_arr):
                m = kond_arr == kd
                n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
                if n1 >= 5 and n0 >= 5:
                    v = auroc(y[m], s[m])
                    per[kd] = dict(auroc=round(v, 3), n_gagal=n1, n_ok=n0)
                    bobot.append((v, min(n1, n0)))
            hasil["per_kondisi"][k + suf] = per
            if bobot:
                v, wt = np.array(bobot).T
                hasil["kegagalan"][k + suf]["auroc_dalam_kondisi_rerata"] = round(float(np.average(v, weights=wt)), 3)

    # 4) AUROC-OOD per frame: ID0 (seed 15–29) vs tiap kondisi
    for kd in sorted(frame):
        if kd == "ID0_t1_konstan":
            continue
        hasil["ood"][kd] = {}
        for k in SKOR:
            s0, s1 = frame["ID0_t1_konstan"][k], frame[kd][k]
            hasil["ood"][kd][k] = round(auroc(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]), 3)

    with open(os.path.join(a.out, "auroc.json"), "w") as f:
        json.dump(hasil, f, indent=1)
    tulis_laporan(hasil)
    log("SELESAI → %s" % a.out)


def tulis_laporan(h):
    L = ["# #29 Monitor persepsi offline — hasil otomatis", "",
         "Dibuat %s oleh monitor_persepsi.py. %d lintasan lubang berlabel, %d gagal persepsi (%.1f%%)."
         % (time.strftime("%Y-%m-%d %H:%M"), h["n_lintasan"], h["n_gagal"], 100 * h["n_gagal"] / max(1, h["n_lintasan"])),
         "", "## AUROC-kegagalan per lintasan (target Bimbingan 1: ≥ 0,85)", "",
         "| Skor | AUROC [CI 95%] | FPR@95 | AUROC dalam kondisi (rerata) | Dini 8–15 m |", "|---|---|---|---|---|"]
    for k in SKOR:
        g, d = h["kegagalan"][k], h["kegagalan"][k + "_dini"]
        L.append("| %s | %.3f %s | %.3f | %s | %.3f |" % (k, g["auroc"], g["ci"], g["fpr95"],
                                                         g.get("auroc_dalam_kondisi_rerata", "—"), d["auroc"]))
    L += ["", "AUROC gabungan bisa tinggi hanya karena skor mengenali KONDISI yang sering gagal. Kolom \"dalam kondisi\" "
          "menguji apakah skor juga membedakan lintasan gagal vs berhasil di kondisi yang sama. Kalau kolom ini ≈ 0,5, "
          "monitor adalah detektor kondisi, bukan prediktor kegagalan: tulis begitu di Bab IV.", "",
          "## AUROC-OOD per frame (ID0 seed 15–29 vs kondisi)", "", "| Kondisi | " + " | ".join(SKOR) + " |",
          "|---|" + "---|" * len(SKOR)]
    for kd, v in h["ood"].items():
        L.append("| %s | %s |" % (kd, " | ".join("%.3f" % v[k] for k in SKOR)))
    L += ["", "## Belum", "", "- Pembanding kecerahan citra: citra tidak disimpan di #28. Perlu kolom kecerahan di logger "
          "(runner) lalu run ulang sebagian kondisi, atau dihitung dari run video #45.",
          "- Analisis sensitivitas ambang label (FRAKSI_MIN 0,3/0,5/0,7) dari kolom frac_cocok di per_lintasan.csv."]
    with open(os.path.join(a.out, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
