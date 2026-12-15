"""
kepala_risiko.py — [#30 opsi B, 15 Des 2026] Kepala risiko: model kecil yang memprediksi bahaya dalam 2 s ke depan
dari informasi yang tersedia saat berkendara. π_Dika TIDAK diubah; ini monitor di sampingnya. Murni numpy, CPU.

Fitur per langkah (tanpa cuaca/korupsi/kode skenario, tanpa posisi x di sepanjang jalan agar tidak menghafal peta):
  state agen tanpa collision_n (9), Q (3) dan margin-Q, deteksi (n_det, conf_top),
  odometri kendaraan yang TIDAK dilihat agen: y (posisi lateral), yaw, v_kmh, steer, kecepatan lateral dy/dt,
  laju yaw dyaw/dt, perubahan y dan yaw dalam 0,5 s terakhir.
Label (cache 15_monitor_keputusan/hasil/cache): kontak_H, gagal_H (horizon 2 s).

Dua evaluasi, data uji SAMA (seed 15–29 semua kondisi):
  E1 "tata letak baru"     latih seed 0–11 semua kondisi (validasi 12–14)
  E2 "kondisi tak dikenal" latih HANYA nominal: ID0 + REG t1 seed 0–11 (validasi 12–14). Ini klaim utama:
                           saat dipakai, kondisi off-nominal tidak diketahui sebelumnya.
Pembanding pada data uji yang sama: energi-Q, max-Q.

    python kepala_risiko.py fitur --maks_detik 160    # bangun cache fitur (diulang sampai selesai)
    python kepala_risiko.py latih                     # latih + evaluasi → hasil_risiko/
    python kepala_risiko.py analisis                  # pembanding aturan, ablasi fitur, ambang → hasil_risiko/analisis.*
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.normpath(os.path.join(DIR, "..", "12_lingkungan", "log_skenario"))
CACHE_LABEL = os.path.join(DIR, "hasil", "cache")
OUT = os.path.join(DIR, "hasil_risiko")
CACHE_F = os.path.join(OUT, "fitur")
NAMA_F = (["s%d" % i for i in range(9)] + ["q0", "q1", "q2", "q_margin", "n_det", "conf_top",
          "y", "yaw", "v_kmh", "steer", "dy_dt", "dyaw_dt", "dy_05s", "dyaw_05s"])
LABEL = ["kontak_H", "gagal_H"]
NOMINAL = {"ID0_t1_konstan", "REG_t1_konstan"}
KELOMPOK = {"A": "persepsi", "E1": "persepsi", "C": "keputusan", "D": "keputusan", "E2": "keputusan",
            "ID0": "nominal", "REG": "regresi"}

ap = argparse.ArgumentParser()
ap.add_argument("perintah", choices=["fitur", "latih", "analisis"])
ap.add_argument("--maks_detik", type=float, default=0)
ap.add_argument("--sub_latih", type=int, default=2)
ap.add_argument("--sub_uji", type=int, default=5)
ap.add_argument("--epoch", type=int, default=6)
ap.add_argument("--n_boot", type=int, default=200)
a = ap.parse_args()
os.makedirs(CACHE_F, exist_ok=True)


def log(m):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kelompok(k):
    p = k.split("_")[0]
    return KELOMPOK.get(p, KELOMPOK.get(p[0], "lain"))


def episode_semua():
    out = []
    for d in sorted(glob.glob(os.path.join(LOGDIR, "2026*_grid_Epic"))):
        kond = os.path.basename(d)[16:-len("_grid_Epic")]
        with open(os.path.join(d, "ringkasan_episode.csv")) as f:
            for r in csv.DictReader(f):
                out.append((kond, "ep%03d_seed%s" % (int(r["episode"]), r["seed"]), int(r["seed"]), d))
    return out


def sudut(d):
    return (d + 180.0) % 360.0 - 180.0


def bangun_fitur():
    t0 = time.time()
    for kond, nama, seed, run in episode_semua():
        cp = os.path.join(CACHE_F, "%s__%s.npz" % (kond, nama))
        pl = os.path.join(CACHE_LABEL, "%s__%s.npz" % (kond, nama))
        if os.path.exists(cp) or not os.path.exists(pl):
            continue
        with open(os.path.join(run, "langkah_%s.csv" % nama)) as f:
            rows = list(csv.DictReader(f))
        g = lambda k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
        lb = np.load(pl)
        T = min(len(rows), len(lb["kontak_H"]))
        y, yaw = g("y")[:T], g("yaw")[:T]
        dy = np.r_[0, np.diff(y)] / 0.05
        dyaw = np.r_[0, sudut(np.diff(yaw))] / 0.05
        y10 = np.r_[np.full(10, y[0]), y[:-10]] if T > 10 else np.full(T, y[0])
        w10 = np.r_[np.full(10, yaw[0]), yaw[:-10]] if T > 10 else np.full(T, yaw[0])
        kol = [g("s%d" % i)[:T] for i in range(10)] + [g("q%d" % i)[:T] / 100 for i in range(3)]
        kol += [g("q_margin")[:T] / 100, g("n_det")[:T], np.nan_to_num(g("conf_top")[:T]), y, sudut(yaw),
                g("v_kmh")[:T], g("steer")[:T], dy, dyaw, y - y10, sudut(yaw - w10)]
        X = np.stack(kol, 1).astype(np.float32)
        np.savez(cp, X=X, kontak_H=lb["kontak_H"][:T], gagal_H=lb["gagal_H"][:T],
                 energi_q=lb["energi_q"][:T], max_q=lb["max_q"][:T])
        if a.maks_detik and time.time() - t0 > a.maks_detik:
            log("fitur: berhenti karena --maks_detik (%d file); jalankan lagi" % len(os.listdir(CACHE_F)))
            return
    log("fitur: SELESAI (%d episode)" % len(os.listdir(CACHE_F)))


# ------------------------------------------------------------------ model
class MLP:
    """Fitur → 64 ReLU → 1 logit. Adam, BCE berbobot kelas."""
    def __init__(self, d, seed=0):
        r = np.random.default_rng(seed)
        self.P = [r.normal(0, np.sqrt(2 / d), (d, 64)).astype(np.float32), np.zeros(64, np.float32),
                  r.normal(0, np.sqrt(1 / 64), (64, 1)).astype(np.float32), np.zeros(1, np.float32)]
        self.m = [np.zeros_like(p) for p in self.P]; self.v = [np.zeros_like(p) for p in self.P]; self.t = 0

    def maju(self, X):
        h = np.maximum(X @ self.P[0] + self.P[1], 0)
        return (h @ self.P[2] + self.P[3])[:, 0], h

    def latih_batch(self, X, y, w, lr=1e-3):
        z, h = self.maju(X)
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = ((p - y) * w / w.sum())[:, None].astype(np.float32)
        gh = (g @ self.P[2].T) * (h > 0)
        G = [X.T @ gh, gh.sum(0), h.T @ g, g.sum(0)]
        self.t += 1
        for i, (p_, g_) in enumerate(zip(self.P, G)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g_
            self.v[i] = 0.999 * self.v[i] + 0.001 * g_ * g_
            p_ -= lr * (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)

    def skor(self, X):
        return self.maju(X)[0]


def auroc(y, s):
    m = np.isfinite(s) & (y >= 0); y, s = y[m], s[m]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if not n1 or not n0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)   # peringkat rata-rata untuk nilai kembar
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fpr95(y, s):
    m = np.isfinite(s) & (y >= 0); y, s = y[m], s[m]
    if not (y == 1).any() or not (y == 0).any():
        return float("nan")
    return float((s[y == 0] >= np.quantile(s[y == 1], 0.05)).mean())


def boot(eps, lab, key, n, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        ii = rng.integers(0, len(eps), len(eps))
        v = auroc(np.concatenate([eps[i][lab] for i in ii]), np.concatenate([eps[i][key] for i in ii]))
        if v == v:
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def muat(filter_, sub):
    out = []
    for f in sorted(glob.glob(os.path.join(CACHE_F, "*.npz"))):
        kond, nama = os.path.basename(f)[:-4].split("__")
        seed = int(nama.split("seed")[1])
        if filter_(kond, seed):
            z = dict(np.load(f))
            g = z["gagal_H"].copy()
            g[max(0, len(g) - 10):] = -1          # peringatan < 0,5 s sebelum gagal tidak berguna untuk MRM: dibuang
            z["gagal_H"] = g
            z["X"] = np.delete(z["X"], 9, axis=1)   # collision_n = tabrakan SUDAH terjadi, bukan prediksi: dibuang
            out.append(dict(kond=kond, nama=nama, **{k: v[::sub] for k, v in z.items()}))
    return out


def latih_model(tr, va, lab, seed=0):
    X = np.concatenate([e["X"] for e in tr]); y = np.concatenate([e[lab] for e in tr]).astype(np.float32)
    m = (y >= 0) & np.isfinite(X).all(1); X, y = X[m], y[m]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xv = np.concatenate([e["X"] for e in va]); yv = np.concatenate([e[lab] for e in va])
    mv = (yv >= 0) & np.isfinite(Xv).all(1); Xv, yv = (Xv[mv] - mu) / sd, yv[mv]
    X = (X - mu) / sd
    pos = max(y.mean(), 1e-4); w = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)).astype(np.float32)
    rng = np.random.default_rng(seed); net = MLP(X.shape[1], seed); terbaik = (-1, None, 0)
    for ep in range(a.epoch):
        o = rng.permutation(len(X))
        for i in range(0, len(o), 1024):
            b = o[i:i + 1024]; net.latih_batch(X[b], y[b], w[b])
        v = auroc(yv, net.skor(Xv))
        if v > terbaik[0]:
            terbaik = (v, [p.copy() for p in net.P], ep + 1)
    net.P = terbaik[1]
    return net, mu, sd, dict(n_latih=int(len(X)), pos_latih=round(float(pos), 4), auroc_val=round(terbaik[0], 3),
                             epoch_terbaik=terbaik[2])


def latih_dan_uji():
    uji = muat(lambda k, s: s >= 15, a.sub_uji)
    hasil = dict(dibuat=time.strftime("%Y-%m-%d %H:%M"), fitur=NAMA_F, n_ep_uji=len(uji), evaluasi={})
    for nama_e, f_tr in (("E1_tata_letak_baru", lambda k, s: s < 12), ("E2_kondisi_tak_dikenal", lambda k, s: s < 12 and k in NOMINAL)):
        f_va = (lambda k, s: 12 <= s < 15) if nama_e.startswith("E1") else (lambda k, s: 12 <= s < 15 and k in NOMINAL)
        tr, va = muat(f_tr, a.sub_latih), muat(f_va, a.sub_latih)
        for lab in LABEL:
            net, mu, sd, info = latih_model(tr, va, lab)
            key = "risiko_%s_%s" % (nama_e[:2], lab)
            for e in uji:
                X = e["X"]; s = np.full(len(X), np.nan, np.float32); ok = np.isfinite(X).all(1)
                s[ok] = net.skor((X[ok] - mu) / sd); e[key] = s
            np.savez(os.path.join(OUT, "model_%s.npz" % key), *net.P, mu=mu, sd=sd)
            hasil["evaluasi"][key] = dict(info, **ringkas(uji, lab, key))
            log("%s %s: %s" % (nama_e, lab, hasil["evaluasi"][key]["gabungan"]))
    # E3 leave-one-group-out: latih tanpa kelompok G (termasuk nominal), uji hanya kelompok G
    tr_all, va_all = muat(lambda k, s: s < 12, a.sub_latih), muat(lambda k, s: 12 <= s < 15, a.sub_latih)
    for G in ("persepsi", "keputusan"):
        uG = [e for e in uji if kelompok(e["kond"]) == G]
        for lab in LABEL:
            net, mu, sd, info = latih_model([e for e in tr_all if kelompok(e["kond"]) != G],
                                            [e for e in va_all if kelompok(e["kond"]) != G], lab)
            key = "risiko_E3_tanpa_%s_%s" % (G, lab)
            for e in uG:
                X = e["X"]; sc = np.full(len(X), np.nan, np.float32); ok = np.isfinite(X).all(1)
                sc[ok] = net.skor((X[ok] - mu) / sd); e[key] = sc
            r = ringkas(uG, lab, key)
            hasil["evaluasi"][key] = dict(info, gabungan=r["gabungan"])
            log("E3 tanpa %s %s: %s" % (G, lab, r["gabungan"]))
    for lab in LABEL:
        for key in ("energi_q", "max_q"):
            hasil["evaluasi"]["pembanding_%s_%s" % (key, lab)] = ringkas(uji, lab, key)
    with open(os.path.join(OUT, "hasil.json"), "w") as f:
        json.dump(hasil, f, indent=1)
    laporan(hasil)


def ringkas(uji, lab, key):
    y = np.concatenate([e[lab] for e in uji]); s = np.concatenate([e[key] for e in uji])
    r = dict(gabungan=dict(auroc=round(auroc(y, s), 3), ci=boot(uji, lab, key, a.n_boot), fpr95=round(fpr95(y, s), 3)),
             per_kelompok={})
    for kel in sorted({kelompok(e["kond"]) for e in uji}):
        ee = [e for e in uji if kelompok(e["kond"]) == kel]
        r["per_kelompok"][kel] = round(auroc(np.concatenate([e[lab] for e in ee]), np.concatenate([e[key] for e in ee])), 3)
    return r


def laporan(h):
    kels = ["keputusan", "nominal", "persepsi", "regresi"]
    L = ["# Kepala risiko (#30 opsi B) — hasil otomatis", "", "Dibuat %s. Uji: seed 15–29 semua kondisi (%d episode). "
         "E2 = latih hanya nominal (klaim utama)." % (h["dibuat"], h["n_ep_uji"]), ""]
    for lab in LABEL:
        L += ["## %s" % lab, "", "| Skor | AUROC [CI 95%%] | FPR@95 | %s |" % " | ".join(kels), "|---|---|---|" + "---|" * len(kels)]
        for key in ("risiko_E2_" + lab, "risiko_E1_" + lab, "pembanding_energi_q_" + lab, "pembanding_max_q_" + lab):
            r = h["evaluasi"][key]
            L.append("| %s | %.3f %s | %.3f | %s |" % (key.replace("_" + lab, ""), r["gabungan"]["auroc"], r["gabungan"]["ci"],
                     r["gabungan"]["fpr95"], " | ".join(str(r["per_kelompok"].get(k, "—")) for k in kels)))
        for G in ("persepsi", "keputusan"):
            r = h["evaluasi"]["risiko_E3_tanpa_%s_%s" % (G, lab)]["gabungan"]
            L.append("| E3 kelompok %s tidak dilatih (uji hanya %s) | %.3f %s | %.3f | | | | |" % (G, G, r["auroc"], r["ci"], r["fpr95"]))
        L.append("")
    L += ["Catatan: E2 gagal_H tidak sah, positif di data nominal terlalu sedikit (tabrakan ID0 hanya beberapa episode, REG t1 nol); "
          "skor terbalik. Fitur collision_n (s9) dibuang (tabrakan yang sudah terjadi, bukan prediksi). gagal_H = 0,5–2 s sebelum tabrakan/keluar jalan."]
    with open(os.path.join(OUT, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------ analisis (15 Des): aturan, ablasi, ambang
Y_MIN, Y_DINDING = 245.55, 252.0          # tepi kiri jalan Dika; dinding kanan efektif (LOG 25 Nov: ±252,0 < ROAD_Y_MAX)
IDX = {n: i for i, n in enumerate(NAMA_F)}
SET_FITUR = {
    "agen (state + Q)": [n for n in NAMA_F if n.startswith("s") or n.startswith("q")],
    "odometri saja": ["y", "yaw", "v_kmh", "steer", "dy_dt", "dyaw_dt", "dy_05s", "dyaw_05s"],
    "semua tanpa Q": [n for n in NAMA_F if not n.startswith("q")],
    "semua": list(NAMA_F),
}


def turunan(X):
    """Besaran fisik untuk aturan sederhana."""
    y, yaw = X[:, IDX["y"]], X[:, IDX["yaw"]]
    d_kiri, d_kanan = y - Y_MIN, Y_DINDING - y
    tepi = np.minimum(d_kiri, d_kanan)
    v_lat = X[:, IDX["dy_dt"]]
    v_ke_tepi = np.where(d_kanan < d_kiri, v_lat, -v_lat)                 # + = bergerak ke tepi terdekat
    tte = np.where(v_ke_tepi > 0.05, tepi / np.maximum(v_ke_tepi, 0.05), 60.0)
    heading = np.minimum(np.abs(yaw), 180 - np.abs(yaw))                 # simpangan dari sumbu jalan (derajat)
    cx, w, h = X[:, IDX["s0"]], X[:, IDX["s2"]], X[:, IDX["s3"]]
    lubang_di_jalur = np.where(np.abs(cx - 0.5) < 0.25, w * h, 0.0)
    return dict(tepi=tepi, tte=tte, heading=heading, laju_yaw=np.abs(X[:, IDX["dyaw_dt"]]), lubang_di_jalur=lubang_di_jalur)


def aturan(X):
    t = turunan(X)
    return {"aturan: jarak ke tepi": -t["tepi"], "aturan: waktu ke tepi (TTE)": -t["tte"],
            "aturan: simpangan arah": t["heading"], "aturan: laju yaw": t["laju_yaw"],
            "aturan: lubang di jalur (kotak YOLO)": t["lubang_di_jalur"]}


def fitur_linear(X):
    t = turunan(X)
    return np.stack([t["tepi"], np.minimum(t["tte"], 60), t["heading"], t["laju_yaw"], t["lubang_di_jalur"],
                     X[:, IDX["v_kmh"]]], 1).astype(np.float32)


class Logistik:
    def __init__(self, d):
        self.w, self.b = np.zeros(d, np.float32), np.float32(0)

    def latih(self, X, y, wt, epoch=200, lr=0.5):
        for _ in range(epoch):
            p = 1 / (1 + np.exp(-np.clip(X @ self.w + self.b, -30, 30)))
            g = (p - y) * wt / wt.sum()
            self.w -= lr * (X.T @ g); self.b -= lr * g.sum()

    def skor(self, X):
        return X @ self.w + self.b


def _xy(E, lab, fn=lambda X: X):
    X = np.concatenate([fn(e["X"]) for e in E]); y = np.concatenate([e[lab] for e in E]).astype(np.float32)
    m = (y >= 0) & np.isfinite(X).all(1)
    return X[m], y[m]


def _bobot(y):
    pos = max(y.mean(), 1e-4)
    return np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)).astype(np.float32)


def _skor_episode(E, key, fn):
    for e in E:
        X = e["X"]; sc = np.full(len(X), np.nan, np.float32); ok = np.isfinite(X).all(1)
        if ok.any():
            sc[ok] = fn(X[ok])
        e[key] = sc


def analisis():
    t0 = time.time()
    tr_all, va_all = muat(lambda k, s: s < 12, a.sub_latih), muat(lambda k, s: 12 <= s < 15, a.sub_latih)
    uji = muat(lambda k, s: s >= 15, a.sub_uji)
    skema = {"E1 tata letak baru": (lambda e: True, uji),
             "E3 kelompok keputusan tidak dilatih": (lambda e: kelompok(e["kond"]) != "keputusan",
                                                      [e for e in uji if kelompok(e["kond"]) == "keputusan"])}
    H = dict(dibuat=time.strftime("%Y-%m-%d %H:%M"), aturan={}, linear={}, ablasi={}, ambang={})
    # 1) aturan tanpa pelatihan (dievaluasi di semua data uji, dan di kelompok keputusan saja)
    for nama, (_, U) in skema.items():
        for lab in LABEL:
            for nm in aturan(np.zeros((1, len(NAMA_F)), np.float32)):
                _skor_episode(U, "_a", lambda X, nm=nm: aturan(X)[nm])
                H["aturan"]["%s|%s|%s" % (nama, lab, nm)] = ringkas(U, lab, "_a")["gabungan"]
    log("aturan selesai (%.0f s)" % (time.time() - t0))
    # 2) model linear di atas besaran fisik + 3) ablasi MLP
    for nama, (filt, U) in skema.items():
        tr = [e for e in tr_all if filt(e)]; va = [e for e in va_all if filt(e)]
        for lab in LABEL:
            X, y = _xy(tr, lab, fitur_linear)
            mu, sd = X.mean(0), X.std(0) + 1e-6
            lg = Logistik(X.shape[1]); lg.latih((X - mu) / sd, y, _bobot(y))
            _skor_episode(U, "_l", lambda Z: lg.skor((fitur_linear(Z) - mu) / sd))
            H["linear"]["%s|%s" % (nama, lab)] = dict(ringkas(U, lab, "_l")["gabungan"],
                                                      bobot=dict(zip(["tepi", "tte", "heading", "laju_yaw", "lubang_di_jalur", "v_kmh"],
                                                                     [round(float(v), 3) for v in lg.w])))
            for sn, kol in SET_FITUR.items():
                ii = [IDX[k] for k in kol]
                sub = lambda E: [dict(e, X=e["X"][:, ii]) for e in E]
                net, mu2, sd2, info = latih_model(sub(tr), sub(va), lab)
                _skor_episode(U, "_m", lambda Z: net.skor((Z[:, ii] - mu2) / sd2))
                H["ablasi"]["%s|%s|%s" % (nama, lab, sn)] = ringkas(U, lab, "_m")["gabungan"]
            log("%s %s: linear + ablasi selesai (%.0f s)" % (nama, lab, time.time() - t0))
    # 4) ambang untuk arbiter: model E1 semua fitur, ambang dipilih di validasi, diukur di uji
    for lab in LABEL:
        net, mu, sd, info = latih_model(tr_all, va_all, lab)
        _skor_episode(va_all, "_r", lambda Z: net.skor((Z - mu) / sd))
        _skor_episode(uji, "_r", lambda Z: net.skor((Z - mu) / sd))
        yv = np.concatenate([e[lab] for e in va_all]); sv = np.concatenate([e["_r"] for e in va_all])
        for tpr in (0.8, 0.9):
            thr = float(np.quantile(sv[(yv == 1) & np.isfinite(sv)], 1 - tpr))
            H["ambang"]["%s|TPR_val %.1f" % (lab, tpr)] = _ukur_ambang(uji, lab, thr)
    with open(os.path.join(OUT, "analisis.json"), "w") as f:
        json.dump(H, f, indent=1)
    laporan_analisis(H)
    log("analisis SELESAI (%.0f s)" % (time.time() - t0))


def _ukur_ambang(uji, lab, thr):
    dt = 0.05 * a.sub_uji
    tp = fn = 0; lead = []; palsu_onset = 0; t_nom = 0.0; alarm_palsu_frac = []
    for e in uji:
        y, s = e[lab], e["_r"]
        al = np.nan_to_num(s, nan=-1e9) >= thr
        # kejadian = blok label 1 berurutan; tertangkap bila ada alarm di blok itu
        pos = (y == 1).astype(int); d = np.diff(np.r_[0, pos, 0])
        for b0, b1 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if al[b0:b1].any():
                tp += 1; lead.append((b1 - b0 - np.argmax(al[b0:b1])) * dt)
            else:
                fn += 1
        neg = y == 0
        alarm_palsu_frac.append(al[neg].mean() if neg.any() else 0.0)
        if kelompok(e["kond"]) == "nominal":
            an = al & neg
            palsu_onset += int(np.sum(np.diff(np.r_[0, an.astype(int)]) == 1)); t_nom += neg.sum() * dt
    return dict(ambang=round(thr, 3), kejadian_tertangkap=round(tp / max(1, tp + fn), 3), n_kejadian=tp + fn,
                waktu_peringatan_median_s=round(float(np.median(lead)), 2) if lead else None,
                fraksi_langkah_aman_beralarm=round(float(np.mean(alarm_palsu_frac)), 3),
                alarm_palsu_per_menit_nominal=round(60 * palsu_onset / max(t_nom, 1e-9), 2))


def laporan_analisis(H):
    L = ["# Kepala risiko — pembanding aturan, ablasi, ambang", "", "Dibuat %s. Uji = seed 15–29. AUROC [CI 95%%]." % H["dibuat"], ""]
    for nama in ("E1 tata letak baru", "E3 kelompok keputusan tidak dilatih"):
        L += ["## %s" % nama, "", "| Skor | kontak_H | gagal_H |", "|---|---|---|"]
        f = lambda r: "%.3f %s" % (r["auroc"], r["ci"])
        for nm in aturan(np.zeros((1, len(NAMA_F)), np.float32)):
            L.append("| %s | %s | %s |" % (nm, f(H["aturan"]["%s|kontak_H|%s" % (nama, nm)]), f(H["aturan"]["%s|gagal_H|%s" % (nama, nm)])))
        L.append("| linear di atas besaran fisik | %s | %s |" % (f(H["linear"]["%s|kontak_H" % nama]), f(H["linear"]["%s|gagal_H" % nama])))
        for sn in SET_FITUR:
            L.append("| MLP: %s | %s | %s |" % (sn, f(H["ablasi"]["%s|kontak_H|%s" % (nama, sn)]), f(H["ablasi"]["%s|gagal_H|%s" % (nama, sn)])))
        L.append("")
    L += ["## Ambang (model E1 semua fitur; ambang dari validasi seed 12–14, diukur di uji)", "",
          "| Label | TPR target (val) | kejadian tertangkap (uji) | waktu peringatan median | langkah aman beralarm | alarm palsu/menit (nominal) |",
          "|---|---|---|---|---|---|"]
    for k, r in H["ambang"].items():
        lab, t = k.split("|")
        L.append("| %s | %s | %.3f (n=%d) | %s s | %.3f | %.2f |" % (lab, t.split()[-1], r["kejadian_tertangkap"], r["n_kejadian"],
                 r["waktu_peringatan_median_s"], r["fraksi_langkah_aman_beralarm"], r["alarm_palsu_per_menit_nominal"]))
    with open(os.path.join(OUT, "analisis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"fitur": bangun_fitur, "latih": latih_dan_uji, "analisis": analisis}[a.perintah]()
