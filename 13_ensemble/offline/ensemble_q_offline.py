"""
ensemble_q_offline.py — [#26 opsi A, Bimbingan 2 10 Des 2026] Ensemble Q offline untuk π_Dika.

π_Dika tetap perencana. Lima kepala Q dilatih OFFLINE dari log π_Dika (matriks #28) dengan fitted Q evaluation
(FQE, evaluasi kebijakan): target y = r + γ(1−done)·Q_target(s', a'), a' = aksi π_Dika yang tercatat di langkah
berikutnya. Keragaman: bootstrap per transisi (Bernoulli 0,5 per kepala) + randomized prior (Osband 2018).
Sinyal monitor keputusan: U(s) = simpangan baku antar kepala dari Q_k(s, a_π). Murni numpy, CPU, tanpa CARLA.

Data: LATIH = ID0 seed 0–14 + REG t1 (cerah). UJI-ID = ID0 seed 15–29. OD = semua kondisi lain.
Kriteria Gate 2 dibaca dari KRITERIA_GATE2.json (harus ditetapkan SEBELUM pelatihan; tanggal dicatat).

    python ensemble_q_offline.py latih            # lanjut otomatis dari checkpoint (aman dihentikan kapan saja)
    python ensemble_q_offline.py evaluasi         # skor U per langkah + uji Gate 2 → hasil/
    python ensemble_q_offline.py latih --langkah 2000 --out /tmp/uji   # uji cepat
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
LOGDIR = os.path.normpath(os.path.join(DIR, "..", "..", "12_lingkungan", "log_skenario"))
KOL_S = ["s%d" % i for i in range(10)]

ap = argparse.ArgumentParser()
ap.add_argument("perintah", choices=["latih", "evaluasi"])
ap.add_argument("--K", type=int, default=5)
ap.add_argument("--langkah", type=int, default=150_000, help="langkah gradien per kepala")
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.99, help="sama dengan DQN Dika")
ap.add_argument("--skala_r", type=float, default=100.0, help="reward dibagi ini saat latih (−300/+800 → −3/+8)")
ap.add_argument("--beta", type=float, default=1.0, help="bobot prior acak (satuan reward terskala)")
ap.add_argument("--target_tiap", type=int, default=2000)
ap.add_argument("--simpan_tiap", type=int, default=5000)
ap.add_argument("--maks_detik", type=float, default=0, help="berhenti rapi setelah n detik (0 = tanpa batas)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(DIR, "hasil"))
ap.add_argument("--hanya_skor", action="store_true", help="evaluasi: hitung U per episode saja, tanpa uji Gate 2")
ap.add_argument("--kondisi_eval", nargs="*", default=None, help="batasi evaluasi ke kondisi ini (uji cepat)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def log(m):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    with open(os.path.join(a.out, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------ data
def daftar_run():
    per = {}                     # sama dengan 14_monitor_persepsi: semua folder grid π_Dika, digabung per kondisi
    for d in sorted(glob.glob(os.path.join(LOGDIR, "2026*_grid_Epic"))):
        per.setdefault(os.path.basename(d)[16:-len("_grid_Epic")], []).append(d)
    return per


def muat_episode(run, nama):
    with open(os.path.join(run, "langkah_%s.csv" % nama)) as f:
        rows = list(csv.DictReader(f))
    S = np.array([[float(r[k]) for k in KOL_S] for r in rows], np.float32)
    A = np.array([int(float(r["aksi"])) for r in rows], np.int64)
    R = np.array([float(r["reward"]) for r in rows], np.float32)
    D = np.array([int(float(r["done"])) for r in rows], np.float32)
    D[-1] = 1.0                                            # episode berakhir (termasuk maks_langkah)
    return S, A, R, D


def episode_di(run):
    with open(os.path.join(run, "ringkasan_episode.csv")) as f:
        return [("ep%03d_seed%s" % (int(r["episode"]), r["seed"]), int(r["seed"])) for r in csv.DictReader(f)]


def bagian(kond, seed):
    if kond == "ID0_t1_konstan":
        return "latih" if seed < 15 else "uji_id"
    if kond == "REG_t1_konstan":
        return "latih"
    return "od"


def kumpulkan(hanya=None):
    out = []
    for kond, runs in sorted(daftar_run().items()):
        for run in runs:
          for nama, seed in episode_di(run):
            b = bagian(kond, seed)
            if hanya and b not in hanya:
                continue
            if os.path.exists(os.path.join(run, "langkah_%s.csv" % nama)):
                out.append((kond, nama, seed, b, run))
    return out


def transisi(eps):
    Ss, As, Rs, S2s, A2s, Ds = [], [], [], [], [], []
    for kond, nama, seed, b, run in eps:
        S, A, R, D = muat_episode(run, nama)
        Ss.append(S); As.append(A); Rs.append(R); Ds.append(D)
        S2s.append(np.vstack([S[1:], S[-1:]])); A2s.append(np.r_[A[1:], A[-1:]])
    return [np.concatenate(x) for x in (Ss, As, Rs, S2s, A2s, Ds)]


# ------------------------------------------------------------------ MLP numpy (arsitektur = jaringan Dika 128-128-64)
UK = [10, 128, 128, 64, 3]


def init_mlp(rng):
    return [(rng.normal(0, np.sqrt(2.0 / i), (i, o)).astype(np.float32), np.zeros(o, np.float32))
            for i, o in zip(UK[:-1], UK[1:])]


def maju(P, X, simpan=False):
    h, cache = X, []
    for i, (W, b) in enumerate(P):
        z = h @ W + b
        cache.append(h)
        h = np.maximum(z, 0) if i < len(P) - 1 else z
    return (h, cache) if simpan else h


def mundur(P, cache, g):
    grads = [None] * len(P)
    for i in reversed(range(len(P))):
        W, _ = P[i]
        h = cache[i]
        grads[i] = (h.T @ g, g.sum(0))
        if i:
            g = (g @ W.T) * (cache[i] > 0)
    return grads


class Adam:
    def __init__(self, P, lr):
        self.lr, self.t = lr, 0
        self.m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in P]
        self.v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in P]

    def langkah(self, P, G, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i, ((W, b), (gW, gb)) in enumerate(zip(P, G)):
            for j, (p, g) in enumerate(((W, gW), (b, gb))):
                m = self.m[i][j]; v = self.v[i][j]
                m *= b1; m += (1 - b1) * g
                v *= b2; v += (1 - b2) * g * g
                p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + eps)


def norm_stat(S):
    mu, sd = S.mean(0), S.std(0)
    sd[sd < 1e-6] = 1.0
    return mu, sd


# ------------------------------------------------------------------ latih
def latih():
    ck = os.path.join(a.out, "checkpoint.npz")
    eps = kumpulkan({"latih"})
    S, A, R, S2, A2, D = transisi(eps)
    R = R / a.skala_r
    N = len(S)
    if os.path.exists(ck):
        z = np.load(ck, allow_pickle=True)
        st = z["state"].item()
        log("lanjut dari checkpoint langkah %d" % st["langkah"])
    else:
        rng = np.random.default_rng(a.seed)
        mu, sd = norm_stat(S)
        st = dict(langkah=0, mu=mu, sd=sd, N=N, konfig=vars(a).copy(),
                  kepala=[init_mlp(rng) for _ in range(a.K)], prior=[init_mlp(rng) for _ in range(a.K)],
                  masker=(rng.random((a.K, N)) < 0.5), rng=rng.bit_generator.state,
                  episode=[(e[0], e[1]) for e in eps])
        st["target"] = [[(W.copy(), b.copy()) for W, b in P] for P in st["kepala"]]
        log("mulai: %d transisi dari %d episode LATIH, K=%d" % (N, len(eps), a.K))
    if st["N"] != N:
        sys.exit("Jumlah transisi berubah (%d vs %d). Hapus checkpoint untuk mulai ulang." % (st["N"], N))
    rng = np.random.default_rng()
    rng.bit_generator.state = st["rng"]
    Xs, X2s = (S - st["mu"]) / st["sd"], (S2 - st["mu"]) / st["sd"]
    opt = st.get("opt") or [Adam(P, a.lr) for P in st["kepala"]]
    idx_k = [np.where(m)[0] for m in st["masker"]]
    t0, rugi = time.time(), [[] for _ in range(a.K)]
    while st["langkah"] < a.langkah:
        for k in range(a.K):
            ii = idx_k[k][rng.integers(0, len(idx_k[k]), a.batch)]
            x, x2 = Xs[ii], X2s[ii]
            q2 = maju(st["target"][k], x2) + a.beta * maju(st["prior"][k], x2)
            y = R[ii] + a.gamma * (1 - D[ii]) * q2[np.arange(a.batch), A2[ii]]
            q, cache = maju(st["kepala"][k], x, simpan=True)
            qa = q[np.arange(a.batch), A[ii]] + a.beta * maju(st["prior"][k], x)[np.arange(a.batch), A[ii]]
            e = np.clip(qa - y, -1.0, 1.0)                 # Huber
            g = np.zeros_like(q)
            g[np.arange(a.batch), A[ii]] = e / a.batch
            opt[k].langkah(st["kepala"][k], mundur(st["kepala"][k], cache, g))
            rugi[k].append(float(np.mean(np.minimum(np.abs(qa - y), 1) ** 2)))
        st["langkah"] += 1
        if st["langkah"] % a.target_tiap == 0:
            st["target"] = [[(W.copy(), b.copy()) for W, b in P] for P in st["kepala"]]
        stop = a.maks_detik and time.time() - t0 > a.maks_detik
        if st["langkah"] % a.simpan_tiap == 0 or st["langkah"] >= a.langkah or stop:
            st["rng"], st["opt"] = rng.bit_generator.state, opt
            np.savez(ck + ".tmp.npz", state=np.array(st, dtype=object))
            os.replace(ck + ".tmp.npz", ck)
            log("langkah %d/%d | rugi TD per kepala %s | %.0f langkah/menit" % (
                st["langkah"], a.langkah, " ".join("%.4f" % np.mean(r[-500:]) for r in rugi),
                60 * len(rugi[0]) / max(1, time.time() - t0)))
            if stop:
                log("berhenti karena --maks_detik; jalankan lagi untuk melanjutkan")
                return
    log("LATIH SELESAI")


# ------------------------------------------------------------------ evaluasi
def q_semua(st, S):
    X = (S - st["mu"]) / st["sd"]
    return np.stack([maju(P, X) + st["konfig"]["beta"] * maju(Pr, X) for P, Pr in zip(st["kepala"], st["prior"])])


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    m = np.isfinite(s); y, s = y[m], s[m]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if not n1 or not n0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)   # peringkat rata-rata untuk nilai kembar
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def evaluasi():
    z = np.load(os.path.join(a.out, "checkpoint.npz"), allow_pickle=True)
    st = z["state"].item()
    gam, sk = st["konfig"]["gamma"], st["konfig"]["skala_r"]
    with open(os.path.join(DIR, "KRITERIA_GATE2.json"), encoding="utf-8") as f:
        krit = json.load(f)
    per_kond, uji = {}, dict(q=[], G=[], U=[])
    f_out = open(os.path.join(a.out, "skor_U_per_episode.csv"), "w", newline="")
    w = csv.writer(f_out)
    w.writerow(["kondisi", "episode", "bagian", "langkah", "U_median", "U_p90", "Q_mean_awal"])
    t0 = time.time()
    for kond, nama, seed, b, run in kumpulkan({"uji_id", "od"}):
        if a.kondisi_eval and kond not in a.kondisi_eval:
            continue
        pu = os.path.join(a.out, "U_%s__%s.npy" % (kond, nama))
        if os.path.exists(pu) and b != "uji_id":           # lanjut: skor sudah ada
            qm, U = np.load(pu)
        else:
            S, A, R, D = muat_episode(run, nama)
            Q = q_semua(st, S)                                     # (K, T, 3), satuan terskala
            qa = Q[:, np.arange(len(A)), A]                        # (K, T)
            qm, U = qa.mean(0), qa.std(0)
            np.save(pu, np.stack([qm, U]).astype(np.float32))
            if b == "uji_id":
                G = np.zeros(len(R)); acc = 0.0
                for t in reversed(range(len(R))):
                    acc = R[t] / sk + gam * acc * (1 - D[t]); G[t] = acc
                uji["q"].append(qm); uji["G"].append(G); uji["U"].append(U)
        per_kond.setdefault(kond, []).append(U[::5])
        w.writerow([kond, nama, b, len(U), round(float(np.median(U)), 4), round(float(np.percentile(U, 90)), 4),
                    round(float(qm[0]) * sk, 2)])
        if a.maks_detik and time.time() - t0 > a.maks_detik:
            f_out.close()
            log("evaluasi berhenti karena --maks_detik; jalankan lagi untuk melanjutkan")
            return
    f_out.close()
    if a.hanya_skor:
        log("skor U semua episode selesai (--hanya_skor); uji Gate 2 belum dijalankan")
        return
    if not krit.get("ditetapkan"):
        sys.exit("KRITERIA_GATE2.json belum ditetapkan (isi tanggal persetujuan) — uji Gate 2 tidak dijalankan.")
    q, G, U = (np.concatenate(uji[k]) for k in ("q", "G", "U"))
    hasil = dict(dibuat=time.strftime("%Y-%m-%d %H:%M"), konfig=st["konfig"], langkah=st["langkah"])
    hasil["fit_spearman_Q_vs_G"] = round(spearman(q, G), 3)
    hasil["kalibrasi_spearman_U_vs_galat"] = round(spearman(U, np.abs(q - G)), 3)
    hasil["U_median_id_relatif"] = round(float(np.median(U) / (np.std(G) + 1e-9)), 4)
    s0 = np.concatenate(per_kond["ID0_t1_konstan"])
    hasil["auroc_ood_U"] = {k: round(auroc(np.r_[np.zeros(len(s0)), np.ones(len(np.concatenate(v)))],
                                           np.r_[s0, np.concatenate(v)]), 3)
                            for k, v in sorted(per_kond.items()) if k != "ID0_t1_konstan"}
    kel = [k for k in hasil["auroc_ood_U"] if k.split("_")[0] in krit["kondisi_keputusan"]]
    s1 = np.concatenate([np.concatenate(per_kond[k]) for k in kel]) if kel else np.zeros(0)
    hasil["auroc_ood_U_keputusan"] = round(auroc(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]), 3)
    c = krit["ambang"]
    lulus = {
        "G2.1 fit": hasil["fit_spearman_Q_vs_G"] >= c["fit_spearman_min"],
        "G2.2 tidak runtuh": hasil["U_median_id_relatif"] >= c["U_relatif_min"],
        "G2.3 kalibrasi": hasil["kalibrasi_spearman_U_vs_galat"] >= c["kalibrasi_spearman_min"],
        "G2.4 peka OOD keputusan": hasil["auroc_ood_U_keputusan"] >= c["auroc_ood_keputusan_min"],
    }
    hasil["gate2"] = dict(kriteria_ditetapkan=krit["ditetapkan"], butir=lulus, lulus=all(lulus.values()))
    with open(os.path.join(a.out, "gate2.json"), "w") as f:
        json.dump(hasil, f, indent=1)
    log("Gate 2: %s | %s" % ("LULUS" if hasil["gate2"]["lulus"] else "TIDAK LULUS", lulus))


if __name__ == "__main__":
    latih() if a.perintah == "latih" else evaluasi()
