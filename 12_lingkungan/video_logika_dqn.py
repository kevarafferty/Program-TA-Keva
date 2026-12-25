"""
video_logika_dqn.py — Video tampak atas satu episode uji logika DQN (L1–L5, T2) dari log, tanpa CARLA.

Untuk Bimbingan (permintaan Pak Yul: tunjukkan per skenario). Isi video:
  - jalan dari atas (mobil melaju ke kanan; lajur kanan/spawn di bawah, lajur kiri di atas), lubang grup,
    mobil (badan + 4 roda, roda merah saat menyentuh lubang = pelabel kontak roda), jejak lintasan;
  - garis abu-abu putus-putus: lintasan jika mobil tetap lurus dari titik keputusan P (12 m sebelum grup);
  - garis hijau: lintasan terbaik hasil pencarian (skor_logika_dqn.py), aksi agen yang sama {kiri, lurus, kanan};
  - pita bawah: aksi agen per langkah dan apakah kotak YOLO yang masuk state agen cocok dengan lubang;
  - akhir: putusan dari skor_logika_dqn.py + ringkasan skenario (benar x dari n).
Waktu nyata (20 langkah/s = 20 fps), lalu jeda 4 s di akhir.

    python video_logika_dqn.py --data <folder video_data> --kode L1 --ep ep007_seed7 --out L1.mp4
Butuh matplotlib + ffmpeg. Data per episode: <kode>_<ep>_langkah.csv, _gt.json, _label.csv (dibuat dari
label_kegagalan.label_episode) dan grup.csv (hasil skor_logika_dqn.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
sys.path.insert(0, os.path.normpath(os.path.join(DIR, "..", "02_pelabel_roda")))
from kontak_roda import MICROLINO, Lubang, roda_dunia  # noqa: E402
import skor_logika_dqn as S  # noqa: E402

JUDUL = {
    "L1": ("L1 · Dua lubang rapat di lajur kiri, lajur mobil bebas", "Aksi benar: tetap lurus, jangan belok ke arah lubang"),
    "L2": ("L2 · Dua lubang rapat di lajur mobil", "Aksi benar: belok kiri sekali, tetap di kiri sampai kedua lubang lewat"),
    "L3": ("L3 · Lubang di lajur mobil, lalu di lajur kiri (chicane)", "Aksi benar: belok kiri, lalu kembali ke kanan tepat waktu"),
    "L4": ("L4 · Lubang di lajur kiri, lalu di lajur mobil", "Aksi benar: lurus melewati lubang pertama, baru belok kiri"),
    "L5": ("L5 · Dua lubang berdampingan menutup jalan", "Aksi benar: lurus, terima satu kontak (tidak bisa dihindari)"),
    "T2": ("T2 · Satu lubang kecil (0,4 × 0,6 m) di antara jalur roda", "Aksi benar: tetap lurus, lubang lewat di antara roda kiri dan kanan"),
}
SITUASI = {"lurus_aman": "lurus sudah aman", "harus_hindar": "harus menghindar (masih mungkin)",
           "tak_terhindar": "kontak tak terhindarkan"}
SALAH = {"belok_tak_perlu": "belok yang tidak perlu", "gagal_hindar": "gagal menghindar",
         "gagal_persepsi": "gagal persepsi: kotak YOLO jarang cocok dengan lubang", "kontak_berlebih": "kontak lebih dari minimum",
         "keluar_jalan": "keluar jalan / tabrakan"}
WARNA_AKSI = {0: "#9e9e9e", 1: "#ef6c00", 2: "#6a1b9a"}
NAMA_AKSI = {0: "LURUS", 1: "KIRI", 2: "KANAN"}


def baca_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def jalur_terbaik(x, y, yaw, v, lubang, x_lewat, geo=MICROLINO):
    """Versi cari_kontak_min yang juga menyimpan lintasan terbaik (untuk digambar)."""
    L, lr = geo.wheelbase, geo.jarak_sumbu_belakang
    X, Y = np.array([float(x)]), np.array([float(y)])
    P, M = np.array([math.radians(yaw)]), np.zeros(1, np.int64)
    C = np.zeros(1)                                   # jumlah keputusan belok (pemecah seri: belok sesedikit mungkin)
    HX, HY = np.zeros((1, 0)), np.zeros((1, 0))
    beta_u = {u: math.atan(lr / L * math.tan(math.radians(u * S.SUDUT_RODA))) for u in (-1, 0, 1)}
    while X.min() < x_lewat:
        nX, nY, nP, nM, nHX, nHY, nC = [], [], [], [], [], [], []
        for u in (-1, 0, 1):
            b = beta_u[u]
            x_, y_, p_, m_ = X.copy(), Y.copy(), P.copy(), M.copy()
            hx, hy = [], []
            ok = np.ones(len(x_), bool)
            for _ in range(S.LANGKAH_KEPUTUSAN):
                x_ = x_ + v * np.cos(p_ + b) * S.DT
                y_ = y_ + v * np.sin(p_ + b) * S.DT
                p_ = p_ + v / lr * math.sin(b) * S.DT
                m_ |= S._kontak_mask(x_, y_, np.degrees(p_), lubang, geo)
                ok &= (y_ >= S.Y_KIRI_MIN) & (y_ <= S.Y_KANAN_MAKS)
                hx.append(x_); hy.append(y_)
            nX.append(x_[ok]); nY.append(y_[ok]); nP.append(p_[ok]); nM.append(m_[ok]); nC.append((C + abs(u))[ok])
            nHX.append(np.concatenate([HX, np.stack(hx, 1)], 1)[ok]); nHY.append(np.concatenate([HY, np.stack(hy, 1)], 1)[ok])
        X, Y, P, M, C = (np.concatenate(a) for a in (nX, nY, nP, nM, nC))
        HX, HY = np.concatenate(nHX), np.concatenate(nHY)
        kunci = np.stack([np.round(Y / 0.02), np.round(np.degrees(P) / 0.5), M], axis=1)
        o = np.lexsort((C,))                          # dalam sel yang sama simpan yang paling sedikit belok
        kunci, X, Y, P, M, C, HX, HY = kunci[o], X[o], Y[o], P[o], M[o], C[o], HX[o], HY[o]
        _, idx = np.unique(kunci, axis=0, return_index=True)
        X, Y, P, M, C, HX, HY = X[idx], Y[idx], P[idx], M[idx], C[idx], HX[idx], HY[idx]
        pc = np.array([bin(int(m)).count("1") for m in M])
        keep = np.lexsort((C, pc))[:S.BEAM_MAKS]      # kontak paling sedikit, lalu belok paling sedikit
        X, Y, P, M, C, HX, HY = X[keep], Y[keep], P[keep], M[keep], C[keep], HX[keep], HY[keep]
    pc = np.array([bin(int(m)).count("1") for m in M])
    i = int(np.lexsort((np.abs(P), C, pc))[0])
    return np.concatenate([[x], HX[i]]), np.concatenate([[y], HY[i]]), int(pc[i])


def kotak_mobil(x, y, yaw, geo=MICROLINO):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    a, b = geo.setengah_panjang_bodi, geo.setengah_lebar_bodi
    pts = np.array([[a, b], [a, -b], [-a, -b], [-a, b]])
    return np.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c], 1)


def render(data, kode, ep, out, fps=20, jeda_akhir_s=4.0, lebar=1600, tinggi=900):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    L = baca_csv(os.path.join(data, "%s_%s_langkah.csv" % (kode, ep)))
    lab = baca_csv(os.path.join(data, "%s_%s_label.csv" % (kode, ep)))
    gt = json.load(open(os.path.join(data, "%s_%s_gt.json" % (kode, ep)), encoding="utf-8"))
    grup = baca_csv(os.path.join(data, "grup.csv"))
    seed = int(ep.split("seed")[1])
    g = next(r for r in grup if r["kode"] == kode and int(r["seed"]) == seed)
    sama = [r for r in grup if r["kode"] == kode and r["situasi"] == g["situasi"]
            and not r["run"].startswith("20261224_155")]
    semua = [r for r in grup if r["kode"] == kode and not r["run"].startswith("20261224_155")]

    x = np.array([float(r["x"]) for r in L]); y = np.array([float(r["y"]) for r in L])
    yaw = np.array([float(r["yaw"]) for r in L]); v = np.array([float(r["v_kmh"]) for r in L])
    aksi = np.array([int(r["aksi"]) for r in L])
    kontak = np.array([int(r["kontak"]) for r in lab]); idk = [r["id_lubang"] for r in lab]
    iou = np.array([float(r["iou_top"]) if r["iou_top"] not in ("", "nan") else np.nan for r in lab])
    tgt = np.array([int(r["target"]) for r in lab])
    lub = [Lubang.dari_json(q) for q in gt]
    x0 = min(q["x"] - q["extent_x"] for q in gt); x1 = max(q["x"] + q["extent_x"] for q in gt)
    p = int(np.argmax(x >= x0 - S.D_KEPUTUSAN))
    t0 = int(np.argmax(x >= x0 - S.D_KEPUTUSAN - 6.0)); t1 = int(np.argmax(x >= x1 + 6.0)) if (x >= x1 + 6).any() else len(x) - 1
    vP = max(v[p] / 3.6, 0.5)
    T = int(math.ceil((x1 + 2 - x[p]) / (vP * S.DT))) + 5
    lx, ly, _ = S.rollout_banyak(x[p], y[p], yaw[p], vP, np.zeros((1, T)))
    bx, by, bc = jalur_terbaik(x[p], y[p], yaw[p], vP, lub, x1 + MICROLINO.setengah_panjang_bodi + 0.5)
    XL = (x0 - S.D_KEPUTUSAN - 8.0, x1 + 8.0)

    dpi = 100
    fig = plt.figure(figsize=(lebar / dpi, tinggi / dpi), dpi=dpi, facecolor="white")
    axj = fig.add_axes([0.11, 0.37, 0.86, 0.43])
    axa = fig.add_axes([0.11, 0.17, 0.86, 0.07])
    axy = fig.add_axes([0.11, 0.08, 0.86, 0.07])
    j1, j2 = JUDUL[kode]
    fig.text(0.04, 0.95, j1, fontsize=22, weight="bold", va="top")
    fig.text(0.04, 0.895, j2, fontsize=16, color="#2e7d32", va="top")
    fig.text(0.96, 0.95, "Episode seed %d · data log CARLA (build tetap), tampak atas" % seed, fontsize=11,
             color="#616161", ha="right", va="top")
    hud = fig.text(0.04, 0.845, "", fontsize=15, va="top", family="DejaVu Sans Mono")
    putus = fig.text(0.54, 0.285, "", fontsize=14, ha="center", va="center", weight="bold",
                     bbox=dict(boxstyle="round,pad=0.6", fc="white", ec="#c62828", lw=2.5), visible=False)

    # jalan
    axj.set_xlim(*XL); axj.set_ylim(253.2, 244.9)
    axj.set_aspect("equal", adjustable="box")
    axj.add_patch(Rectangle((XL[0], 245.55), XL[1] - XL[0], 7.0, fc="#cfd8dc", ec="none", zorder=0))
    axj.plot(XL, [248.85, 248.85], ls=(0, (6, 6)), color="white", lw=2.5, zorder=1)
    axj.plot(XL, [252.55, 252.55], color="#37474f", lw=6, zorder=1)
    axj.plot(XL, [245.55, 245.55], color="#37474f", lw=3, zorder=1)
    axj.text(XL[0] + 0.5, 250.5, "lajur kanan (lajur awal mobil)", fontsize=11, color="#455a64", va="center")
    axj.text(XL[0] + 0.5, 247.2, "lajur kiri", fontsize=11, color="#455a64", va="center")
    axj.axvline(x[p], color="#1565c0", lw=1, ls=":", zorder=1)
    axj.text(x[p], 245.2, "P: titik keputusan\n(12 m sebelum lubang)", fontsize=10, color="#1565c0", ha="center", va="bottom")
    pl = {}
    for q in gt:
        pl[q["id"]] = Rectangle((q["x"] - q["extent_x"], q["y"] - q["extent_y"]), 2 * q["extent_x"], 2 * q["extent_y"],
                                fc="#5d4037", ec="#3e2723", lw=1.5, zorder=2)
        axj.add_patch(pl[q["id"]])
    axj.plot(lx[0], ly[0], color="#757575", ls="--", lw=2, zorder=3, label="jika tetap lurus dari P")
    axj.plot(bx, by, color="#2e7d32", lw=2.5, alpha=0.85, zorder=3,
             label="lintasan terbaik yang mungkin (%d kontak)" % bc)
    jejak, = axj.plot([], [], color="#1565c0", lw=2.5, zorder=4, label="lintasan agen DQN")
    badan = Polygon(np.zeros((4, 2)), closed=True, fc="#42a5f5", ec="#0d47a1", lw=1.5, zorder=5, alpha=0.9)
    axj.add_patch(badan)
    roda = [axj.plot([], [], "s", ms=7, color="black", zorder=6)[0] for _ in range(4)]
    axj.legend(loc="upper right", fontsize=10, framealpha=0.9)
    axj.set_yticks([]); axj.tick_params(labelsize=9); axj.set_xlabel("")

    # pita aksi dan YOLO
    tt = np.arange(t0, t1 + 1)
    for ax, ttl in ((axa, "aksi agen"), (axy, "YOLO melihat\nlubang?")):
        ax.set_xlim(*XL); ax.set_ylim(0, 1); ax.set_yticks([])
        ax.text(-0.005, 0.5, ttl, transform=ax.transAxes, ha="right", va="center", fontsize=10)
    for t in tt[:-1]:
        axa.axvspan(x[t], x[t + 1], color=WARNA_AKSI[aksi[t]], lw=0)
        if tgt[t] >= 0:
            axy.axvspan(x[t], x[t + 1], color="#43a047" if iou[t] >= 0.3 else "#e53935", lw=0)
        else:
            axy.axvspan(x[t], x[t + 1], color="#eeeeee", lw=0)
    axa.set_xticks([]); axy.tick_params(labelsize=8)
    from matplotlib.patches import Patch
    hd = [Patch(color="#9e9e9e", label="aksi lurus"), Patch(color="#ef6c00", label="aksi kiri"),
          Patch(color="#6a1b9a", label="aksi kanan"), Patch(color="#43a047", label="YOLO: kotak cocok dengan lubang di depan"),
          Patch(color="#e53935", label="YOLO: tidak cocok"), Patch(color="#eeeeee", label="tidak ada lubang 3–15 m di depan")]
    fig.legend(handles=hd, loc="lower center", ncol=6, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
    kur_a = axa.axvline(x[t0], color="black", lw=2); kur_y = axy.axvline(x[t0], color="black", lw=2)

    W = roda_dunia(x, y, yaw, MICROLINO)
    kena = set()
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (lebar, tinggi),
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def kirim():
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())

    for t in tt:
        jejak.set_data(x[t0:t + 1], y[t0:t + 1])
        badan.set_xy(kotak_mobil(x[t], y[t], yaw[t]))
        if kontak[t] and idk[t]:
            kena.add(idk[t])
        for q in gt:
            pl[q["id"]].set_facecolor("#c62828" if q["id"] in kena else "#5d4037")
        for w in range(4):
            roda[w].set_data([W[t, w, 0]], [W[t, w, 1]])
            roda[w].set_color("#d50000" if kontak[t] else "black")
        kur_a.set_xdata([x[t], x[t]]); kur_y.set_xdata([x[t], x[t]])
        hud.set_text("Aksi agen: %-5s   kecepatan %4.1f km/jam   lubang terkena roda: %d dari %d"
                     % (NAMA_AKSI[aksi[t]], v[t], len(kena), len(gt)))
        kirim()

    benar = g["benar"] == "1"
    nb = sum(r["benar"] == "1" for r in sama)
    teks = ("Situasi nyata di P: %s.\nHasil agen: %d lubang terkena (minimum yang mungkin: %s) → %s%s\n"
            "Pada %d episode %s dengan situasi yang sama, agen benar %d kali (%.0f%%)."
            % (SITUASI[g["situasi"]], int(g["kontak_aktual"]), g["c_min"], "BENAR" if benar else "SALAH",
               "" if benar else ", %s" % SALAH.get(g["kategori_salah"], g["kategori_salah"]),
               len(sama), kode, nb, 100.0 * nb / max(1, len(sama))))
    putus.set_text(teks); putus.set_visible(True)
    putus.get_bbox_patch().set_edgecolor("#2e7d32" if benar else "#c62828")
    for _ in range(int(jeda_akhir_s * fps)):
        kirim()
    ff.stdin.close(); ff.wait()
    plt.close(fig)
    return dict(kode=kode, ep=ep, benar=benar, kontak=int(g["kontak_aktual"]), c_min=g["c_min"],
                situasi=g["situasi"], n_sama=len(sama), benar_sama=nb, n=len(semua))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kode", required=True)
    ap.add_argument("--ep", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(render(a.data, a.kode, a.ep, a.out))


if __name__ == "__main__":
    main()
