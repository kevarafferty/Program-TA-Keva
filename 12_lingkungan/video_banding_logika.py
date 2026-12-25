"""
video_banding_logika.py — Ilustrasi tampak atas DUA episode skenario yang sama berdampingan (atas: episode A,
mis. agen benar; bawah: episode B, mis. agen salah), dari log, tanpa CARLA. Pelengkap video_logika_dqn.py dan
rekaman kamera CARLA (rekam_video_logika.py).

Isi tiap panel: jalan, lubang (merah saat terkena roda), mobil + 4 roda (merah saat kontak), lintasan agen yang
diwarnai menurut aksi (abu-abu lurus, oranye kiri, ungu kanan), garis "jika tetap lurus dari P", dan garis lintasan
terbaik yang mungkin. Kedua panel mulai 6 m sebelum titik keputusan P masing-masing dan berjalan serempak (waktu
nyata, 20 fps); panel yang selesai lebih dulu berhenti di frame terakhir. Akhir: putusan per panel + ringkasan.

    python video_banding_logika.py --a <dir>:<kode>:<ep> --b <dir>:<kode>:<ep> --out L1_banding.mp4 \
        [--grup_semua hasil_analisis/logika_dqn/grup.csv]
<dir> berisi berkas dari siapkan_video_data.py (<kode>_<ep>_langkah.csv, _gt.json, _label.csv, grup.csv).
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
from video_logika_dqn import JUDUL, NAMA_AKSI, SALAH, SITUASI, WARNA_AKSI, baca_csv, jalur_terbaik, kotak_mobil  # noqa: E402


def muat(spek):
    d, kode, ep = spek.rsplit(":", 2)
    pre = os.path.join(d, "%s_%s" % (kode, ep))
    L = baca_csv(pre + "_langkah.csv")
    lab = baca_csv(pre + "_label.csv")
    gt = json.load(open(pre + "_gt.json", encoding="utf-8"))
    seed = int(ep.split("seed")[1])
    g = [r for r in baca_csv(os.path.join(d, "grup.csv")) if r["kode"] == kode and int(r["seed"]) == seed][-1]
    e = dict(kode=kode, ep=ep, seed=seed, gt=gt, g=g)
    for k in ("x", "y", "yaw", "v_kmh"):
        e[k] = np.array([float(r[k]) for r in L])
    e["aksi"] = np.array([int(r["aksi"]) for r in L])
    e["kontak"] = np.array([int(r["kontak"]) for r in lab])
    e["idk"] = [r["id_lubang"] for r in lab]
    x = e["x"]
    x0 = min(q["x"] - q["extent_x"] for q in gt)
    x1 = max(q["x"] + q["extent_x"] for q in gt)
    e["x0"], e["x1"] = x0, x1
    e["p"] = p = int(np.argmax(x >= x0 - S.D_KEPUTUSAN))
    e["t0"] = int(np.argmax(x >= x0 - S.D_KEPUTUSAN - 6.0))
    e["t1"] = int(np.argmax(x >= x1 + 6.0)) if (x >= x1 + 6).any() else len(x) - 1
    vP = max(e["v_kmh"][p] / 3.6, 0.5)
    T = int(math.ceil((x1 + 2 - x[p]) / (vP * S.DT))) + 5
    lx, ly, _ = S.rollout_banyak(x[p], e["y"][p], e["yaw"][p], vP, np.zeros((1, T)))
    e["lurus"] = (lx[0], ly[0])
    bx, by, bc = jalur_terbaik(x[p], e["y"][p], e["yaw"][p], vP, [Lubang.dari_json(q) for q in gt],
                               x1 + MICROLINO.setengah_panjang_bodi + 0.5)
    e["terbaik"] = (bx, by, bc)
    e["W"] = roda_dunia(e["x"], e["y"], e["yaw"], MICROLINO)
    return e


def judul_panel(e, huruf):
    g = e["g"]
    benar = g["benar"] == "1"
    if huruf == "A" and not benar:
        return ("A · percobaan terbaik (tidak ada episode benar) — seed %d" % e["seed"], "#ef6c00")
    return ("%s · %s — seed %d" % (huruf, "agen BENAR" if benar else "agen SALAH", e["seed"]),
            "#2e7d32" if benar else "#c62828")


def putusan(e):
    g = e["g"]
    benar = g["benar"] == "1"
    s = "situasi di P: %s · %s lubang terkena (minimum %s)" % (SITUASI[g["situasi"]], g["kontak_aktual"], g["c_min"])
    if not benar:
        s += " · %s" % SALAH.get(g["kategori_salah"], g["kategori_salah"])
    return s


def render(A, B, out, grup_semua=None, fps=20, jeda_akhir_s=5.0, lebar=1600, tinggi=900):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch, Polygon, Rectangle
    from matplotlib.lines import Line2D

    kode = A["kode"]
    XL = (min(A["x0"], B["x0"]) - S.D_KEPUTUSAN - 8.0, max(A["x1"], B["x1"]) + 8.0)
    dpi = 100
    fig = plt.figure(figsize=(lebar / dpi, tinggi / dpi), dpi=dpi, facecolor="white")
    j1, j2 = JUDUL[kode]
    fig.text(0.04, 0.965, j1, fontsize=21, weight="bold", va="top")
    fig.text(0.04, 0.915, j2, fontsize=15, color="#2e7d32", va="top")
    fig.text(0.96, 0.965, "Perbandingan dua episode · tampak atas dari log CARLA", fontsize=11, color="#616161",
             ha="right", va="top")
    panel = []
    for e, huruf, rect in ((A, "A", [0.04, 0.50, 0.92, 0.31]), (B, "B", [0.04, 0.10, 0.92, 0.31])):
        ax = fig.add_axes(rect)
        ax.set_xlim(*XL); ax.set_ylim(253.0, 245.1); ax.set_aspect("equal", adjustable="box")
        ax.add_patch(Rectangle((XL[0], 245.55), XL[1] - XL[0], 7.0, fc="#cfd8dc", ec="none", zorder=0))
        ax.plot(XL, [248.85, 248.85], ls=(0, (6, 6)), color="white", lw=2.5, zorder=1)
        ax.plot(XL, [252.55, 252.55], color="#37474f", lw=5, zorder=1)
        ax.plot(XL, [245.55, 245.55], color="#37474f", lw=3, zorder=1)
        ax.text(XL[0] + 0.4, 250.5, "lajur kanan", fontsize=10, color="#455a64", va="center")
        ax.text(XL[0] + 0.4, 247.2, "lajur kiri", fontsize=10, color="#455a64", va="center")
        xp = e["x"][e["p"]]
        ax.axvline(xp, color="#1565c0", lw=1, ls=":", zorder=1)
        ax.text(xp, 245.3, "P", fontsize=10, color="#1565c0", ha="center", va="bottom", weight="bold")
        pl = {}
        for q in e["gt"]:
            pl[q["id"]] = Rectangle((q["x"] - q["extent_x"], q["y"] - q["extent_y"]), 2 * q["extent_x"],
                                    2 * q["extent_y"], fc="#5d4037", ec="#3e2723", lw=1.2, zorder=2)
            ax.add_patch(pl[q["id"]])
        ax.plot(*e["lurus"], color="#757575", ls="--", lw=1.8, zorder=3)
        ax.plot(e["terbaik"][0], e["terbaik"][1], color="#2e7d32", lw=2.2, alpha=0.8, zorder=3)
        lc = LineCollection([], linewidths=3.2, zorder=4)
        ax.add_collection(lc)
        badan = Polygon(np.zeros((4, 2)), closed=True, fc="#42a5f5", ec="#0d47a1", lw=1.4, zorder=5, alpha=0.9)
        ax.add_patch(badan)
        roda = [ax.plot([], [], "s", ms=6, color="black", zorder=6)[0] for _ in range(4)]
        ax.set_yticks([]); ax.tick_params(labelsize=8)
        jt, wj = judul_panel(e, huruf)
        fig.text(rect[0], rect[1] + rect[3] + 0.012, jt, fontsize=15, weight="bold", color=wj, va="bottom")
        hud = fig.text(rect[0] + rect[2], rect[1] + rect[3] + 0.012, "", fontsize=12, ha="right", va="bottom",
                       family="DejaVu Sans Mono")
        ver = fig.text(rect[0], rect[1] - 0.035, "", fontsize=12, va="top", color=wj, weight="bold")
        panel.append(dict(e=e, ax=ax, pl=pl, lc=lc, badan=badan, roda=roda, hud=hud, ver=ver, kena=set()))
    hd = [Line2D([], [], color=WARNA_AKSI[0], lw=3, label="lintasan agen: lurus"),
          Line2D([], [], color=WARNA_AKSI[1], lw=3, label="kiri"), Line2D([], [], color=WARNA_AKSI[2], lw=3, label="kanan"),
          Line2D([], [], color="#757575", ls="--", lw=2, label="jika tetap lurus dari P"),
          Line2D([], [], color="#2e7d32", lw=2, label="lintasan terbaik yang mungkin"),
          Patch(color="#c62828", label="lubang terkena roda"),
          Line2D([], [], color="#1565c0", ls=":", label="P = titik keputusan, 12 m sebelum lubang")]
    fig.legend(handles=hd, loc="lower center", ncol=7, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.0))

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (lebar, tinggi),
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def kirim():
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())

    n = max(P["e"]["t1"] - P["e"]["t0"] for P in panel) + 1
    for k in range(n):
        for P in panel:
            e = P["e"]
            t = min(e["t0"] + k, e["t1"])
            xs, ys = e["x"][e["t0"]:t + 1], e["y"][e["t0"]:t + 1]
            if len(xs) > 1:
                seg = np.stack([np.stack([xs[:-1], ys[:-1]], 1), np.stack([xs[1:], ys[1:]], 1)], 1)
                P["lc"].set_segments(seg)
                P["lc"].set_color([WARNA_AKSI[a] for a in e["aksi"][e["t0"]:t]])
            P["badan"].set_xy(kotak_mobil(e["x"][t], e["y"][t], e["yaw"][t]))
            if e["kontak"][t] and e["idk"][t]:
                P["kena"].add(e["idk"][t])
            for q in e["gt"]:
                P["pl"][q["id"]].set_facecolor("#c62828" if q["id"] in P["kena"] else "#5d4037")
            for w in range(4):
                P["roda"][w].set_data([e["W"][t, w, 0]], [e["W"][t, w, 1]])
                P["roda"][w].set_color("#d50000" if e["kontak"][t] else "black")
            P["hud"].set_text("aksi %-5s  %4.1f km/jam  lubang terkena %d/%d"
                              % (NAMA_AKSI[e["aksi"][t]], e["v_kmh"][t], len(P["kena"]), len(e["gt"])))
        kirim()
    for P in panel:
        P["ver"].set_text(putusan(P["e"]))
    if grup_semua:
        R = [r for r in baca_csv(grup_semua) if r["kode"] == kode and not r["run"].startswith("20261224_155")]
        nb = sum(r["benar"] == "1" for r in R)
        fig.text(0.96, 0.905, "Seluruh data %s: agen benar %d dari %d episode (%.0f%%)"
                 % (kode, nb, len(R), 100.0 * nb / max(1, len(R))), fontsize=14, ha="right", va="center",
                 weight="bold", bbox=dict(boxstyle="round,pad=0.5", fc="#fffde7", ec="#f9a825", lw=2))
    for _ in range(int(jeda_akhir_s * fps)):
        kirim()
    ff.stdin.close(); ff.wait()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="<dir>:<kode>:<ep> panel atas (mis. episode benar)")
    ap.add_argument("--b", required=True, help="<dir>:<kode>:<ep> panel bawah (mis. episode salah)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grup_semua", default=None, help="grup.csv lengkap #50 untuk ringkasan di akhir")
    a = ap.parse_args()
    render(muat(a.a), muat(a.b), a.out, a.grup_semua)


if __name__ == "__main__":
    main()
