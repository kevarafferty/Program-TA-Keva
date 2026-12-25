"""
video_akhir_logika.py — Video akhir per skenario uji logika DQN untuk bimbingan:
  1) ilustrasi perbandingan tampak atas (A di atas, B di bawah; video_banding_logika.py),
  2) rekaman CARLA episode A: kamera kejar (kiri) + kamera yang dilihat YOLO dengan kotak deteksi (kanan),
  3) rekaman CARLA episode B, dengan tata letak yang sama.
Rekaman dipotong ke jendela yang sama dengan ilustrasi (6 m sebelum titik keputusan P sampai 6 m sesudah lubang
terakhir), waktu nyata. Frame video = langkah log (1 langkah = 1 frame), jadi potongan selaras dengan log.

    python video_akhir_logika.py --data <video_data rekaman> --log <log_video_logika> --grup_semua <grup.csv #50> \
        --kode L1 --a 23 --b 7 --out L1_lengkap.mp4
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import tempfile

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import video_banding_logika as VB  # noqa: E402
from video_logika_dqn import JUDUL, SALAH, SITUASI  # noqa: E402

W, H, FPS = 1600, 900, 20


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def kartu(path, baris, warna):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    y = 0.62
    for i, (t, ukuran) in enumerate(baris):
        fig.text(0.5, y, t, fontsize=ukuran, ha="center", va="center", weight="bold" if i == 0 else "normal",
                 color=warna if i == 0 else "#37474f")
        y -= 0.09 if i == 0 else 0.065
    fig.savefig(path, dpi=100)
    plt.close(fig)


def latar(path, judul, sub, warna):
    """Latar 1600x900 untuk klip kamera: judul di atas, keterangan di bawah. Video ditaruh di y=110..710."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    fig.text(0.02, 0.965, judul, fontsize=20, weight="bold", color=warna, va="top")
    fig.text(0.02, 0.915, sub, fontsize=13, color="#37474f", va="top")
    fig.text(0.02 + 1067 / W / 2, 0.195, "Kamera belakang (hanya untuk dilihat, tidak dipakai agen)", fontsize=12,
             ha="center", color="#455a64")
    fig.text(1067 / W + 533 / W / 2, 0.195, "Kamera yang dilihat YOLO + kotak deteksi", fontsize=12, ha="center",
             color="#455a64")
    fig.text(0.02, 0.12, "Kotak tebal = deteksi dengan confidence tertinggi (satu-satunya yang masuk state agen). "
             "Baris atas kamera kanan: aksi, nilai Q, kecepatan, posisi.", fontsize=11.5, color="#616161")
    fig.text(0.02, 0.075, "Waktu nyata. Potongan: 6 m sebelum titik keputusan P sampai 6 m sesudah lubang terakhir.",
             fontsize=11.5, color="#616161")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def klip_kamera(log_dir, kode, e, judul, sub, warna, out, tmp):
    run = [d for d in glob.glob(os.path.join(log_dir, "*_%s_t1_konstan_spawn_Epic_video" % kode))
           if os.path.exists(os.path.join(d, "kejar_ep001_seed%d.mp4" % e["seed"]))][-1]
    bg = os.path.join(tmp, "latar_%s_%d.png" % (kode, e["seed"]))
    latar(bg, judul, sub, warna)
    t0, t1 = e["t0"], e["t1"]                     # langkah (indeks baris log) = indeks frame video
    sel = "select='between(n,%d,%d)',setpts=N/%d/TB" % (t0, t1, FPS)
    ff("-loop", "1", "-i", bg,
       "-i", os.path.join(run, "kejar_ep001_seed%d.mp4" % e["seed"]),
       "-i", os.path.join(run, "video_ep001_seed%d.mp4" % e["seed"]),
       "-filter_complex",
       "[1:v]%s,scale=1067:600[k];[2:v]%s,scale=533:592[d];"
       "[0:v][k]overlay=0:110:shortest=1[a];[a][d]overlay=1067:114:shortest=1,fps=%d,format=yuv420p[v]" % (sel, sel, FPS),
       "-map", "[v]", "-c:v", "libx264", "-crf", "20", "-r", str(FPS), out)


def kartu_klip(png, out, detik=3.0):
    ff("-loop", "1", "-i", png, "-t", str(detik), "-vf", "fps=%d,format=yuv420p" % FPS, "-c:v", "libx264", "-crf", "20",
       out)


def ket_episode(e, huruf):
    g = e["g"]
    benar = g["benar"] == "1"
    if huruf == "A" and not benar:
        kepala, warna = "A · percobaan terbaik (tidak ada episode benar)", "#ef6c00"
    else:
        kepala, warna = "%s · agen %s" % (huruf, "BENAR" if benar else "SALAH"), ("#2e7d32" if benar else "#c62828")
    hasil = "%s lubang terkena roda (minimum yang mungkin %s)" % (g["kontak_aktual"], g["c_min"])
    if not benar:
        hasil += " · %s" % SALAH.get(g["kategori_salah"], g["kategori_salah"])
    return kepala, warna, "situasi di P: %s · %s" % (SITUASI[g["situasi"]], hasil)


def buat(data, log_dir, grup_semua, kode, sa, sb, out):
    A = VB.muat("%s:%s:ep001_seed%d" % (data, kode, sa))
    B = VB.muat("%s:%s:ep001_seed%d" % (data, kode, sb))
    with tempfile.TemporaryDirectory() as tmp:
        bagian = []
        j1, j2 = JUDUL[kode]
        p = os.path.join(tmp, "k0.png")
        kartu(p, [(j1, 28), (j2, 18), ("1) Ilustrasi tampak atas: A dan B berdampingan", 15),
                  ("2) Rekaman CARLA episode A    3) Rekaman CARLA episode B", 15)], "#212121")
        bagian.append(os.path.join(tmp, "00.mp4")); kartu_klip(p, bagian[-1], 3.5)
        bagian.append(os.path.join(tmp, "01.mp4")); VB.render(A, B, bagian[-1], grup_semua)
        for i, (e, h) in enumerate(((A, "A"), (B, "B"))):
            kepala, warna, ket = ket_episode(e, h)
            p = os.path.join(tmp, "k%s.png" % h)
            kartu(p, [("%s — rekaman CARLA, seed %d" % (kepala, e["seed"]), 26), (j1, 16), (ket, 15)], warna)
            bagian.append(os.path.join(tmp, "1%d.mp4" % i)); kartu_klip(p, bagian[-1], 3.0)
            bagian.append(os.path.join(tmp, "2%d.mp4" % i))
            klip_kamera(log_dir, kode, e, "%s — seed %d" % (kepala, e["seed"]), ket, warna, bagian[-1], tmp)
        daftar = os.path.join(tmp, "daftar.txt")
        with open(daftar, "w") as f:
            f.writelines("file '%s'\n" % b for b in bagian)
        ff("-f", "concat", "-safe", "0", "-i", daftar, "-c", "copy", "-movflags", "+faststart", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--grup_semua", default=None)
    ap.add_argument("--kode", required=True)
    ap.add_argument("--a", type=int, required=True)
    ap.add_argument("--b", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    buat(a.data, a.log, a.grup_semua, a.kode, a.a, a.b, a.out)


if __name__ == "__main__":
    main()
