"""
rekam_video_matriks.py — [#45] Rekam 1 episode video per kondisi (ID dan OD) untuk bimbingan.

Default: semua 28 kondisi matriks #28, seed 0 (tata letak sama di semua kondisi, jadi beda antar kondisi
terlihat jelas). Urutan: kondisi INTI dulu (ID0, D1, lalu tiap skenario OD satu tingkat), baru sisanya, supaya
kalau malam terputus yang paling penting sudah ada. Hasil: log_video/<waktu>_<kondisi>_video/video_ep001_seed0.mp4.
Tidak menyentuh log_skenario/. Simulasi tidak deterministik penuh, jadi video seed 0 mirip tetapi tidak identik
dengan episode seed 0 di #28.

    python rekam_video_matriks.py --cek                       # daftar kondisi + ada/BELUM
    python rekam_video_matriks.py --kondisi ID0:1:konstan     # uji 1 kondisi (±5 menit)
    python rekam_video_matriks.py --carla_exe "D:\\...\\CarlaUE4.exe"   # semua, CARLA di-restart otomatis kalau crash
    python rekam_video_matriks.py --kumpulkan                 # salin video jadi ke ..\\Video\\ + daftar_video.csv

[17 Des] Ditambah: urutan prioritas, batas waktu per episode (--batas_menit), restart CARLA otomatis
(--carla_exe), dan --kumpulkan. Tanpa --carla_exe perilakunya sama seperti sebelumnya (CARLA dibuka manual).
"""
import argparse
import csv
import glob
import os
import shutil
import socket
import subprocess
import sys
import time

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
OUT = os.path.join(DIR, "log_video")
LOG = os.path.join(OUT, "rekam_video.log")
DIR_VIDEO = os.path.normpath(os.path.join(DIR, "..", "Video"))

src = open(os.path.join(DIR, "jalankan_matriks.py"), encoding="utf-8").read()
ns = {}
exec(src[src.index("MATRIKS_BAWAAN"):src.index("ap = argparse")], ns)   # pakai daftar yang sama dengan #28

# Satu kondisi per skenario (ID dan OD) dulu; sisanya (tingkat lain, transisi) sesudahnya.
INTI = ["ID0:1:konstan", "D1:1:konstan", "REG:1:konstan",
        "A1:2:konstan", "A2:2:konstan", "A3:2:konstan", "A4:2:konstan", "A5:2:konstan", "A6:2:konstan",
        "C1:1:konstan", "C2:1:konstan", "C3:2:konstan", "C4:3:konstan", "E1:1:konstan", "E2:1:konstan",
        "A2:2:transisi"]
URUTAN = [k for k in INTI if k in ns["MATRIKS_BAWAAN"]] + [k for k in ns["MATRIKS_BAWAAN"] if k not in INTI]
KELAS_ID = {"ID0": "ID", "D1": "ID", "REG": "REG"}     # selain ini = OD

ap = argparse.ArgumentParser()
ap.add_argument("--kondisi", nargs="+", default=URUTAN)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--label", default="Epic")
ap.add_argument("--maks_ulang", type=int, default=2)
ap.add_argument("--jeda", type=int, default=20)
ap.add_argument("--batas_menit", type=float, default=15.0, help="episode lebih lama dari ini dianggap macet")
ap.add_argument("--carla_exe", default="", help="path CarlaUE4.exe; kalau diisi, CARLA dibuka/di-restart otomatis")
ap.add_argument("--port", type=int, default=2000)
ap.add_argument("--tunggu_carla", type=int, default=90, help="detik tunggu setelah CARLA dibuka ulang")
ap.add_argument("--cek", action="store_true")
ap.add_argument("--kumpulkan", action="store_true", help="salin video jadi ke folder Video/ + daftar_video.csv")
ap.add_argument("--h264", action="store_true", help="dengan --kumpulkan: ubah ke H.264 (butuh pip imageio-ffmpeg)")
a = ap.parse_args()


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def video_jadi(kode, t, mode):
    pola = os.path.join(OUT, "*_%s_t%s_%s_grid_%s_video" % (kode, t, mode, a.label), "video_*_seed%d.mp4" % a.seed)
    return sorted(f for f in glob.glob(pola) if os.path.getsize(f) > 100_000)


def sudah(kode, t, mode):
    return bool(video_jadi(kode, t, mode))


def carla_hidup():
    try:
        with socket.create_connection(("127.0.0.1", a.port), timeout=3):
            return True
    except OSError:
        return False


def restart_carla(alasan):
    if not a.carla_exe:
        return
    log("CARLA di-restart (%s)" % alasan)
    for nama in ("CarlaUE4.exe", "CarlaUE4-Win64-Shipping.exe"):
        subprocess.call(["taskkill", "/F", "/T", "/IM", nama], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(10)
    subprocess.Popen([a.carla_exe], cwd=os.path.dirname(a.carla_exe))
    t0 = time.time()
    while not carla_hidup() and time.time() - t0 < 300:
        time.sleep(5)
    time.sleep(a.tunggu_carla)                 # port terbuka lebih dulu daripada server siap
    log("CARLA %s setelah %.0f s" % ("SIAP" if carla_hidup() else "TIDAK MERESPONS", time.time() - t0))


def kumpulkan(daftar):
    sys.path.insert(0, DIR)
    from skenario import KATALOG
    os.makedirs(DIR_VIDEO, exist_ok=True)
    ff = None
    if a.h264:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            print("imageio-ffmpeg belum ada (pip install imageio-ffmpeg); video disalin apa adanya (mp4v)")
    baris = []
    for i, (kode, t, mode) in enumerate(daftar, start=1):
        vs = video_jadi(kode, t, mode)
        kat = KATALOG.get(kode, {})
        kelas = KELAS_ID.get(kode, "OD")
        nama = "%02d_%s_%s_t%s_%s.mp4" % (i, kelas, kode, t, mode)
        r = dict(no=i, berkas=nama if vs else "", kelas=kelas, kode=kode, tingkat=t, mode=mode,
                 kelompok=kat.get("kelompok", ""), keterangan=kat.get("ket", ""), akhir="", hits="", avoids="",
                 langkah="")
        if vs:
            src_v = vs[-1]
            ring = os.path.join(os.path.dirname(src_v), "ringkasan_episode.csv")
            if os.path.exists(ring):
                with open(ring) as fh:
                    for rr in csv.DictReader(fh):
                        r.update(akhir=rr["akhir"], hits=rr["hits"], avoids=rr["avoids"], langkah=rr["langkah"])
            tujuan = os.path.join(DIR_VIDEO, nama)
            if ff:
                rc = subprocess.call([ff, "-y", "-loglevel", "error", "-i", src_v, "-c:v", "libx264", "-pix_fmt",
                                      "yuv420p", "-crf", "23", "-preset", "fast", tujuan])
                if rc != 0:
                    shutil.copy2(src_v, tujuan)
            else:
                shutil.copy2(src_v, tujuan)
        baris.append(r)
        print("%-34s %s" % (nama, ("%s, hits %s avoids %s" % (r["akhir"], r["hits"], r["avoids"])) if vs else "BELUM ADA"))
    with open(os.path.join(DIR_VIDEO, "daftar_video.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)
    print("%d dari %d kondisi punya video -> %s" % (sum(1 for r in baris if r["berkas"]), len(baris), DIR_VIDEO))


daftar = [k.split(":") for k in a.kondisi]
if a.cek:
    n = 0
    for kode, t, mode in daftar:
        ada = sudah(kode, t, mode)
        n += ada
        print("%-4s t%s %-9s %-3s %s" % (kode, t, mode, KELAS_ID.get(kode, "OD"), "ada" if ada else "BELUM"))
    print("%d/%d kondisi sudah punya video" % (n, len(daftar)))
    sys.exit(0)
if a.kumpulkan:
    kumpulkan(daftar)
    sys.exit(0)

if a.carla_exe and not carla_hidup():
    restart_carla("belum terbuka")
log("MULAI %d kondisi, seed %d, batas %.0f menit/episode, restart otomatis %s"
    % (len(daftar), a.seed, a.batas_menit, "YA" if a.carla_exe else "TIDAK"))
for kode, t, mode in daftar:
    gagal = 0
    while not sudah(kode, t, mode):
        if gagal > a.maks_ulang:
            log("%s t%s %s: BERHENTI setelah %d kegagalan" % (kode, t, mode, gagal))
            break
        if a.carla_exe and not carla_hidup():
            restart_carla("port %d tertutup" % a.port)
        log("%s t%s %s: rekam seed %d" % (kode, t, mode, a.seed))
        try:
            rc = subprocess.call([sys.executable, os.path.join(DIR, "jalankan_skenario.py"), "--kode", kode,
                                  "--tingkat", t, "--mode", mode, "--episodes", "1", "--seed_awal", str(a.seed),
                                  "--label", a.label, "--video", "1", "--simpan_fitur", "0", "--tanpa_lanjut",
                                  "--out", OUT], timeout=a.batas_menit * 60)
        except subprocess.TimeoutExpired:
            rc = -9
            log("%s t%s %s: MACET > %.0f menit, dihentikan" % (kode, t, mode, a.batas_menit))
        if rc != 0 or not sudah(kode, t, mode):
            gagal += 1
            log("%s t%s %s: gagal (kode %d, ke-%d); tunggu %d s" % (kode, t, mode, rc, gagal, 2 * a.jeda))
            restart_carla("setelah kegagalan")
            time.sleep(2 * a.jeda)
    else:
        log("%s t%s %s: ADA" % (kode, t, mode))
    time.sleep(a.jeda)
n = sum(sudah(k, t, m) for k, t, m in daftar)
log("SELESAI. %d/%d kondisi punya video. Lanjut: python rekam_video_matriks.py --kumpulkan" % (n, len(daftar)))
