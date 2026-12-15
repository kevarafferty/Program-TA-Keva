"""
rekam_video_matriks.py — [#45] Rekam 1 episode video per kondisi (ID dan OD) untuk bimbingan.

Default: semua 28 kondisi matriks #28, seed 0 (tata letak sama di semua kondisi, jadi beda antar kondisi
terlihat jelas). Hasil: log_video/<waktu>_<kondisi>_video/video_ep001_seed0.mp4. Tidak menyentuh log_skenario/.
Simulasi tidak deterministik penuh, jadi video seed 0 mirip tetapi tidak identik dengan episode seed 0 di #28.

    python rekam_video_matriks.py --cek          # daftar kondisi yang belum punya video
    python rekam_video_matriks.py                # jalankan semua (±1,5–2,5 jam; CarlaUE4.exe Epic sudah terbuka)
    python rekam_video_matriks.py --kondisi ID0:1:konstan A1:2:konstan
"""
import argparse
import glob
import os
import subprocess
import sys
import time

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
OUT = os.path.join(DIR, "log_video")
LOG = os.path.join(OUT, "rekam_video.log")

src = open(os.path.join(DIR, "jalankan_matriks.py"), encoding="utf-8").read()
ns = {}
exec(src[src.index("MATRIKS_BAWAAN"):src.index("ap = argparse")], ns)   # pakai daftar yang sama dengan #28

ap = argparse.ArgumentParser()
ap.add_argument("--kondisi", nargs="+", default=ns["MATRIKS_BAWAAN"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--label", default="Epic")
ap.add_argument("--maks_ulang", type=int, default=2)
ap.add_argument("--jeda", type=int, default=20)
ap.add_argument("--cek", action="store_true")
a = ap.parse_args()


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sudah(kode, t, mode):
    pola = os.path.join(OUT, "*_%s_t%s_%s_grid_%s_video" % (kode, t, mode, a.label), "video_*_seed%d.mp4" % a.seed)
    return any(os.path.getsize(f) > 100_000 for f in glob.glob(pola))


daftar = [k.split(":") for k in a.kondisi]
if a.cek:
    for kode, t, mode in daftar:
        print("%-4s t%s %-9s %s" % (kode, t, mode, "ada" if sudah(kode, t, mode) else "BELUM"))
    sys.exit(0)

for kode, t, mode in daftar:
    gagal = 0
    while not sudah(kode, t, mode):
        if gagal > a.maks_ulang:
            log("%s t%s %s: BERHENTI setelah %d kegagalan" % (kode, t, mode, gagal))
            break
        log("%s t%s %s: rekam seed %d" % (kode, t, mode, a.seed))
        rc = subprocess.call([sys.executable, os.path.join(DIR, "jalankan_skenario.py"), "--kode", kode,
                              "--tingkat", t, "--mode", mode, "--episodes", "1", "--seed_awal", str(a.seed),
                              "--label", a.label, "--video", "1", "--simpan_fitur", "0", "--tanpa_lanjut",
                              "--out", OUT])
        if rc != 0 or not sudah(kode, t, mode):
            gagal += 1
            log("%s t%s %s: gagal (kode %d, ke-%d); tunggu %d s" % (kode, t, mode, rc, gagal, 2 * a.jeda))
            time.sleep(2 * a.jeda)
    else:
        log("%s t%s %s: ADA" % (kode, t, mode))
    time.sleep(a.jeda)
log("SELESAI. Cek baris ADA/BERHENTI; video ada di log_video/.")
