"""
rekam_video_logika.py — [26 Des] Rekam video CARLA asli untuk skenario uji logika DQN (L1–L5, T2): episode yang
berhasil dan yang gagal, untuk dibandingkan dengan ilustrasi tampak atas (video_logika_dqn.py).

Per episode terekam dua video: kamera YOLO + kotak + HUD (video_*.mp4) dan kamera kejar di belakang-atas mobil
(kejar_*.mp4), plus log biasa (langkah/gt/meta) sehingga episode bisa dinilai ulang dengan skor_logika_dqn.py.
Seed dipilih dari hasil #50: dulu berhasil (B) dan dulu gagal (G). Simulasi tidak deterministik penuh, jadi hasil
rekaman ulang bisa berbeda; yang dipakai untuk video perbandingan adalah hasil rekaman ini sendiri, bukan hasil #50.
Urutan: satu B + satu G per skenario dulu, baru sisanya. Hasil: log_video_logika/<waktu>_<kode>_t1_konstan_spawn_Epic_video/.

    python rekam_video_logika.py --cek                      # daftar episode + ada/BELUM
    python rekam_video_logika.py                            # rekam semua yang BELUM (CARLA dibuka manual)
    python rekam_video_logika.py --carla_exe "D:\\...\\CarlaUE4.exe"   # + restart otomatis kalau crash
"""
import argparse
import glob
import os
import socket
import subprocess
import sys
import time

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "log_video_logika")
LOG = os.path.join(OUT, "rekam.log")

# (kode, seed, hasil di #50): B = benar, G = salah
SEED = {
    "L1": [(12, "B"), (7, "G"), (23, "B"), (3, "G")],
    "L2": [(1, "G"), (7, "G")],                      # tidak ada episode benar di #50 (0/30); seed 1 = paling dekat (1 kontak)
    "L3": [(10, "B"), (7, "G"), (22, "B"), (25, "B"), (0, "B")],
    "L4": [(1, "B"), (7, "G"), (12, "B"), (13, "B")],
    "L5": [(2, "B"), (28, "G"), (4, "B"), (7, "B")],
    "T2": [(1, "B"), (25, "G"), (4, "B")],           # T2 "benar" di #50 hanya saat lurus sudah aman
}
URUTAN = [(k, s, h) for k in SEED for s, h in SEED[k][:2]] + [(k, s, h) for k in SEED for s, h in SEED[k][2:]]

ap = argparse.ArgumentParser()
ap.add_argument("--kode", nargs="+", default=list(SEED))
ap.add_argument("--batas_menit", type=float, default=12.0)
ap.add_argument("--maks_ulang", type=int, default=2)
ap.add_argument("--carla_exe", default="")
ap.add_argument("--port", type=int, default=2000)
ap.add_argument("--tunggu_carla", type=int, default=90)
ap.add_argument("--cek", action="store_true")
a = ap.parse_args()


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sudah(kode, seed):
    pola = os.path.join(OUT, "*_%s_t1_konstan_spawn_Epic_video" % kode, "kejar_*_seed%d.mp4" % seed)
    return any(os.path.getsize(f) > 100_000 for f in glob.glob(pola))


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
    time.sleep(a.tunggu_carla)
    log("CARLA %s" % ("SIAP" if carla_hidup() else "TIDAK MERESPONS"))


daftar = [(k, s, h) for k, s, h in URUTAN if k in a.kode]
if a.cek:
    for k, s, h in daftar:
        print("%-3s seed %-3d dulu %s  %s" % (k, s, "benar" if h == "B" else "salah", "ada" if sudah(k, s) else "BELUM"))
    print("%d/%d ada" % (sum(sudah(k, s) for k, s, _ in daftar), len(daftar)))
    sys.exit(0)

if a.carla_exe and not carla_hidup():
    restart_carla("belum terbuka")
log("MULAI %d episode" % len(daftar))
for k, s, h in daftar:
    gagal = 0
    while not sudah(k, s) and gagal <= a.maks_ulang:
        if a.carla_exe and not carla_hidup():
            restart_carla("port tertutup")
        log("%s seed %d: rekam" % (k, s))
        try:
            rc = subprocess.call([sys.executable, os.path.join(DIR, "jalankan_skenario.py"), "--kode", k,
                                  "--backend", "spawn", "--episodes", "1", "--seed_awal", str(s), "--video", "1",
                                  "--kejar", "1", "--simpan_fitur", "1", "--tanpa_lanjut", "--out", OUT],
                                 timeout=a.batas_menit * 60)
        except subprocess.TimeoutExpired:
            rc = -9
        if rc != 0 or not sudah(k, s):
            gagal += 1
            log("%s seed %d: gagal (kode %d, ke-%d)" % (k, s, rc, gagal))
            restart_carla("setelah kegagalan")
            time.sleep(30)
    log("%s seed %d: %s" % (k, s, "ADA" if sudah(k, s) else "BERHENTI"))
log("SELESAI %d/%d. Kabari Claude: 'rekaman logika selesai'." % (sum(sudah(k, s) for k, s, _ in daftar), len(daftar)))
