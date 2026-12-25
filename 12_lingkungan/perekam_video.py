"""
perekam_video.py — [#45] Rekam video per episode untuk bimbingan (permintaan Pak Yul, 10 Des 2026).

Merekam citra yang BENAR-BENAR masuk ke YOLO (setelah korupsi A5/A6), kotak deteksi, dan HUD (aksi, Q, kecepatan,
posisi x, hit/avoid). Caranya: env.yolo_model dibungkus proksi yang hanya mencatat masukan dan hasil panggilan
terakhir lalu meneruskannya apa adanya, sehingga perilaku agen tidak berubah.

Dipakai oleh jalankan_skenario.py --video 1 (lihat rekam_video_matriks.py).

[17 Des] Video ditulis dulu ke tmp_<nama>.mp4 dan baru diganti nama menjadi <nama>.mp4 kalau episode selesai
normal (tutup(selesai=True)). Episode yang terputus karena CARLA crash tidak lagi terhitung "sudah ada".

[26 Des] Kamera kejar (opsional, kejar=True): kamera RGB tambahan 1280x720 di belakang-atas mobil (7 m, 3,5 m,
pitch -15, sama dengan --spectator), ditulis ke kejar_<nama>.mp4. Hanya merekam: tidak masuk ke YOLO, state,
atau aksi agen. Dipasang sesudah env.reset() (pasang_kejar) dan dilepas di tutup().
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

NAMA_AKSI = {0: "LURUS", 1: "KIRI", 2: "KANAN"}      # sama dengan env_skenario._apply_action
WARNA_KELAS = {0: (0, 200, 255), 1: (0, 0, 255), 2: (0, 255, 0)}   # BGR; peta severity Dika 0:0,6 1:0,9 2:0,3
TINGGI_HUD = 70


class _ProksiYolo:
    def __init__(self, model):
        self._m = model
        self.img = None
        self.res = None

    def __call__(self, img, *a, **k):
        r = self._m(img, *a, **k)
        self.img, self.res = img, r
        return r

    def __getattr__(self, n):
        return getattr(self._m, n)


class PerekamVideo:
    def __init__(self, env, fps: float = 20.0, kejar: bool = False):     # 1 langkah = 0,05 s → video waktu nyata
        self.env = env
        self.kejar = kejar
        self.kam_kejar = None
        self.w_kejar = None
        self.img_kejar = None
        self.frame_kejar = -1
        self.path_kejar = self.path_kejar_tmp = None
        self.fps = fps
        self.proksi = _ProksiYolo(env.yolo_model)
        env.yolo_model = self.proksi
        self.w = None
        self.judul = ""
        self.path = self.path_tmp = None
        self.n_frame = 0

    def buka(self, path, judul):
        self.tutup()
        self.path, self.judul = path, judul
        d, b = os.path.split(path)
        self.path_tmp = os.path.join(d, "tmp_" + b)
        self.n_frame = 0
        self.proksi.img = self.proksi.res = None
        if self.kejar:
            self.path_kejar = os.path.join(d, "kejar_" + b.replace("video_", "", 1))
            self.path_kejar_tmp = os.path.join(d, "tmp_kejar_" + b.replace("video_", "", 1))

    def pasang_kejar(self, lebar: int = 1280, tinggi: int = 720):
        """Pasang kamera kejar ke mobil episode ini. Panggil sesudah env.reset(). Gagal = video kejar dilewati."""
        if not self.kejar or self.env.vehicle is None:
            return
        try:
            import carla
            bp = self.env.world.get_blueprint_library().find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(lebar))
            bp.set_attribute("image_size_y", str(tinggi))
            bp.set_attribute("fov", "90")
            tf = carla.Transform(carla.Location(x=-7.0, z=3.5), carla.Rotation(pitch=-15.0))
            self.img_kejar, self.frame_kejar = None, -1
            self.kam_kejar = self.env.world.spawn_actor(bp, tf, attach_to=self.env.vehicle)
            self.kam_kejar.listen(self._terima_kejar)
        except Exception as e:
            print("⚠️  kamera kejar gagal dipasang: %s (video kamera YOLO tetap direkam)" % e)
            self.kam_kejar = None

    def _terima_kejar(self, image):
        a = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        self.img_kejar = a[:, :, :3].copy()
        self.frame_kejar = image.frame

    def _tulis_kejar(self, step, action, pose, info):
        if self.kam_kejar is None:
            return
        target = getattr(self.env, "world_frame", -1)
        t0 = time.perf_counter()
        while self.frame_kejar < target and time.perf_counter() - t0 < 1.0:
            time.sleep(0.001)
        if self.img_kejar is None:
            return
        im = np.ascontiguousarray(self.img_kejar).copy()
        h, w = im.shape[:2]
        if self.w_kejar is None:
            self.w_kejar = cv2.VideoWriter(self.path_kejar_tmp, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        t = "%s | t %.1f s | aksi %s | v %.1f km/j | hit %s" % (self.judul, step * 0.05, NAMA_AKSI.get(int(action), action),
                                                             pose.get("v_kmh", 0.0), info.get("hits", 0))
        cv2.rectangle(im, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(im, t, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        self.w_kejar.write(im)

    def _writer(self, h, w):
        if self.w is None:
            self.w = cv2.VideoWriter(self.path_tmp, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h + TINGGI_HUD))
            if not self.w.isOpened():
                raise RuntimeError("cv2.VideoWriter gagal membuka %s (codec mp4v)" % self.path_tmp)
        return self.w

    def tulis(self, step, action, q, pose, info, f_tr):
        self._tulis_kejar(step, action, pose, info)
        img = self.proksi.img
        if img is None:
            return
        im = np.ascontiguousarray(np.asarray(img)[:, :, :3]).copy()   # BGR (raw CARLA BGRA[:3])
        h, w = im.shape[:2]
        n_kotak, conf_maks = 0, 0.0
        try:
            r = self.proksi.res[0]
            if len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                terbaik = int(np.argmax(conf))
                n_kotak, conf_maks = len(conf), float(conf.max())
                for i, (b, c, k) in enumerate(zip(xyxy, conf, cls)):
                    if c < 0.25 and i != terbaik:
                        continue
                    tebal = 3 if i == terbaik else 1
                    x1, y1, x2, y2 = [int(v) for v in b]
                    col = WARNA_KELAS.get(k, (255, 255, 255))
                    cv2.rectangle(im, (x1, y1), (x2, y2), col, tebal)
                    cv2.putText(im, "%d %.2f" % (k, c), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        except Exception:
            pass
        hud = np.zeros((TINGGI_HUD, w, 3), np.uint8)
        q = np.asarray(q, dtype=float).ravel()
        b1 = "%s | langkah %d | t %.1f s" % (self.judul, step, step * 0.05)
        b2 = "aksi %-5s | Q %s | v %.1f km/j | x %.1f y %.2f" % (
            NAMA_AKSI.get(int(action), action), " ".join("%.1f" % v for v in q[:3]),
            pose.get("v_kmh", 0.0), pose.get("x", 0.0), pose.get("y", 0.0))
        b3 = "hit %s avoid %s | kotak %d conf maks %.2f | f_transisi %.2f" % (
            info.get("hits", 0), info.get("avoids", 0), n_kotak, conf_maks, f_tr)
        for i, t in enumerate((b1, b2, b3)):
            cv2.putText(hud, t, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        self._writer(h, w).write(np.vstack([hud, im]))
        self.n_frame += 1

    def tutup(self, selesai: bool = False):
        """selesai=True: episode berakhir normal -> tmp_<nama>.mp4 diganti nama menjadi <nama>.mp4.
        selesai=False (crash/Ctrl+C): berkas tmp_ dibiarkan sebagai sisa, tidak dianggap video jadi."""
        if self.kam_kejar is not None:
            try:
                self.kam_kejar.stop()
                self.kam_kejar.destroy()
            except Exception:
                pass
            self.kam_kejar = None
        if self.w_kejar is not None:
            self.w_kejar.release()
            self.w_kejar = None
            if selesai:
                os.replace(self.path_kejar_tmp, self.path_kejar)
                print("VIDEO KEJAR %s" % self.path_kejar)
        if self.w is not None:
            self.w.release()
            self.w = None
            if selesai:
                os.replace(self.path_tmp, self.path)
                print("VIDEO %s (%d frame, %.1f MB)" % (self.path, self.n_frame, os.path.getsize(self.path) / 1e6))
            else:
                print("⚠️  video tidak lengkap, disimpan sebagai %s" % self.path_tmp)
        elif selesai and self.path:
            print("⚠️  video %s KOSONG: tidak ada citra YOLO yang terekam" % self.path)
        self.path = None
