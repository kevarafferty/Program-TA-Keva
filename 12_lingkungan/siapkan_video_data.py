"""
siapkan_video_data.py — [26 Des] Siapkan data ringkas satu episode untuk video_logika_dqn.py / video_banding_logika.py
(bisa dijalankan tanpa CARLA, cukup numpy). Per episode ditulis ke --out:
  <kode>_<ep>_langkah.csv (salinan), <kode>_<ep>_gt.json (salinan),
  <kode>_<ep>_label.csv  (kontak, id_lubang, target, iou_top, n_det; dari label_kegagalan.label_episode),
dan baris penilaian episode itu (dari cache skor_logika_dqn.py per_run/<run>.csv) ditambahkan ke <out>/grup.csv.

    python siapkan_video_data.py --run log_skenario/<run> --ep ep012_seed12 --per_run hasil_analisis/logika_dqn/per_run \
        --out hasil_analisis/logika_dqn/video_data
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
sys.path.insert(0, os.path.normpath(os.path.join(DIR, "..", "02_pelabel_roda")))
from label_kegagalan import label_episode  # noqa: E402
from kontak_roda import Lubang  # noqa: E402
import skor_logika_dqn as S  # noqa: E402


def siapkan(run, ep, per_run, out):
    os.makedirs(out, exist_ok=True)
    kode = os.path.basename(run.rstrip("/\\")).split("_")[2]
    h = label_episode(run, ep)
    L, gt, lg = h["csv"], h["gt"], h["langkah"]
    lub = [Lubang.dari_json(g) for g in gt]
    m = S._kontak_mask(np.asarray(L["x"]), np.asarray(L["y"]), np.asarray(L["yaw"]), lub)
    ids = []
    for i in range(len(m)):
        j = (int(m[i]) & -int(m[i])).bit_length() - 1 if (lg["kontak"][i] and m[i]) else -1
        ids.append(gt[j]["id"] if j >= 0 else "")
    pre = os.path.join(out, "%s_%s" % (kode, ep))
    shutil.copy2(os.path.join(run, "langkah_%s.csv" % ep), pre + "_langkah.csv")
    shutil.copy2(os.path.join(run, "gt_%s.json" % ep), pre + "_gt.json")
    with open(pre + "_label.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kontak", "id_lubang", "target", "iou_top", "n_det"])
        for i in range(len(ids)):
            w.writerow([int(lg["kontak"][i]), ids[i], int(lg["target"][i]), round(float(lg["iou_top"][i]), 3),
                        int(lg["n_det"][i])])
    seed = ep.split("seed")[1]
    cache = os.path.join(per_run, os.path.basename(run.rstrip("/\\")) + ".csv")
    with open(cache) as f:
        baris = [r for r in csv.DictReader(f) if r["seed"] == seed]
    gp = os.path.join(out, "grup.csv")
    ada = []
    if os.path.exists(gp):
        with open(gp) as f:
            ada = [r for r in csv.DictReader(f) if not (r["run"] == baris[0]["run"] and r["seed"] == seed)] if baris else list(csv.DictReader(f))
    semua = ada + baris
    with open(gp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(semua[0]))
        w.writeheader()
        w.writerows(semua)
    print("%s %s: %d langkah, %d baris grup" % (kode, ep, len(ids), len(baris)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ep", nargs="+", required=True)
    ap.add_argument("--per_run", default=os.path.join(DIR, "hasil_analisis", "logika_dqn", "per_run"))
    ap.add_argument("--out", default=os.path.join(DIR, "hasil_analisis", "logika_dqn", "video_data"))
    a = ap.parse_args()
    for e in a.ep:
        siapkan(a.run, e, a.per_run, a.out)
