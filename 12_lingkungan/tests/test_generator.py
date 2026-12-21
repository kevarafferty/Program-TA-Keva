"""Uji generator tata letak (tanpa CARLA).  python -m pytest -q tests/test_generator.py"""
import json
import os
import random
import sys
import types

import pytest

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DIR)
from generator_tata_letak import (RNG, KonfigTataLetak, X_FINIS_DIKA, buat_tata_letak, celah_bebas_min,  # noqa: E402
                                  muat_slot_grid, turunkan_seed)

SLOT = muat_slot_grid()
SEGMEN_DIKA = json.load(open(os.path.join(DIR, "..", "alat_carla", "pothole_gt_v2_segmen_dika.json")))

# Sidik seed 0-2 (grid, KonfigTataLetak bawaan + kerapatan ID-0) dihitung di cloud Python 3.13.
# Jika uji ini gagal di laptop (Python 3.8), tata letak TIDAK reprodusibel lintas mesin -> lapor.
SIDIK_ACUAN = {0: '290ebf5c4299e6e5', 1: 'ce0cec7e71114a9f', 2: '0ef6b73b68a39735'}


def k_id0():
    return KonfigTataLetak().salin(kerapatan_per_100m=(2.0, 5.0))


def test_rng_portabel_hanya_pakai_random():
    # random.Random(seed).random() identik lintas versi Python (Mersenne Twister)
    r = random.Random(12345)
    assert abs(r.random() - 0.41661987254534116) < 1e-15
    a, b = RNG(7), RNG(7)
    assert [a.randint(0, 9) for _ in range(50)] == [b.randint(0, 9) for _ in range(50)]
    assert sorted(RNG(3).acak_urutan(range(20))) == list(range(20))


def test_seed_turunan_independen():
    assert turunkan_seed(0, "tata_letak") != turunkan_seed(0, "cuaca")
    assert turunkan_seed(0, "tata_letak") == turunkan_seed(0, "tata_letak")


@pytest.mark.parametrize("seed", range(30))
def test_grid_deterministik_dan_patuh_batas(seed):
    k = k_id0()
    a = buat_tata_letak(seed, k, "grid", SLOT)
    b = buat_tata_letak(seed, k, "grid", SLOT)
    assert a.sidik() == b.sidik()
    ids = {s["id"] for s in SLOT}
    xs = sorted(l["x"] for l in a.lubang)
    assert a.n >= k.n_min
    assert all(k.x_mulai <= x <= k.x_selesai for x in xs)
    assert all(l["slot"] in ids for l in a.lubang)
    assert all(l["severity_label"] == "High" and l["extent_y"] == 1.5 for l in a.lubang)
    assert all(b_ - a_ >= k.jarak_min_m - 1e-9 for a_, b_ in zip(xs, xs[1:]))
    assert celah_bebas_min(a.lubang) >= k.celah_min_m
    assert len({l["slot"] for l in a.lubang}) == a.n                    # tanpa duplikat


def test_seed_berbeda_menghasilkan_tata_letak_beragam():
    sidik = {buat_tata_letak(s, k_id0(), "grid", SLOT).sidik() for s in range(30)}
    assert len(sidik) >= 25


def test_pola_semua_sama_dengan_segmen_dika():
    tl = buat_tata_letak(0, KonfigTataLetak(pola="semua"), "grid", SLOT)
    assert sorted(l["id"] for l in tl.lubang) == sorted(e["id"] for e in SEGMEN_DIKA)
    for l in tl.lubang:
        e = next(e for e in SEGMEN_DIKA if e["id"] == l["id"])
        assert (l["x"], l["y"], l["extent_x"], l["extent_y"]) == (e["x"], e["y"], e["extent_x"], e["extent_y"])


def test_format_gt_cocok_dengan_PotholeGroundTruth(tmp_path):
    tl = buat_tata_letak(3, k_id0(), "grid", SLOT)
    p = tl.simpan_gt(str(tmp_path / "gt.json"))
    raw = json.load(open(p))
    wajib = ["id", "x", "y", "z", "extent_x", "extent_y", "severity"]
    assert all(all(w in e for w in wajib) for e in raw)


@pytest.mark.parametrize("pola", ["acak", "zigzag", "pasangan_rapat", "klaster"])
def test_spawn_semua_pola(pola):
    k = KonfigTataLetak(pola=pola, jarak_min_m=5.0 if pola in ("klaster", "pasangan_rapat") else 10.0,
                        jarak_min_selajur_m=7.0 if pola == "klaster" else 10.0,
                        kerapatan_per_100m=(8.0, 10.0) if pola == "klaster" else (3.0, 6.0))
    for s in range(10):
        tl = buat_tata_letak(s, k, "spawn")
        assert tl.n > 0
        assert all(k.x_mulai <= l["x"] <= k.x_selesai for l in tl.lubang)
        assert celah_bebas_min(tl.lubang) >= k.celah_min_m
        assert all(l["mesh_path"] for l in tl.lubang)
        assert tl.sidik() == buat_tata_letak(s, k, "spawn").sidik()


def test_pasangan_rapat_grid_benar_benar_rapat():
    k = KonfigTataLetak(pola="pasangan_rapat", n_pasangan_rapat=2)
    tl = buat_tata_letak(0, k, "grid", SLOT)
    xs = sorted(l["x"] for l in tl.lubang)
    assert min(b - a for a, b in zip(xs, xs[1:])) < 10.0


def test_celah_bebas_mendeteksi_jalan_tertutup():
    tutup = [dict(x=-100, y=250.5, extent_x=1.0, extent_y=1.5), dict(x=-100, y=247.2, extent_x=1.0, extent_y=1.5)]
    assert celah_bebas_min(tutup) < 1.6
    selang = [dict(x=-100, y=250.5, extent_x=1.0, extent_y=1.5), dict(x=-92, y=247.2, extent_x=1.0, extent_y=1.5)]
    assert celah_bebas_min(selang) > 3.0


def test_x_finis_bawaan_dika():
    assert KonfigTataLetak().x_finis == X_FINIS_DIKA


def test_sidik_acuan_lintas_mesin():
    k = k_id0()
    got = {s: buat_tata_letak(s, k, "grid", SLOT).sidik() for s in range(3)}
    if not SIDIK_ACUAN:
        pytest.skip("acuan belum diisi: %s" % got)
    assert got == SIDIK_ACUAN


# ---------------------------------------------------------------------------------------------
# [21 Des, Bimbingan 3] uji logika DQN (L1-L5, T2) dan lubang kecil (T1)
# ---------------------------------------------------------------------------------------------
from generator_tata_letak import GRUP_LOGIKA, LAJUR_Y, BackendSpawn  # noqa: E402


def _lajur(y):
    return "E" if abs(y - LAJUR_Y[0]) < 1.0 else "S" if abs(y - LAJUR_Y[1]) < 1.0 else "?"


def k_logika(pola, **ubah):
    d = dict(pola="logika", grup_pola=pola, x_grup=(-276.0, -262.0), x_finis=-225.0, jitter_lateral_m=0.2)
    d.update(ubah)
    return KonfigTataLetak().salin(**d)


@pytest.mark.parametrize("pola,harap", [("L1", "SS"), ("L2", "EE"), ("L3", "ES"), ("L4", "SE")])
@pytest.mark.parametrize("seed", range(15))
def test_logika_lajur_dan_jarak(pola, harap, seed):
    tl = buat_tata_letak(seed, k_logika(pola), "spawn")
    assert tl.n == 2 and len(tl.grup) == 1
    a, b = sorted(tl.lubang, key=lambda l: l["x"])
    assert _lajur(a["y"]) + _lajur(b["y"]) == harap
    lo, hi = GRUP_LOGIKA[pola]["d"]
    assert lo - 1e-6 <= b["x"] - a["x"] <= hi + 1e-6
    assert celah_bebas_min(tl.lubang) >= KonfigTataLetak().celah_min_m      # selalu ada jalan lolos
    g = tl.grup[0]
    assert g["aksi_benar"] == GRUP_LOGIKA[pola]["aksi_benar"] and g["id"] == [a["id"], b["id"]]
    assert all(l["aksi_benar"] == g["aksi_benar"] and l["grup"] == 0 for l in tl.lubang)
    assert -276.0 <= a["x"] and b["x"] < -225.0 - 5.0
    assert tl.sidik() == buat_tata_letak(seed, k_logika(pola), "spawn").sidik()


def test_logika_berpasangan_x_sama_antar_pola():
    # desain berpasangan: seed sama -> posisi x grup sama untuk L1 dan L2 (selisih hanya lajur)
    x1 = [l["x"] for l in buat_tata_letak(7, k_logika("L1"), "spawn").lubang]
    x2 = [l["x"] for l in buat_tata_letak(7, k_logika("L2"), "spawn").lubang]
    assert x1 == x2


def test_L5_menutup_jalan_dan_butuh_jamin_lolos_mati():
    with pytest.raises(ValueError):
        buat_tata_letak(0, k_logika("L5", jitter_lateral_m=0.0), "spawn")
    for s in range(10):
        tl = buat_tata_letak(s, k_logika("L5", jitter_lateral_m=0.0, jamin_lolos=False), "spawn")
        a, b = tl.lubang
        assert {_lajur(a["y"]), _lajur(b["y"])} == {"E", "S"} and abs(a["x"] - b["x"]) <= 1.0 + 1e-6
        assert celah_bebas_min(tl.lubang) < KonfigTataLetak().celah_min_m


@pytest.mark.parametrize("seed", range(20))
def test_T2_lubang_kecil_di_luar_jalur_roda(seed):
    tl = buat_tata_letak(seed, k_logika("T2", jitter_lateral_m=0.0, skala=(0.2, 0.2)), "spawn")
    (l,) = tl.lubang
    assert l["skala"] == 0.2 and l["extent_x"] == pytest.approx(0.2) and l["extent_y"] == pytest.approx(0.3)
    tepi_dalam = abs(l["y"] - LAJUR_Y[0]) - l["extent_y"]
    assert tepi_dalam == pytest.approx(0.60 + 0.20)          # 0,2 m di luar roda depan terluar
    assert l["aksi_benar"] == "lurus"


def test_T1_banyak_lubang_kecil():
    k = KonfigTataLetak().salin(pola="kecil_banyak", kerapatan_per_100m=(15.0, 25.0), skala=(0.2, 0.35))
    for s in range(10):
        tl = buat_tata_letak(s, k, "spawn")
        assert tl.n >= 0.9 * tl.n_target and tl.n >= 30
        assert all(0.2 <= l["skala"] <= 0.35 for l in tl.lubang)
        assert all(l["extent_y"] <= 1.5 * 0.35 + 1e-9 for l in tl.lubang)
        assert all(245.55 <= l["y"] - l["extent_y"] and l["y"] + l["extent_y"] <= 252.55 for l in tl.lubang)
        assert celah_bebas_min(tl.lubang) >= k.celah_min_m
        assert tl.sidik() == buat_tata_letak(s, k, "spawn").sidik()


def test_sidik_lama_tidak_berubah_oleh_field_skala():
    # lubang ukuran standar tidak membawa field 'skala' -> sidik spawn lama tetap
    tl = buat_tata_letak(0, KonfigTataLetak(pola="acak"), "spawn")
    assert all("skala" not in l for l in tl.lubang)


class _DuniaMini:
    """Cukup untuk BackendSpawn: pustaka blueprint carla_palsu + rekam atribut scale saat spawn."""

    def __init__(self, cp):
        self.cp = cp
        self.lib = cp.Library(["static.prop.mesh"])
        self.skala = []

    def get_blueprint_library(self):
        return self.lib

    def try_spawn_actor(self, bp, tf, attach_to=None):
        self.skala.append(bp.attr.get("scale"))
        return types.SimpleNamespace(id=len(self.skala), destroy=lambda: None)


def _cp():
    sys.path.insert(0, os.path.join(DIR, "tests"))
    import carla_palsu as cp
    return cp


def test_backend_spawn_memasang_atribut_scale():
    cp = _cp()
    w = _DuniaMini(cp)
    be = BackendSpawn(w, cp)
    be.terapkan(buat_tata_letak(3, k_logika("T2", jitter_lateral_m=0.0, skala=(0.2, 0.2)), "spawn"))
    be.terapkan(buat_tata_letak(3, k_logika("L1"), "spawn"))
    assert w.skala == ["0.2000", "1.0000", "1.0000"]      # dipasang ulang ke 1 untuk lubang standar


def test_backend_spawn_menolak_skala_tanpa_atribut():
    cp = _cp()
    w = _DuniaMini(cp)
    be = BackendSpawn(w, cp)
    del be.bp.attr["scale"]
    with pytest.raises(RuntimeError):
        be.terapkan(buat_tata_letak(3, k_logika("T2", jitter_lateral_m=0.0, skala=(0.2, 0.2)), "spawn"))
    be.terapkan(buat_tata_letak(3, k_logika("L1"), "spawn"))   # ukuran standar tetap jalan tanpa atribut
