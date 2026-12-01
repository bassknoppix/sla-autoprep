"""サポート先端の球（tipball.py）: 球の中心と最下点、和集合後の外接箱中心と点座標（3MF 往復）、
浮かせ高さの補正、tip_ball = false で従来どおり。"""
import os
from dataclasses import replace

import numpy as np
import pytest
import trimesh

from sla_autoprep.prep.config import SupportCfg, load_rules
from sla_autoprep.prep.slicer import support_args
from sla_autoprep.prep.threemf import ObjectEntry, local_to_bed, read_3mf, write_3mf
from sla_autoprep.prep.tipball import LAYER_EPS_MM, add_tip_balls, ball_bottoms, ball_centers, ball_normal_points, outward_normals
from tests.conftest import ROOT


def _box():
    m = trimesh.creation.box(extents=(30, 20, 10))
    m.apply_translation(-m.bounds.mean(axis=0))
    return m


def test_support_code_defaults():
    # コードの既定値（config/rules.toml の値は固定しない、tests/test_config.py）
    s = SupportCfg()
    # Erode 1 px 用の寸法（--erode N で太らせるのは for_erode。test_config.py）
    assert s.tip_ball is True and s.tip_ball_diameter_mm == 0.6 and s.tip_ball_depth_mm == 0.3
    assert s.head_front_diameter_mm == 0.20 and s.head_radius_mm == pytest.approx(0.10)       # 細い先端 ＋ 深い食い込み
    assert s.head_penetration_mm == 0.462                                                      # くびれ φ0.35 の計算値
    assert s.tip_ball_radius_mm == 0.3
    assert s.tip_attach == "normal"                                                             # 既定は normal
    with pytest.raises(ValueError, match="tip_attach"):
        SupportCfg(tip_attach="side")


def test_config_validation():
    with pytest.raises(ValueError, match="tip_ball_depth_mm"):
        SupportCfg(tip_ball_diameter_mm=0.6, tip_ball_depth_mm=0.4)        # 食い込みは半径以下
    with pytest.raises(ValueError, match="tip_ball_diameter_mm"):
        SupportCfg(tip_ball_diameter_mm=0.0)
    with pytest.raises(ValueError, match="head_penetration_mm"):
        SupportCfg(tip_ball=True, head_penetration_mm=0.61, tip_ball_diameter_mm=0.6)          # 球の直径を超える食い込み
    with pytest.raises(ValueError, match="head_penetration_mm"):
        SupportCfg(tip_ball=False, head_penetration_mm=2.5, head_width_mm=2.0)                 # PrusaSlicer の制約（食い込み ≤ 先端の長さ）
    SupportCfg(tip_ball=True, head_penetration_mm=0.462)                                       # 球の半径を超える食い込み（部品の中に埋まる）は許す


def test_centers_and_bottoms_flat_and_slope():
    # 平らな下面: 法線 (0,0,-1)、depth = r なら中心は表面、最下点は表面の r 下
    pts = np.array([[1.0, 2.0, -5.0]])
    n = np.array([[0.0, 0.0, -1.0]])
    c = ball_centers(pts, n, 0.3, 0.3)
    assert np.allclose(c, pts)
    assert np.allclose(ball_bottoms(c, 0.3), [[1.0, 2.0, -5.3]])
    # depth < r なら中心は表面から外側（法線方向）に r − depth
    assert np.allclose(ball_centers(pts, n, 0.3, 0.1), [[1.0, 2.0, -5.2]])
    # 斜面（法線が 45° 下向き）: 中心は表面上（depth = r）、最下点は中心の真下 r
    n2 = np.array([[np.sqrt(0.5), 0.0, -np.sqrt(0.5)]])
    c2 = ball_centers(pts, n2, 0.3, 0.2)
    assert np.allclose(c2, pts + n2 * 0.1)
    assert np.allclose(ball_bottoms(c2, 0.3), c2 - [0, 0, 0.3])


def test_outward_normals_on_box():
    m = _box()
    pts = np.array([[0.0, 0.0, -5.0], [15.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    n = outward_normals(m, pts)
    assert np.allclose(n, [[0, 0, -1], [1, 0, 0], [0, 0, 1]], atol=1e-6)
    # 面法線が内向きのメッシュでも外向きに直す
    inv = m.copy()
    inv.invert()
    assert np.allclose(outward_normals(inv, pts), [[0, 0, -1], [1, 0, 0], [0, 0, 1]], atol=1e-6)


def test_union_shift_protrusion_and_3mf_roundtrip(tmp_path):
    m = _box()
    cfg = SupportCfg()
    pts = np.array([[-10.0, -5.0, -5.0], [10.0, 5.0, -5.0], [0.0, 0.0, -5.0]])
    tb = add_tip_balls(m, pts, cfg)
    assert tb.radius_mm == 0.3 and tb.faces > len(m.faces)
    assert tb.protrusion_mm == pytest.approx(0.3, abs=1e-3)                 # 球が下面から半径分だけ突き出す
    assert tb.mesh.is_watertight and tb.mesh.volume > m.volume              # 和集合（球の下半分の体積が足される）
    assert tb.mesh.volume == pytest.approx(m.volume + 3 * (2 / 3) * np.pi * 0.3 ** 3, rel=0.02)
    assert np.allclose(tb.mesh.bounds.mean(axis=0), 0, atol=1e-6)           # 3MF の規約: 外接箱の中心が原点
    assert np.allclose(tb.shift, [0, 0, -0.15], atol=1e-3)                  # 外接箱が下に 0.3 広がる → 中心が 0.15 下がる
    assert np.allclose(tb.bottoms, pts - [0, 0, 0.3])
    assert np.allclose(tb.points_for_slicer, pts - [0, 0, 0.3] - tb.shift)   # 和集合座標では +0.15
    assert tb.item_offset(0.0) == pytest.approx((0.0, 0.0))
    assert tb.elevation_for_slicer(5.0) == pytest.approx(4.7005, abs=1e-9)        # 突き出し 0.3 を引き、層の境界から 0.5 µm 外す
    # 3MF 往復: 点は和集合座標、build item は補正後の位置。読み戻して部品座標に直すと最下点に一致
    ox, oy = tb.item_offset(0.0)
    path = str(tmp_path / "t.3mf")
    write_3mf(path, [ObjectEntry("a#1", tb.mesh, 20.0 + ox, 30.0 + oy, 0.0, tb.points_for_slicer)], cfg.head_radius_mm)
    back = read_3mf(path)[0]
    assert back.head_radius == pytest.approx(0.10)
    assert np.allclose(back.points + tb.shift, tb.bottoms, atol=1e-5)
    assert back.z == pytest.approx(-tb.mesh.bounds[0][2])                    # 和集合の最下点（球の底）が z = 0
    # 和集合座標の点をベッド座標に直すと、元の部品座標の点を直したものと一致する（部品の最下面を elevation に置く）
    bed_union = local_to_bed(back.points, back.x, back.y, 0.0, -tb.mesh.bounds[0][2] + tb.elevation_for_slicer(5.0))
    bed_part = local_to_bed(tb.bottoms, 20.0, 30.0, 0.0, -m.bounds[0][2] + 5.0)
    assert np.allclose(bed_union, bed_part + [0, 0, 0.0005], atol=1e-6)      # 層の境界から外す 0.5 µm だけ高い
    assert bed_part[:, 2] == pytest.approx(5.0 - 0.3)                        # 最下点は部品の最下面 5.0 の 0.3 下
    assert np.allclose(bed_union[:, 2], 5.0 + LAYER_EPS_MM - 0.3)             # PrusaSlicer 側では LAYER_EPS_MM（0.5 µm）高い


def test_shift_with_rotation_and_side_ball():
    """外接箱が XY に広がる場合（側面近くの下向き面は箱では作れないので、球を側面に付けて XY のずれを確かめる）。"""
    m = _box()
    cfg = SupportCfg()
    pts = np.array([[15.0, 0.0, 0.0]])                                      # +X の側面（法線 +X）: 球が X に 0.3 突き出す
    tb = add_tip_balls(m, pts, cfg)
    assert np.allclose(tb.shift, [0.15, 0, 0], atol=1e-3) and tb.protrusion_mm == pytest.approx(0.0, abs=1e-6)
    assert tb.item_offset(0.0) == pytest.approx((0.15, 0.0), abs=1e-3)
    assert tb.item_offset(90.0) == pytest.approx((0.0, 0.15), abs=1e-3)      # 回転 90° では +Y にずれる


def test_tip_ball_off_keeps_old_behaviour():
    s = SupportCfg(tip_ball=False)
    assert s.tip_ball is False and s.head_front_diameter_mm == 0.20          # 先端径は設定値のまま（球なし）
    a = support_args(s)
    assert a[a.index("--support-object-elevation") + 1] == "5" and a[a.index("--material-ow-branchingsupport-head-front-diameter") + 1] == "0.2"
    a2 = support_args(replace(s, elevation_mm=4.7))
    assert a2[a2.index("--support-object-elevation") + 1] == "4.7" and a2[a2.index("--branchingsupport-object-elevation") + 1] == "4.7"


def test_attach_normal_point_is_on_sphere_along_normal():
    """normal: 球面上で中心からの距離 r、方向が元の面の法線。平面では bottom と一致し、斜面では一致しない。"""
    r = 0.3
    pts = np.array([[1.0, 2.0, -5.0], [1.0, 2.0, -5.0], [0.0, 0.0, 0.0]])
    n = np.array([[0.0, 0.0, -1.0], [np.sqrt(0.5), 0.0, -np.sqrt(0.5)], [1.0, 0.0, 0.0]])
    c = ball_centers(pts, n, r, 0.3)
    q = ball_normal_points(c, n, r)
    d = q - c
    assert np.allclose(np.linalg.norm(d, axis=1), r)                                  # 球面上（中心から r）
    assert np.allclose(d / r, n)                                                      # 方向 = 法線
    b = ball_bottoms(c, r)
    assert np.allclose(q[0], b[0])                                                    # 平らな下面では最下点と同じ
    assert not np.allclose(q[1], b[1]) and np.linalg.norm(q[1] - b[1]) == pytest.approx(2 * r * np.sin(np.radians(22.5)), abs=1e-9)   # 45° の斜面では 0.23 mm 離れる
    assert q[1][2] > b[1][2]                                                          # 斜面の点は最下点より上


def test_add_tip_balls_attach_switch():
    m = _box()
    pts = np.array([[0.0, 0.0, -5.0], [15.0, 0.0, 0.0]])                                # 下面と +X 側面
    tb_n = add_tip_balls(m, pts, SupportCfg(tip_attach="normal"))
    tb_b = add_tip_balls(m, pts, SupportCfg(tip_attach="bottom"))
    assert tb_n.attach == "normal" and tb_b.attach == "bottom"
    assert np.allclose(tb_n.attach_points[0], tb_b.attach_points[0])                   # 下面: 同じ
    assert np.allclose(tb_n.attach_points[1], [15.3, 0.0, 0.0]) and np.allclose(tb_b.attach_points[1], [15.0, 0.0, -0.3])   # 側面: 法線の延長 / 最下点
    assert np.allclose(tb_n.points_for_slicer, tb_n.attach_points - tb_n.shift)
    assert np.allclose(tb_n.shift, tb_b.shift) and tb_n.protrusion_mm == tb_b.protrusion_mm   # 球の形は同じなので補正は同じ
