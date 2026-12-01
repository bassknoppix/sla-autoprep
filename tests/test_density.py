"""累積方式の本数（実際の形状）と、点の縁からの距離・最小間隔・格子による高密度配置。"""
import math

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Point, box

from sla_autoprep.prep.config import SupportCfg
from sla_autoprep.prep.geometry import load_part, slice_layers, stack_from_polygons
from sla_autoprep.prep.islands import plan_support_points

LH = 0.05


def test_flat_block_needs_120_per_cm2_at_birth_only():
    # 30×20 = 6 cm² の平らな底: 出現層で 120 本/cm² × 6 = 720 本。以降は断面が同じで密度が下がる（480 → 360）ので増えない
    m = trimesh.creation.box(extents=(30, 20, 10))
    m.apply_translation(-m.bounds.mean(axis=0))
    cfg = SupportCfg()
    plan = plan_support_points(slice_layers(m, LH), cfg, mesh=m)
    s = plan.summary()
    assert s["required_peak"] == 720 and s["required_peak_layer"] == 0 and s["planned_total"] == 720
    i = plan.islands[0]
    assert [t[3] for t in i.trace[:11]] == [720] * 10 + [600]   # 帯 10 層 120 / 20 層 100: 年齢 10 で 100 × 6 = 600
    assert i.placed == 720 and i.shortfall_max == 0 and i.fallback == 0
    assert i.tip_points == 720 and all(m["spacing"] == 0.6 for m in plan.meta)   # 出現層は先端（年齢 0）なので 0.6 間隔で選ぶ
    pts = plan.points
    # 縁から edge_margin 内側、底面上、先端の最小間隔 0.6 を守る（720 本は格子から選んで入れる）
    assert np.all(np.abs(pts[:, 0]) <= 15 - cfg.edge_margin_mm + 1e-6)
    assert np.all(np.abs(pts[:, 1]) <= 10 - cfg.edge_margin_mm + 1e-6)
    assert np.all(np.abs(pts[:, 2] + 5.0) < 1e-6)
    d, _ = cKDTree(pts).query(pts, k=2)
    assert d[:, 1].min() >= cfg.tip_min_spacing_mm - 1e-6


def test_knob_flange_adds_deficit_on_new_face():
    # 半径 6 の柱 14 mm の上に半径 12 のフランジ（ダミー部品 samples/knob.stl と同じ）
    layers = [[Point(0, 0).buffer(6, 64)]] * 280 + [[Point(0, 0).buffer(12, 64)]] * 80
    cfg = SupportCfg(critical_angle_deg=0.0)
    plan = plan_support_points(stack_from_polygons(layers, LH), cfg)
    isl = plan.islands[0]
    a0, a1 = layers[0][0].area / 100, layers[280][0].area / 100
    r0, r1 = math.ceil(120 * a0 - 1e-9), math.ceil(60 * a1 - 1e-9)       # 136 と 272
    assert [t[3] for t in isl.trace if t[0] in (0, 279, 280)] == [r0, math.ceil(60 * a0 - 1e-9), r1]
    assert isl.placed == r1 and isl.required_max == r1 and isl.required_max_layer == 280
    flange = plan.points[[m["layer"] == 280 for m in plan.meta]]
    assert len(flange) == r1 - r0                                                  # 不足分だけ
    assert np.all(np.hypot(flange[:, 0], flange[:, 1]) >= 6 - 1e-6)               # フランジ下面にだけ置く
    assert np.all(np.abs(flange[:, 2] - 14.0) < 1e-6)


def test_candidate_angle_levels_follow_critical_angle():
    # 幅 40 mm、片側が θ で寝ている斜面: 層ごとに lh/tan(θ) ずつ広がる（θ は水平からの角）
    def stack(theta_deg, n=200):
        g = LH / math.tan(math.radians(theta_deg))
        return stack_from_polygons([[box(0, 0, 40, 5 + i * g)] for i in range(n)], LH)
    cfg = SupportCfg(critical_angle_deg=40.0, min_points_per_island=0)
    # 水平から 30°（臨界角 40° より寝ている）: 斜面の候補は段階 0
    p = plan_support_points(stack(30), cfg)
    pool = p.pool
    slope = pool.y > 5.5
    assert slope.sum() > 0 and np.all(pool.angle[slope & (pool.birth >= 0)] == 0)
    # 水平から 70°（臨界角より立っている）: 斜面の候補は緩和した段階 1（0°）でしか入らない
    p = plan_support_points(stack(70), cfg)
    pool = p.pool
    slope = (pool.y > 5.5) & (pool.birth >= 0)
    assert slope.sum() > 0 and np.all(pool.angle[slope] == 1)
    # 臨界角 0 なら段階は常に 0
    p0 = plan_support_points(stack(70), SupportCfg(critical_angle_deg=0.0, min_points_per_island=0))
    assert np.all(p0.pool.angle[p0.pool.birth >= 0] == 0)


def test_min_spacing_and_margin_on_ring():
    m = trimesh.creation.annulus(r_min=8, r_max=12, height=8)
    m.apply_translation(-m.bounds.mean(axis=0))
    cfg = SupportCfg()
    plan = plan_support_points(slice_layers(m, LH), cfg, mesh=m)
    pts = plan.points
    s = plan.summary()
    assert s["required_peak"] == 300 and s["planned_total"] == 300 and s["shortfall_max"] == 0   # 120 × 2.497
    r = np.hypot(pts[:, 0], pts[:, 1])
    inner = [m_["fallback"] == 0 for m_ in plan.meta]
    assert np.all(r[inner] >= 8 + cfg.edge_margin_mm - 0.05) and np.all(r[inner] <= 12 - cfg.edge_margin_mm + 0.05)
    assert np.all(r >= 8 + cfg.edge_margin_mm / 2 - 0.05) and np.all(r <= 12 - cfg.edge_margin_mm / 2 + 0.05)   # 緩和は margin/2 まで
    assert s["fallback_points"] <= 5
    d, _ = cKDTree(pts).query(pts, k=2)
    assert d[:, 1].min() >= cfg.tip_min_spacing_mm - 1e-6        # 出現層（先端）の点なので 0.6


def test_deterministic_plan():
    m = trimesh.creation.box(extents=(12, 8, 3))
    m.apply_translation(-m.bounds.mean(axis=0))
    a = plan_support_points(slice_layers(m, LH), SupportCfg(), mesh=m).points
    b = plan_support_points(slice_layers(m, LH), SupportCfg(), mesh=m).points
    assert np.array_equal(a, b) and len(a) == 116
