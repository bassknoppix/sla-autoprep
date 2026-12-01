"""配置が gap / margin を守り、外接箱より密に入り、同じ入力で同じ結果になること。"""
import numpy as np
import pytest
from dataclasses import replace
from shapely import affinity
from shapely.geometry import Polygon, box

from sla_autoprep.prep.config import CenterKeepout, PlacementCfg
from sla_autoprep.prep.placement import PartSpec, exposure_profile, keepout_band, max_count_by_exposure, place_all


def centered_box(w, h):
    return box(-w / 2, -h / 2, w / 2, h / 2)


def L_shape(size=40, notch=25):
    # 右上に notch×notch の切り欠きがある L 字（外接箱の中心を原点に）
    p = Polygon([(0, 0), (size, 0), (size, size - notch), (size - notch, size - notch), (size - notch, size), (0, size)])
    return Polygon([(x - size / 2, y - size / 2) for x, y in p.exterior.coords])


def check_plate(plate, cfg, bed_w, bed_h):
    assert plate.min_gap() >= cfg.gap_mm - 1e-6
    assert plate.min_margin() >= cfg.margin_mm - 1e-6
    for it in plate.items:
        b = it.poly.bounds
        assert b[0] >= cfg.margin_mm - 1e-6 and b[1] >= cfg.margin_mm - 1e-6
        assert b[2] <= bed_w - cfg.margin_mm + 1e-6 and b[3] <= bed_h - cfg.margin_mm + 1e-6


NO_EXPO = dict(max_exposure_pct=0.0)      # 従来の固定 gap（露光面積上限なし）
BOARD = (36.0, 5.0, 150.0)                 # 細長い板（幅、奥行き [mm]、最大断面 [mm²]）


def board_specs(n):
    return [PartSpec("s", f"s#{i:03d}", centered_box(BOARD[0], BOARD[1]), data=dict(area_per_layer_mm2=[BOARD[2]] * 10)) for i in range(n)]


def test_footprint_is_full_shadow():
    # 外形は全三角形の投影の和集合。trimesh の projected は片側を向いた面だけから輪郭を作るので面積を取りこぼすことがある。
    # ここでは上面の半分の向きを裏返した箱で取りこぼしを起こす（projected は 300 mm²）
    import trimesh
    from sla_autoprep.prep.geometry import footprint
    m = trimesh.creation.box(extents=[30, 20, 10]).subdivide().subdivide()
    up = np.where(m.face_normals[:, 2] > 0.5)[0][::2]
    f = m.faces.copy()
    f[up] = f[up][:, ::-1]
    fp = footprint(trimesh.Trimesh(m.vertices, f, process=False))
    assert fp.area == pytest.approx(600.0) and fp.bounds == pytest.approx((-15, -10, 15, 10))
    # 立てた輪: 影は 16 × 5 の長方形。穴は真上から見えないので無い。実在の穴（寝かせた輪の内側）は残す
    washer = trimesh.creation.annulus(r_min=3, r_max=8, height=5, sections=64)
    standing = washer.copy()
    standing.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    fs = footprint(standing)
    assert fs.geom_type == "Polygon" and not fs.interiors and fs.area == pytest.approx(80.0)
    fl = footprint(washer)
    assert fl.geom_type == "Polygon" and len(fl.interiors) == 1 and Polygon(fl.interiors[0]).area == pytest.approx(np.pi * 9, rel=0.01)


def test_boxes_respect_gap_and_margin():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, **NO_EXPO)
    specs = [PartSpec("a", f"a#{i}", centered_box(30, 20)) for i in range(4)] + \
            [PartSpec("b", f"b#{i}", centered_box(24, 24)) for i in range(3)]
    plates = place_all(specs, 218.88, 122.88, cfg)
    assert len(plates) == 1
    check_plate(plates[0], cfg, 218.88, 122.88)
    assert len(plates[0].items) == 7


def test_deterministic():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, **NO_EXPO)
    specs = [PartSpec("a", f"a#{i}", centered_box(30, 20)) for i in range(3)] + [PartSpec("L", "L#1", L_shape())]
    r1 = [(it.name, it.x, it.y, it.rot_deg) for it in place_all(specs, 218.88, 122.88, cfg)[0].items]
    r2 = [(it.name, it.x, it.y, it.rot_deg) for it in place_all(list(specs), 218.88, 122.88, cfg)[0].items]
    assert r1 == r2


def test_denser_than_bounding_boxes():
    # 70×70 のプレート（余白 5 → 内側 60）に 40×40 の外接箱を 2 つは並べられないが、
    # L 字の切り欠きに 2 つ目の L 字が入るので 1 枚に収まる
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, grid_mm=1.0, center_keepout=CenterKeepout(enabled=False), **NO_EXPO)   # 70 mm の小さなプレートなので中央帯は切る
    specs = [PartSpec("L", "L#1", L_shape()), PartSpec("L", "L#2", L_shape())]
    plates = place_all(specs, 70, 70, cfg)
    assert len(plates) == 1 and len(plates[0].items) == 2
    check_plate(plates[0], cfg, 70, 70)
    a, b = plates[0].items
    assert a.poly.bounds[2] - a.poly.bounds[0] == pytest.approx(40)
    # 外接箱は重なっている（= 外接箱より密）
    ab, bb = a.poly.bounds, b.poly.bounds
    assert ab[0] < bb[2] and bb[0] < ab[2] and ab[1] < bb[3] and bb[1] < ab[3]


def test_overflow_goes_to_second_plate():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, **NO_EXPO)
    specs = [PartSpec("c", f"c#{i}", centered_box(50, 50)) for i in range(5)]
    plates = place_all(specs, 120, 120, cfg)
    assert [len(p.items) for p in plates] == [4, 1]
    for p in plates:
        check_plate(p, cfg, 120, 120)


def test_too_big_raises():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0)
    with pytest.raises(RuntimeError):
        place_all([PartSpec("x", "x#1", centered_box(300, 10))], 218.88, 122.88, cfg)


def test_no_rotation_by_default():
    cfg = PlacementCfg()
    plates = place_all([PartSpec("a", "a#1", centered_box(100, 20))], 218.88, 122.88, cfg)
    assert plates[0].items[0].rot_deg == 0


# ---------------------------------------------------------------- 中央帯（1 層目の切れ目の上にモデルを置かない）
BED_W, BED_H = 218.88, 122.88


def test_center_keepout_splits_fill_above_and_below_band():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, center_keepout=CenterKeepout(enabled=True, axis="x", cut_width_mm=0.5, clearance_mm=3.0), **NO_EXPO)
    band = keepout_band(BED_W, BED_H, cfg)
    assert band.bounds == pytest.approx((0, 61.44 - 3.25, BED_W, 61.44 + 3.25))
    # 30×20 の箱を 20 個: 下半分（y 5〜58.19 → 2 段）と上半分（64.69〜117.88 → 2 段）に分かれて 1 枚に入る
    specs = [PartSpec("a", f"a#{i}", centered_box(30, 20)) for i in range(20)]
    plates = place_all(specs, BED_W, BED_H, cfg)
    assert len(plates) == 1 and len(plates[0].items) == 20
    check_plate(plates[0], cfg, BED_W, BED_H)
    below = [it for it in plates[0].items if it.poly.bounds[3] <= 61.44]
    above = [it for it in plates[0].items if it.poly.bounds[1] >= 61.44]
    assert len(below) + len(above) == 20 and below and above
    for it in plates[0].items:
        assert it.poly.distance(band) >= cfg.gap_mm - 1e-6          # 帯（余裕込み）から gap 以上
        b = it.poly.bounds
        assert b[3] <= 61.44 - 3.25 - 1.0 + 1e-6 or b[1] >= 61.44 + 3.25 + 1.0 - 1e-6
    assert plates[0].min_keepout_distance() == pytest.approx(1.0, abs=1e-6)   # 帯の上端＋gap にぴったり付く
    # 無効なら帯をまたいで詰まり、距離は None
    cfg0 = PlacementCfg(gap_mm=1.0, margin_mm=5.0, center_keepout=CenterKeepout(enabled=False), **NO_EXPO)
    plates0 = place_all(specs, BED_W, BED_H, cfg0)
    assert plates0[0].keepout is None and plates0[0].min_keepout_distance() is None
    assert any(it.poly.bounds[1] < 61.44 < it.poly.bounds[3] for it in plates0[0].items)


def test_center_keepout_axis_y_and_overflow_to_next_plate():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, center_keepout=CenterKeepout(enabled=True, axis="y", cut_width_mm=0.5, clearance_mm=3.0), **NO_EXPO)
    band = keepout_band(BED_W, BED_H, cfg)
    assert band.bounds == pytest.approx((109.44 - 3.25, 0, 109.44 + 3.25, BED_H))
    # 100×50 の板は左右それぞれに 1 枚ずつしか入らない（横 100 ＋ gap で 2 枚は 201 > 101.19）→ 3 枚目は次のプレート
    specs = [PartSpec("p", f"p#{i}", centered_box(100, 50)) for i in range(5)]
    plates = place_all(specs, BED_W, BED_H, cfg)
    assert [len(p.items) for p in plates] == [4, 1]
    for p in plates:
        for it in p.items:
            assert it.poly.distance(band) >= cfg.gap_mm - 1e-6


# ---------------------------------------------------------------- 露光面積上限（最大個数と間隔の二分探索）
def box_specs(n, w=30, h=20, prefix="a"):
    """w×h の箱。層ごとの断面積は w×h が 10 層分（mm²）。"""
    return [PartSpec("a", f"{prefix}#{i:02d}", centered_box(w, h), data=dict(area_per_layer_mm2=[float(w * h)] * 10)) for i in range(n)]


def test_exposure_area_basis():
    k = CenterKeepout(enabled=True, axis="x", cut_width_mm=0.5, clearance_mm=3.0)
    a = PlacementCfg(margin_mm=5.0, center_keepout=k).exposure_areas(BED_W, BED_H)
    assert a["basis"] == "placeable" and a["display_mm2"] == pytest.approx(BED_W * BED_H)
    assert a["placeable_mm2"] == pytest.approx(208.88 * 112.88 - 6.5 * 208.88) and a["basis_mm2"] == a["placeable_mm2"]
    # 帯が無効なら余白だけ、axis y なら帯は縦
    a0 = PlacementCfg(margin_mm=5.0, center_keepout=CenterKeepout(enabled=False)).exposure_areas(BED_W, BED_H)
    assert a0["placeable_mm2"] == pytest.approx(208.88 * 112.88) and a0["band_mm2"] == 0
    ay = PlacementCfg(margin_mm=5.0, center_keepout=CenterKeepout(enabled=True, axis="y")).exposure_areas(BED_W, BED_H)
    assert ay["band_mm2"] == pytest.approx(6.5 * 112.88)
    # display 基準なら印刷領域全体
    ad = PlacementCfg(margin_mm=5.0, center_keepout=k, exposure_area_basis="display").exposure_areas(BED_W, BED_H)
    assert ad["basis_mm2"] == pytest.approx(BED_W * BED_H)
    with pytest.raises(ValueError, match="exposure_area_basis"):
        PlacementCfg(exposure_area_basis="plate")


def test_max_count_reduced_by_placeable_basis():
    # 細長い板（最大断面 150 mm²）: 印刷領域全体なら 71 個、配置できる面積なら 59 個
    boards = board_specs(200)
    assert max_count_by_exposure(boards, BED_W * BED_H * 0.4) == 71
    assert max_count_by_exposure(boards, PlacementCfg().exposure_areas(BED_W, BED_H)["basis_mm2"] * 0.4) == 59


def test_max_count_by_exposure_sums_same_layers():
    limit = 218.88 * 122.88 * 0.4                        # 10758 mm²
    assert max_count_by_exposure(box_specs(25), limit) == 17            # 17 × 600 = 10200 ≤ 10758 < 18 × 600
    # 種類が違っても層ごとの合計: 10 層の 600 mm² と、層 10〜19 だけ 1000 mm² の部品は層が重ならないので別々に数える
    tall = PartSpec("t", "t#1", centered_box(10, 10), data=dict(area_per_layer_mm2=[0.0] * 10 + [1000.0] * 10))
    assert exposure_profile(box_specs(2) + [tall]).tolist() == [1200.0] * 10 + [1000.0] * 10
    assert max_count_by_exposure([tall] + box_specs(25), limit) == 18                   # tall ＋ 17 個
    assert max_count_by_exposure(box_specs(3), 100.0) == 1                              # 1 個で超えても 1 個は置く


def test_single_type_uses_full_grid_and_equal_spacing():
    """部品 1 種類: 領域ごとに完全な格子（列は幅に入る最大）を選び、均等割りで配置する。"""
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=40.0, exposure_tolerance_pct=3.0)
    # 30×20 の箱: 領域 208.88 × 53.19 → 6 列 × 最大 2 行。6×(r1 + r2) = 6 / 12 / 18 / 24 個 → 32.4 %（12）は目標 ± 3 % に入らず、目標以下で最大の 12 個
    plates = place_all(box_specs(25), BED_W, BED_H, cfg)
    assert [len(p.items) for p in plates] == [12, 12, 1]
    e = plates[0].exposure
    g = e["grid"]
    assert g["method"] == "grid" and g["chosen"] == [[6, 1], [6, 1]] and "警告" in g["reason"] and g["warning"]
    assert e["estimate_pct"] == pytest.approx(12 * 600 / cfg.exposure_areas(BED_W, BED_H)["basis_mm2"] * 100, abs=0.05)
    # 均等割り: 列の間隔 = (208.88 − 6×30)/7、行の間隔 = (53.19 − 20)/2。部品どうしも領域の端も同じ
    sx, sy = (208.88 - 180) / 7, (53.19 - 20) / 2
    assert g["spacing"][0]["x_mm"] == pytest.approx(sx) and g["spacing"][0]["y_mm"] == pytest.approx(sy)
    xs = sorted({round(it.poly.bounds[0], 4) for it in plates[0].items})
    assert xs[0] == pytest.approx(5 + sx, abs=1e-3) and xs[1] - xs[0] == pytest.approx(30 + sx, abs=1e-3)
    ys = sorted({round(it.poly.bounds[1], 4) for it in plates[0].items})
    assert ys[0] == pytest.approx(5 + sy, abs=1e-3) and ys[1] == pytest.approx(64.69 + sy, abs=1e-3)
    assert plates[0].min_gap() == pytest.approx(min(sx, sy)) and plates[0].gap == pytest.approx(min(sx, sy))
    check_plate(plates[0], cfg, BED_W, BED_H)
    # 残り 1 個: 個数はジョブの残りがそのまま入る格子（列数も自由）で決め、満杯（12 個）に届かないので auto では均等分散（cvt）。
    # フォールバック先はその格子
    g3 = plates[2].exposure["grid"]
    assert plates[0].layout == plates[1].layout == "grid" and plates[2].layout == "cvt" and g3["method"] == "cvt" and g3["full_n"] == 12
    assert g3["grid_fallback"]["chosen"] in ([[1, 1], [0, 0]], [[0, 0], [1, 1]])


def test_grid_choice_closest_to_target_within_tolerance():
    from sla_autoprep.prep.placement import choose_grid, grid_candidates
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=40.0, exposure_tolerance_pct=3.0)
    basis = cfg.exposure_areas(BED_W, BED_H)["basis_mm2"]
    # 細長い板（36 × 5、最大断面 150 mm²）: 5 列 × 最大 8 行 × 2 領域。40 ± 3 % = 55〜63 個
    cands = grid_candidates(BED_W, BED_H, cfg, BOARD[0], BOARD[1], BOARD[2], basis, full_width=True)
    assert all(c["grid"][0][0] == 5 and c["grid"][1][0] in (0, 5) for c in cands if c["grid"][0][0])
    best, why = choose_grid(cands, 40.0, 3.0)
    assert best["n"] == 60 and [tuple(g) for g in best["grid"]] == [(5, 6), (5, 6)] and best["pct"] == pytest.approx(60 * 150 / basis * 100)
    assert "目標に最も近い" in why
    # 同じ N の候補（5×5 + 5×7 も 60）より行数の揃ったものを選ぶ。55 個（37.1 %）より 60（40.5 %）が近い
    # 許容幅を 0 にすると範囲内が無く、目標以下で最大（55）を警告付きで選ぶ
    best0, why0 = choose_grid(cands, 40.0, 0.0)
    assert best0["n"] == 55 and "警告" in why0
    # ジョブの残りが少ないとき: 40 個ならそのまま（5×4 + 5×4）、38 個なら列数を変えた格子で余りなく
    any_cols = grid_candidates(BED_W, BED_H, cfg, BOARD[0], BOARD[1], BOARD[2], basis, full_width=False)
    b40, _ = choose_grid(cands, 40.0, 3.0, want=40, cands_any_cols=any_cols)
    assert b40["n"] == 40 and [tuple(g) for g in b40["grid"]] == [(5, 4), (5, 4)]
    b38, w38 = choose_grid(cands, 40.0, 3.0, want=38, cands_any_cols=any_cols)
    assert b38["n"] == 38 and "そのまま入る" in w38
    # 最小間隔を下回る格子は候補に入らない: 行の等間隔 (53.19 − r×5)/(r+1) ≥ 1 → r ≤ 8（r = 9 では 0.82）
    assert max(r for c in cands for _, r in c["grid"]) == 8
    cfg_wide = PlacementCfg(gap_mm=5.0, margin_mm=5.0, max_exposure_pct=40.0)
    cands5 = grid_candidates(BED_W, BED_H, cfg_wide, BOARD[0], BOARD[1], BOARD[2], basis, full_width=True)
    assert max(r for c in cands5 for _, r in c["grid"]) == 4 and all(c["grid"][0][0] in (0, 4) for c in cands5)   # 5 列では等間隔 4.81 < 5 なので 4 列


def test_multi_type_rows_are_equalized():
    """複数種類（layout = "rows"。従来の仮の方式）: 左下詰めの後、行の中で幅方向に等間隔、行どうしを高さ方向に等間隔。重なりは生じない。"""
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=40.0, layout="rows")
    specs = [PartSpec("a", f"a#{i}", centered_box(30, 20), data=dict(area_per_layer_mm2=[600.0] * 10)) for i in range(4)] + \
            [PartSpec("b", f"b#{i}", centered_box(24, 24), data=dict(area_per_layer_mm2=[576.0] * 10)) for i in range(3)]
    plates = place_all(specs, BED_W, BED_H, cfg)
    assert len(plates) == 1 and len(plates[0].items) == 7 and plates[0].exposure["grid"]["method"] == "rows"
    check_plate(plates[0], cfg, BED_W, BED_H)
    assert plates[0].min_gap() > 2.0                                   # 固定 1 mm から広がる（1 つの帯に 7 個: (208.88 − 192)/8 = 2.11）
    for it in plates[0].items:
        for jt in plates[0].items:
            if it is not jt:
                assert not it.poly.intersects(jt.poly)
    cfg0 = PlacementCfg(gap_mm=1.0, margin_mm=5.0, **NO_EXPO)
    assert place_all(specs, BED_W, BED_H, cfg0)[0].min_gap() == pytest.approx(1.0, abs=1e-6)


def test_exposure_limit_multi_type_caps_count():
    """複数種類では従来どおり面積順に露光上限で個数を切る（分母 = 配置できる面積の 40 %）。"""
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=40.0)
    specs = box_specs(13, prefix="a") + [PartSpec("b", f"b#{i}", centered_box(30, 20), data=dict(area_per_layer_mm2=[600.0] * 10)) for i in range(12)]
    plates = place_all(specs, BED_W, BED_H, cfg)
    assert [len(p.items) for p in plates] == [14, 11]
    e = plates[0].exposure
    assert e["enabled"] and e["max_count"] == 14 and e["placed"] == 14 and e["areas"]["basis"] == "placeable"
    assert e["estimate_mm2"] == pytest.approx(14 * 600) and e["estimate_pct"] == pytest.approx(14 * 600 / e["areas"]["placeable_mm2"] * 100)
    cfg_d = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=40.0, exposure_area_basis="display")
    assert [len(p.items) for p in place_all(specs, BED_W, BED_H, cfg_d)] == [17, 8]


def test_exposure_disabled_keeps_fixed_gap():
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=0.0)
    plates = place_all(box_specs(25), BED_W, BED_H, cfg)
    assert plates[0].gap == 1.0 and plates[0].exposure["enabled"] is False and plates[0].exposure["max_count"] is None
    assert len(plates[0].items) == 24 and plates[0].min_gap() == pytest.approx(1.0, abs=1e-6)
    # 層ごとの断面積が無い部品（data 無し）でも落ちない
    cfg2 = PlacementCfg(gap_mm=1.0, margin_mm=5.0, max_exposure_pct=40.0)
    plates2 = place_all([PartSpec("a", f"a#{i}", centered_box(30, 20)) for i in range(3)], BED_W, BED_H, cfg2)
    assert len(plates2) == 1 and plates2[0].exposure["estimate_mm2"] == 0.0


# ---------------------------------------------------------------- 均等分散（cvt、重心ボロノイ分割）
def mixed_specs():
    """4 種類 10 個（ダミー部品に似た大きさ）。最大断面は外形の面積。"""
    from shapely.geometry import Point
    disc = Point(0, 0).buffer(12, 32)
    out = []
    for key, fp, cnt in (("block", centered_box(30, 20), 2), ("knob", disc, 3), ("plate", centered_box(40, 27), 2), ("ring", disc.difference(Point(0, 0).buffer(8, 32)), 3)):
        out += [PartSpec(key, f"{key}#{k + 1}", fp, data=dict(area_per_layer_mm2=[float(fp.area)] * 10)) for k in range(cnt)]
    return out


def check_cvt_plate(plate, cfg, bed_w=BED_W, bed_h=BED_H):
    """全組の本体間隔 ≥ gap、余白、中央帯（本体から帯まで ≥ gap）。"""
    check_plate(plate, cfg, bed_w, bed_h)
    band = keepout_band(bed_w, bed_h, cfg)
    for it in plate.items:
        if band is not None:
            assert it.poly.distance(band) >= cfg.gap_mm - 1e-9
    for i, it in enumerate(plate.items):
        for jt in plate.items[i + 1:]:
            assert it.poly.distance(jt.poly) >= cfg.gap_mm - 1e-9


def test_cvt_initial_grid_and_iterations_are_deterministic():
    from sla_autoprep.prep.cvt import initial_grid
    # 初期格子: 列 = round(√(n × 幅/高さ))、1 行に並ぶ最大個数を超えない。行ごとの個数はできるだけ均等
    pts, (c, r) = initial_grid(5, (5, 5, 213.88, 58.19))
    assert (c, r) == (4, 2) and len(pts) == 5 and [round(p[1], 4) for p in pts] == [round(5 + 53.19 / 4, 4)] * 3 + [round(5 + 53.19 * 3 / 4, 4)] * 2
    pts2, (c2, r2) = initial_grid(20, (5, 5, 213.88, 58.19), part_w=BOARD[0], gap=1.0)
    assert (c2, r2) == (5, 4) and initial_grid(20, (5, 5, 213.88, 58.19), part_w=BOARD[0], gap=1.0) == (pts2, (c2, r2))
    cfg = PlacementCfg(layout="cvt")
    r1 = place_all(mixed_specs(), BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))[0]
    r2 = place_all(list(mixed_specs()), BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))[0]
    assert [(it.name, it.x, it.y) for it in r1.items] == [(it.name, it.x, it.y) for it in r2.items]
    assert r1.exposure["grid"]["iterations"] == r2.exposure["grid"]["iterations"] and r1.exposure["grid"]["final_move_mm"] == r2.exposure["grid"]["final_move_mm"]
    # 画素格子（ベッド中央から整数画素）に丸まっている
    for it in r1.items:
        assert abs((it.x - BED_W / 2) / 0.019 - round((it.x - BED_W / 2) / 0.019)) < 1e-6
        assert abs((it.y - BED_H / 2) / 0.024 - round((it.y - BED_H / 2) / 0.024)) < 1e-6


@pytest.mark.parametrize("axis", ["x", "y"])
def test_cvt_respects_gap_margin_and_keepout(axis):
    cfg = PlacementCfg(layout="cvt", center_keepout=CenterKeepout(enabled=True, axis=axis))
    plate = place_all(mixed_specs(), BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))[0]
    assert plate.layout == "cvt" and len(plate.items) == 10 and not plate.warnings
    check_cvt_plate(plate, cfg)
    # 均等に散る: 最近接の本体間隔は固定 gap（1 mm）よりずっと広い
    assert plate.exposure["layout_eval"]["nearest_gap_mm"]["min"] > 5.0
    # 部品 1 種類（細長い 36 × 5 の板）10 個も満たす
    boards = board_specs(10)
    p2 = place_all(boards, BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))[0]
    assert p2.layout == "cvt" and len(p2.items) == 10
    check_cvt_plate(p2, cfg)


def test_cvt_balances_regions_by_exposure_area():
    from sla_autoprep.prep.cvt import assign_regions
    specs = [PartSpec(k, f"{k}#1", centered_box(10, 10), data=dict(area_per_layer_mm2=[a])) for k, a in
             (("a", 600.0), ("b", 500.0), ("c", 400.0), ("d", 300.0), ("e", 200.0), ("f", 100.0))]
    doms = [[(0, 0, 1, 1), (0, 0, 1, 1)] for _ in specs]
    # 大きい順に軽い方へ（同じなら下の領域）: 600→下、500→上、400→上（500 < 600）、300→下（600 < 900）、200→下（900 = 900 → 下）、100→上
    assert assign_regions(specs, doms) == [0, 1, 1, 0, 0, 1]
    # 入らない領域は除く
    doms2 = [[None, (0, 0, 1, 1)]] + doms[1:]
    assert assign_regions(specs, doms2)[0] == 1
    # プレートでも上下の合計が釣り合う
    plate = place_all(mixed_specs(), BED_W, BED_H, PlacementCfg(layout="cvt"))[0]
    init = plate.exposure["grid"]["init"]
    assert [d["count"] for d in init] == [5, 5] and abs(init[0]["area_mm2"] - init[1]["area_mm2"]) <= max(s.footprint.area for s in mixed_specs())


def test_cvt_falls_back_when_it_cannot_satisfy():
    """cvt が条件を満たせないとき、その個数で格子（1 種類）／左下詰め（複数種類）にフォールバックして警告。"""
    k0 = CenterKeepout(enabled=False)
    # 70 × 70、余白 5 → 内側 60 × 60 に 28.5 角を 2 × 2（格子の等間隔 1.0 = gap ちょうど）。safety 1.5 mm では中心の範囲（20.75〜49.25）が足りない
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, center_keepout=k0, layout="cvt", cvt_safety_mm=1.5)
    specs = [PartSpec("a", f"a#{i}", centered_box(28.5, 28.5), data=dict(area_per_layer_mm2=[100.0])) for i in range(4)]
    plate = place_all(specs, 70, 70, cfg)[0]
    assert plate.layout == "fallback" and plate.exposure["grid"]["method"] == "fallback" and plate.exposure["grid"]["violations"]
    assert plate.warnings and "フォールバック" in plate.warnings[0]
    assert sorted((round(it.x, 6), round(it.y, 6)) for it in plate.items) == sorted([(20.25, 20.25), (49.75, 20.25), (20.25, 49.75), (49.75, 49.75)])
    check_plate(plate, cfg, 70, 70)
    # 複数種類は左下詰めのまま
    specs2 = specs[:2] + [PartSpec("b", f"b#{i}", centered_box(28.5, 28.5), data=dict(area_per_layer_mm2=[100.0])) for i in range(2)]
    p2 = place_all(specs2, 70, 70, cfg)[0]
    assert p2.layout == "fallback" and p2.exposure["grid"]["fallback"] == "左下詰め" and len(p2.items) == 4
    assert p2.min_gap() == pytest.approx(1.0, abs=1e-6)


def test_layout_auto_switch():
    # 1 種類: 満杯（格子の N = 12）のプレートは grid、残り 1 個のプレートは cvt
    plates = place_all(box_specs(25), BED_W, BED_H, PlacementCfg())
    assert [p.layout for p in plates] == ["grid", "grid", "cvt"]
    # 細長い板 200 個: 60 / 60 / 60 / 20 → grid / grid / grid / cvt
    boards = board_specs(200)
    ps = place_all(boards, BED_W, BED_H, PlacementCfg(), pixel_mm=(0.019, 0.024))
    assert [len(p.items) for p in ps] == [60, 60, 60, 20] and [p.layout for p in ps] == ["grid", "grid", "grid", "cvt"]
    check_cvt_plate(ps[3], PlacementCfg())
    # 1 種類 10 個（満杯に届かない）→ cvt、複数種類 → cvt
    assert place_all(boards[:10], BED_W, BED_H, PlacementCfg())[0].layout == "cvt"
    assert place_all(mixed_specs(), BED_W, BED_H, PlacementCfg())[0].layout == "cvt"
    # layout = "grid": 全部格子（複数種類は行の均等割り）。"cvt": 満杯のプレートも cvt
    assert [p.layout for p in place_all(box_specs(25), BED_W, BED_H, PlacementCfg(layout="grid"))] == ["grid"] * 3
    assert place_all(mixed_specs(), BED_W, BED_H, PlacementCfg(layout="grid"))[0].layout == "rows"
    assert [p.layout for p in place_all(box_specs(25), BED_W, BED_H, PlacementCfg(layout="cvt"))] == ["cvt"] * 3
    # 露光上限が無効なら従来の固定 gap
    assert place_all(mixed_specs(), BED_W, BED_H, PlacementCfg(max_exposure_pct=0.0))[0].layout == "fixed"
    with pytest.raises(ValueError, match="layout"):
        PlacementCfg(layout="random")


def test_layout_metrics():
    from sla_autoprep.prep.cvt import layout_metrics
    from sla_autoprep.prep.placement import Placed
    from shapely import affinity

    def item(name, x, y, w):
        s = PartSpec(name, name, centered_box(10, 10), data=dict(area_per_layer_mm2=[w]))
        return Placed(spec=s, x=x, y=y, rot_deg=0.0, poly=affinity.translate(s.footprint, x, y))

    # 100 × 100 のプレート。A (25, 25) 100、B (75, 75) 300、C (50, 25) 200（中心線 x = 50 をまたぐので左下・右下に半分ずつ）
    items = [item("A", 25, 25, 100.0), item("B", 75, 75, 300.0), item("C", 50, 25, 200.0)]
    m = layout_metrics(items, 100, 100)
    nn = m["nearest_gap_mm"]
    assert nn["min"] == pytest.approx(15.0) and nn["max"] == pytest.approx(float(np.hypot(15, 40)))
    assert nn["mean"] == pytest.approx((15 + 15 + np.hypot(15, 40)) / 3)
    assert m["exposure_centroid_mm"] == [pytest.approx(35000 / 600), pytest.approx(50.0)]
    assert m["centroid_offset_mm"] == [pytest.approx(35000 / 600 - 50), pytest.approx(0.0)]
    assert m["quadrant_mm2"] == dict(lower_left=pytest.approx(200.0), lower_right=pytest.approx(100.0), upper_left=0.0, upper_right=pytest.approx(300.0))
    assert m["quadrant_ratio"] is None                       # 空の区画（左上）がある
    m2 = layout_metrics(items + [item("D", 25, 75, 50.0)], 100, 100)
    assert m2["quadrant_ratio"] == pytest.approx(300.0 / 50.0)
    assert layout_metrics(items[:1], 100, 100)["nearest_gap_mm"] is None


# ---------------------------------------------------------------- 露光の釣り合い（cvt の後の部品の入れ替え）
def test_balance_swaps_improve_monotonically_and_deterministically():
    from sla_autoprep.prep.cvt import _balance_key
    cfg = PlacementCfg(layout="cvt")
    p1 = place_all(mixed_specs(), BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))[0]
    p2 = place_all(list(mixed_specs()), BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))[0]
    assert [(it.name, it.x, it.y) for it in p1.items] == [(it.name, it.x, it.y) for it in p2.items]
    b = p1.exposure["grid"]["balance"]
    assert b["enabled"] and b["applied"] and b["swaps"] >= 1 and b["rounds"][-1]["swaps"] == 0
    # 各巡の入れ替えは目的関数（辞書式: 重心のずれ 0.1 mm 単位、次に 4 区画の比）を真に小さくする
    for rd in b["rounds"]:
        keys = [_balance_key(dict(offset_mm=h["offset_mm"], quadrant_ratio=h["quadrant_ratio"]), b["offset_step_mm"]) for h in rd["history"]]
        assert all(k2 < k1 for k1, k2 in zip(keys, keys[1:]))
    assert b["after"]["offset_mm"] < b["before"]["offset_mm"]
    check_cvt_plate(p1, cfg)
    assert p1.exposure["layout_eval"]["centroid_offset_mm"] == pytest.approx(b["after"]["centroid_offset_mm"])


def test_balance_rejects_swaps_that_break_constraints():
    from sla_autoprep.prep.cvt import balance_exposure
    # 100 × 100、余白 5。横長 W（40 × 4、重い）が下、縦長 T（4 × 40、軽い）が上。入れ替えると重心のずれは 34.5 → 14.5 mm に減るが、
    # T を下の位置（y = 10）に置くと y −10〜30 で余白を割るので採用しない
    cfg = PlacementCfg(center_keepout=CenterKeepout(enabled=False))
    specs = [PartSpec("W", "W#1", centered_box(40, 4), data=dict(area_per_layer_mm2=[1000.0])),
             PartSpec("T", "T#1", centered_box(4, 40), data=dict(area_per_layer_mm2=[100.0]))]
    pos, info = balance_exposure(specs, [(50.0, 10.0), (50.0, 70.0)], 100, 100, cfg, None)
    assert pos == [(50.0, 10.0), (50.0, 70.0)] and info["swaps"] == 0 and info["rejected_by_constraints"] == 1
    # 余白を割らない位置なら入れ替える（W y = 25、T y = 55 → 重心のずれ 22.3 → 2.3 mm。T は y 5〜45 で余白ちょうど）
    pos2, info2 = balance_exposure(specs, [(50.0, 25.0), (50.0, 55.0)], 100, 100, cfg, None)
    assert pos2 == [(50.0, 55.0), (50.0, 25.0)] and info2["swaps"] == 1 and info2["after"]["offset_mm"] < info2["before"]["offset_mm"]


def test_balance_disabled_and_single_type_skipped():
    cfg_off = PlacementCfg(layout="cvt", cvt_balance_exposure=False)
    p = place_all(mixed_specs(), BED_W, BED_H, cfg_off, pixel_mm=(0.019, 0.024))[0]
    b = p.exposure["grid"]["balance"]
    assert b["enabled"] is False and b["swaps"] == 0 and not b["applied"] and b["after"] == b["before"]
    assert p.exposure["layout_eval"]["centroid_offset_mm"] == pytest.approx(b["before"]["centroid_offset_mm"])
    # 1 種類は入れ替えても変わらないので飛ばす（無効と同じ位置）
    boards = board_specs(10)
    on = place_all(boards, BED_W, BED_H, PlacementCfg(), pixel_mm=(0.019, 0.024))[0]
    off = place_all(boards, BED_W, BED_H, PlacementCfg(cvt_balance_exposure=False), pixel_mm=(0.019, 0.024))[0]
    assert on.exposure["grid"]["balance"]["swaps"] == 0 and "1 種類" in on.exposure["grid"]["balance"]["reason"]
    assert [(it.x, it.y) for it in on.items] == [(it.x, it.y) for it in off.items]


def test_support_outline_keeps_gap_to_other_bodies():
    # サポートと他のコピーの本体の距離 ≥ 0.75 mm。サポートの外形（型の投影）を PartSpec.support に渡す
    from sla_autoprep.prep.cvt import check_layout, min_support_body_gap
    body = centered_box(20, 10)
    sup = box(-10, -5, 14, 5)          # +x 側に 4 mm 張り出す
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, support_body_gap_mm=0.75, **NO_EXPO)
    specs = [PartSpec("a", f"a#{i}", body, support=sup) for i in range(12)]
    p = place_all(specs, BED_W, BED_H, cfg)[0]          # 左下詰め
    assert len(p.items) == 12 and p.min_gap() >= 1.0 - 1e-6 and p.min_support_body_gap() >= 0.75 - 1e-6
    y0 = min(it.y for it in p.items)
    xs = sorted(it.x for it in p.items if abs(it.y - y0) < 1e-6)
    assert len(xs) >= 2 and min(b - a for a, b in zip(xs, xs[1:])) == pytest.approx(20 + 4 + 0.75, abs=1e-6)   # 横の隣は張り出し + 0.75
    # 無効（0）なら本体間 1 mm で詰まり、サポートが隣の本体に掛かる
    p0 = place_all(specs, BED_W, BED_H, PlacementCfg(gap_mm=1.0, margin_mm=5.0, support_body_gap_mm=0.0, **NO_EXPO))[0]
    assert p0.min_gap() == pytest.approx(1.0, abs=1e-6) and p0.min_support_body_gap() == 0.0
    # cvt（複数種類）でも押し戻し・厳密判定・入れ替えで守る
    specs2 = [PartSpec("a", f"a#{i}", body, data=dict(area_per_layer_mm2=[200.0] * 10), support=sup) for i in range(8)] + \
             [PartSpec("b", f"b#{i}", centered_box(16, 16), data=dict(area_per_layer_mm2=[256.0] * 10), support=box(-8, -8, 8, 11)) for i in range(8)]
    cfg2 = PlacementCfg(layout="cvt", support_body_gap_mm=0.75)
    p2 = place_all(specs2, BED_W, BED_H, cfg2, pixel_mm=(0.019, 0.024))[0]
    assert p2.layout == "cvt" and len(p2.items) == 16 and not p2.warnings
    assert min_support_body_gap(p2.items) >= 0.75 - 1e-9 and p2.exposure["layout_eval"]["nearest_support_body_gap_mm"] >= 0.75 - 1e-9
    assert check_layout([it.poly for it in p2.items], BED_W, BED_H, cfg2, None, [it.sup for it in p2.items]) == []
    # 厳密判定は違反を「#i のサポート–#j の本体」として返す
    bad = [affinity.translate(body, 20, 20), affinity.translate(body, 44, 20)]
    viol = check_layout(bad, BED_W, BED_H, cfg2, None, [affinity.translate(sup, 20, 20), affinity.translate(sup, 44, 20)])
    assert viol == ["#0 のサポート–#1 の本体 0.000 mm < 0.75 mm"]
    # サポートの外形が無い部品（None）は従来どおり本体だけ
    assert min_support_body_gap([it for it in place_all([PartSpec("c", f"c#{i}", body) for i in range(3)], BED_W, BED_H, cfg)[0].items]) is None


def test_single_type_grid_spacing_accounts_for_support():
    from sla_autoprep.prep.cvt import min_support_body_gap
    from sla_autoprep.prep.placement import effective_gaps
    body = centered_box(BOARD[0], BOARD[1])
    sup = box(-BOARD[0] / 2 - 2.0, -BOARD[1] / 2 - 3.0, BOARD[0] / 2 + 2.0, BOARD[1] / 2 + 3.0)       # 張り出し X 2 / Y 3 mm
    mk = lambda i: PartSpec("s", f"s#{i:02d}", body, data=dict(area_per_layer_mm2=[BOARD[2]] * 10), support=sup)
    cfg = PlacementCfg(layout="grid")
    assert effective_gaps(mk(0), cfg) == (pytest.approx(2.75), pytest.approx(3.75))
    assert effective_gaps(PartSpec("s", "s#0", body), cfg) == (1.0, 1.0)
    # 外接矩形だけ（grid_nest = false、従来）: 部品どうしと端の間隔が同じで、X 2.75 / Y 3.75 以上
    plates = place_all([mk(i) for i in range(80)], BED_W, BED_H, replace(cfg, grid_nest=False), pixel_mm=(0.019, 0.024))
    for p in plates:
        for s in p.exposure["grid"]["spacing"]:
            if s["cols"]:
                assert s["x_mm"] >= 2.75 - 1e-9 and s["y_mm"] >= 3.75 - 1e-9 and s["mode_y"] == "equal"
        assert min_support_body_gap(p.items) >= 0.75 - 1e-9
    assert sum(len(p.items) for p in plates) == 80 and len(plates[0].items) == 50      # Y の間隔が 3.75 以上になるので 5 列 × 5 行 × 2 領域
    assert [s["rows"] for s in plates[0].exposure["grid"]["spacing"]] == [5, 5]
    # 既定（grid_nest = true）: 均等割りでは 5 行のところ、端を 1.05 mm にしてピッチ 8.75 mm（= 5 + 3.75）以上で 6 行入る
    plates = place_all([mk(i) for i in range(80)], BED_W, BED_H, cfg, pixel_mm=(0.019, 0.024))
    sp = plates[0].exposure["grid"]["spacing"]
    assert [s["rows"] for s in sp] == [6, 6] and all(s["mode_y"] == "nest" and s["mode_x"] == "equal" for s in sp)
    assert all(s["pitch_y_mm"] >= 8.75 + 0.05 - 1e-9 and s["edge_y_mm"] == pytest.approx(1.05) for s in sp)
    for p in plates:
        assert min_support_body_gap(p.items) >= 0.75 - 1e-9 and p.min_gap() >= 1.0 - 1e-9
    assert sum(len(p.items) for p in plates) == 80 and len(plates[0].items) == 60


def test_grid_nest_interlocks_chevron_shapes():
    """山形: 外接矩形では行が 1 mm 以上離れるが、本物の外形では上の行の下側が下の行のくぼみに入る（grid_nest）。"""
    from shapely.geometry import Polygon
    from sla_autoprep.prep.placement import pair_checker
    # 幅 30、高さ 12 の山形の帯（縦の厚さ 4）。外接矩形の中心を原点に
    chevron = Polygon([(-15, -6), (-4, 2), (4, 2), (15, -6), (15, -2), (4, 6), (-4, 6), (-15, -2)])
    mk = lambda i: PartSpec("a", f"a#{i:02d}", chevron, data=dict(area_per_layer_mm2=[100.0] * 10))
    cfg = PlacementCfg()
    ok = pair_checker(mk(0), cfg)
    assert not ok(0, 5.0) and ok(0, 6.0) and ok(0, 9.0) and ok(31.1, 0) and not ok(30.5, 0)
    off = place_all([mk(i) for i in range(200)], BED_W, BED_H, replace(cfg, grid_nest=False))[0]
    on = place_all([mk(i) for i in range(200)], BED_W, BED_H, cfg)[0]
    rows_off = [s["rows"] for s in off.exposure["grid"]["spacing"]]
    rows_on = [s["rows"] for s in on.exposure["grid"]["spacing"]]
    assert all(r1 > r0 for r0, r1 in zip(rows_off, rows_on)) and len(on.items) > len(off.items)
    assert on.exposure["grid"]["nest"] and not off.exposure["grid"]["nest"]
    assert on.min_gap() >= 1.0 - 1e-9 and on.min_margin() >= cfg.margin_mm - 1e-9 and on.min_keepout_distance() >= cfg.gap_mm - 1e-9
    assert on.gap == pytest.approx(on.min_gap())


def test_type_mixing_spreads_types_across_cells():
    from dataclasses import replace
    from sla_autoprep.prep.cvt import interleave_by_type
    specs = []
    for key, (w, h) in (("A", (16, 6)), ("B", (14, 6)), ("C", (12, 6))):
        specs += [PartSpec(key, f"{key}#{i}", centered_box(w, h), data=dict(area_per_layer_mm2=[w * h] * 10)) for i in range(16)]
    cfg_on = PlacementCfg(layout="cvt", cvt_mix_types=True)
    cfg_off = replace(cfg_on, cvt_mix_types=False)
    p_on = place_all(specs, BED_W, BED_H, cfg_on, pixel_mm=(0.019, 0.024))[0]
    p_off = place_all(specs, BED_W, BED_H, cfg_off, pixel_mm=(0.019, 0.024))[0]
    on, off = p_on.exposure["layout_eval"]["type_mix"], p_off.exposure["layout_eval"]["type_mix"]
    # 48 個 = 升目あたり 6 個（4 × 2 × 6）。少ないと升目を粗くする
    from sla_autoprep.prep.cvt import mix_cells_for
    assert on["cells"] == [4, 2] and sum(on["cell_totals"]) == 48
    assert mix_cells_for(160, (4, 2), 6) == (4, 2) and mix_cells_for(36, (4, 2), 6) == (2, 2) and mix_cells_for(10, (4, 2), 6) == (1, 1)
    assert mix_cells_for(12, (4, 2), 6) == (1, 2) and mix_cells_for(1, (4, 2), 1) == (1, 1)
    assert on["type_mix_rms"] <= off["type_mix_rms"] and on["type_mix_rms"] <= 0.1 and on["type_mix_max_dev"] <= 0.2
    assert p_on.exposure["layout_eval"]["max_type_offset_mm"] <= p_off.exposure["layout_eval"]["max_type_offset_mm"]
    assert p_on.exposure["layout_eval"]["max_type_offset_mm"] <= 5.0
    assert p_on.exposure["grid"]["balance"]["objective"].startswith("辞書式: 主 = 種類の偏り")
    assert p_off.exposure["grid"]["balance"]["objective"].startswith("辞書式: 主 = 重心のずれ")
    bt = {b["key"]: b for b in p_on.exposure["layout_eval"]["by_type"]}
    assert set(bt) == {"A", "B", "C"} and all(b["count"] == 16 and len(b["cell_counts"]) == 8 for b in bt.values())
    # 交互の順: 残りの割合が最大の種類から（同点なら大きい種類）
    order = interleave_by_type(list(range(48)), specs)
    assert [specs[i].key for i in order[:6]] == ["A", "B", "C", "A", "B", "C"] and sorted(order) == list(range(48))
    assert [specs[i].key for i in interleave_by_type(list(range(32)), specs)] == ["A", "B"] * 16
    assert [specs[i].key for i in interleave_by_type([0, 1, 2, 16], specs)] == ["A", "B", "A", "A"]        # 個数比 3:1 なら A A B A ではなく残りの割合で
    # 決定的
    again = place_all(specs, BED_W, BED_H, cfg_on, pixel_mm=(0.019, 0.024))[0]
    assert [(it.name, it.x, it.y) for it in again.items] == [(it.name, it.x, it.y) for it in p_on.items]


# ---------------------------------------------------------------- 接触組（天面がいちばん高い部品を散らす）
def abc_specs(n, heights):
    """3 種類（A 16×6、B 14×6、C 12×6）を n 個ずつ。部品の高さ height_mm は heights（種類ごと）。"""
    specs = []
    for key, (w, h) in (("A", (16, 6)), ("B", (14, 6)), ("C", (12, 6))):
        specs += [PartSpec(key, f"{key}#{i}", centered_box(w, h), data=dict(area_per_layer_mm2=[w * h] * 10, height_mm=heights[key])) for i in range(n)]
    return specs


def test_contact_spread_scatters_tallest_parts():
    from dataclasses import replace
    from sla_autoprep.prep.cvt import _balance_key, contact_group, contact_points
    from sla_autoprep.prep.placement import regions
    specs = abc_specs(16, dict(A=20.0, B=18.0, C=17.0))         # A だけ 2 mm 高い → 接触組は A（tol 0.5）
    mask, info = contact_group(specs, 0.5)
    assert info["enabled"] and info["count"] == 16 and info["height_max_mm"] == 20.0
    assert [bool(v) for v in mask] == [s.key == "A" for s in specs]
    assert [(m["name"], m["height_mm"], m["count"], m["contact"]) for m in info["members"]] == [("A", 20.0, 16, True), ("B", 18.0, 16, False), ("C", 17.0, 16, False)]
    cfg_on = PlacementCfg(layout="cvt")
    cfg_off = replace(cfg_on, contact_spread=False)
    assert cfg_on.contact_spread and cfg_on.contact_tol_mm == 0.5
    p_on = place_all(specs, BED_W, BED_H, cfg_on, pixel_mm=(0.019, 0.024))[0]
    p_off = place_all(specs, BED_W, BED_H, cfg_off, pixel_mm=(0.019, 0.024))[0]
    assert p_on.layout == p_off.layout == "cvt" and not p_on.warnings
    check_cvt_plate(p_on, cfg_on)
    on, off = p_on.exposure["layout_eval"]["contact"], p_off.exposure["layout_eval"]["contact"]
    assert on["enabled"] and on["objective"] and off["enabled"] and not off["objective"]      # 無効でも評価値は出す
    assert on["count"] == 16 and on["spread_mm"] <= off["spread_mm"] - 5.0                   # 最大空白の半径が小さい（散っている）
    assert on["cells"] == [4, 2] and sum(on["cell_counts"]) == 16 and min(on["cell_counts"]) >= 1
    # 評価値は「配置できる領域の点から最寄りの接触部品の原点までの距離の最大」
    P = contact_points(regions(BED_W, BED_H, cfg_on), 2.0)
    Lpos = np.array([(it.x, it.y) for it in p_on.items if it.spec.key == "A"])
    d = np.hypot(P[:, None, 0] - Lpos[None, :, 0], P[:, None, 1] - Lpos[None, :, 1]).min(axis=1)
    assert on["points"] == len(P) and on["spread_mm"] == pytest.approx(d.max()) and on["spread_point_mm"] == pytest.approx(list(P[int(np.argmax(d))]))
    # 入れ替えの目的関数の先頭。各巡の入れ替えで辞書式のキーが真に小さくなる
    b = p_on.exposure["grid"]["balance"]
    assert b["objective"].startswith("辞書式: 主 = 接触の散らばり") and b["contact"]["objective"] and b["contact"]["step_mm"] == 0.5
    assert b["before"]["contact_spread_mm"] > b["after"]["contact_spread_mm"] == pytest.approx(on["spread_mm"])
    for rd in b["rounds"]:
        keys = [_balance_key(h, b["offset_step_mm"], b["mix_step"], b["contact"]["step_mm"]) for h in rd["history"]]
        assert all(k2 < k1 for k1, k2 in zip(keys, keys[1:]))
    assert p_off.exposure["grid"]["balance"]["objective"].startswith("辞書式: 主 = 種類の偏り") and not p_off.exposure["grid"]["balance"]["contact"]["objective"]
    # 決定的
    again = place_all(specs, BED_W, BED_H, cfg_on, pixel_mm=(0.019, 0.024))[0]
    assert [(it.name, it.x, it.y) for it in again.items] == [(it.name, it.x, it.y) for it in p_on.items]


def test_contact_group_tolerance_and_disabled_cases():
    from sla_autoprep.prep.cvt import contact_group, layout_metrics
    # 差が tol 以内（0.4 mm、ちょうど 0.5 mm）なら両方とも接触組
    _, info = contact_group(abc_specs(4, dict(A=20.0, B=19.6, C=17.0)), 0.5)
    assert info["enabled"] and info["count"] == 8 and [m["contact"] for m in info["members"]] == [True, True, False]
    assert contact_group(abc_specs(2, dict(A=20.0, B=19.5, C=17.0)), 0.5)[1]["count"] == 4
    assert contact_group(abc_specs(2, dict(A=20.0, B=19.49, C=17.0)), 0.5)[1]["count"] == 2
    # 全部が接触組（同じ高さ）・高さ不明・部品なし → 項は効かない
    m_all, i_all = contact_group(abc_specs(4, dict(A=17.0, B=17.2, C=17.0)), 0.5)
    assert m_all is None and not i_all["enabled"] and "全部品が接触組" in i_all["reason"] and i_all["count"] == 12
    m_unk, i_unk = contact_group(mixed_specs(), 0.5)
    assert m_unk is None and not i_unk["enabled"] and "高さが不明" in i_unk["reason"]
    assert contact_group([], 0.5)[0] is None
    # 全部同じ高さなら目的関数に入らず、contact_spread = false と同じ配置
    same = abc_specs(8, dict(A=17.0, B=17.0, C=17.0))
    p1 = place_all(same, BED_W, BED_H, PlacementCfg(layout="cvt"), pixel_mm=(0.019, 0.024))[0]
    p2 = place_all(same, BED_W, BED_H, PlacementCfg(layout="cvt", contact_spread=False), pixel_mm=(0.019, 0.024))[0]
    assert [(it.x, it.y) for it in p1.items] == [(it.x, it.y) for it in p2.items]
    c1 = p1.exposure["layout_eval"]["contact"]
    assert not c1["enabled"] and not c1["objective"] and c1["spread_mm"] is None
    assert p1.exposure["grid"]["balance"]["objective"].startswith("辞書式: 主 = 種類の偏り") and "contact_spread_mm" not in p1.exposure["grid"]["balance"]["before"]
    # 1 種類の格子でも評価値（全部が接触組）を出す。領域（rects）や tol を渡さない layout_metrics は contact = None
    grid = place_all(box_specs(12), BED_W, BED_H, PlacementCfg())[0]
    assert grid.layout == "grid" and not grid.exposure["layout_eval"]["contact"]["enabled"]
    assert layout_metrics(p1.items, BED_W, BED_H)["contact"] is None


def test_contact_spread_incremental_matches_direct():
    """入れ替えの評価（升目 a を外して b を足す）が、入れ替え後の位置から直接計算した値と一致する。"""
    from sla_autoprep.prep.cvt import balance_exposure, contact_metrics
    cfg = PlacementCfg(center_keepout=CenterKeepout(enabled=False))
    rects = [(5.0, 5.0, 95.0, 95.0)]
    mk = lambda key, i, h: PartSpec(key, f"{key}#{i}", centered_box(4, 4), data=dict(area_per_layer_mm2=[16.0], height_mm=h))
    specs = [mk("T", 0, 10.0), mk("T", 1, 10.0), mk("S", 0, 5.0), mk("S", 1, 5.0), mk("S", 2, 5.0)]
    pos = [(20.0, 20.0), (30.0, 20.0), (80.0, 80.0), (20.0, 80.0), (50.0, 50.0)]     # 高い T が左下に固まっている
    before = contact_metrics(specs, pos, 100, 100, rects, 0.5, 2.0)["spread_mm"]
    new, info = balance_exposure(specs, pos, 100, 100, cfg, None, rects=rects)
    assert info["swaps"] >= 1 and info["before"]["contact_spread_mm"] == pytest.approx(before)
    direct = contact_metrics(specs, new, 100, 100, rects, 0.5, 2.0)["spread_mm"]
    assert info["after"]["contact_spread_mm"] == pytest.approx(direct) and direct < before - 10.0
    assert sorted(new) == sorted(pos)                    # 位置（升目）は変えず、部品を入れ替えるだけ
    # 領域（rects）が無ければ項は無い
    _, info0 = balance_exposure(specs, pos, 100, 100, cfg, None)
    assert not info0["contact"]["objective"] and "contact_spread_mm" not in info0["before"]


def test_report_settle_line():
    """cvt の仕上げ（仮）がレポートに出る（採用・不採用、整える反復の仕上げ）。"""
    from sla_autoprep.prep.report import grid_lines
    params = dict(point_spacing_mm=0.5, max_iterations=200, tolerance_mm=0.05, metric="box")
    st = dict(applied=True, iterations=30, push_passes=200, push_left=0, seconds=12.3,
              violations_before=["#1 のサポート–#7 の本体 0.700 mm < 0.75 mm"], violations=[])
    g = dict(method="cvt", reason="Lloyd 法", iterations=200, final_move_mm=0.8, converged=False, params=params, seconds=10.0, settle=st,
             balance=dict(enabled=True, reason="入れ替え 1 回", before=dict(centroid_offset_mm=[0.0, 0.0], offset_mm=0.0, quadrant_ratio=1.0),
                          rounds=[dict(round=1, swaps=1, after_swap=dict(centroid_offset_mm=[0.0, 0.0], offset_mm=0.0, quadrant_ratio=1.0),
                                       relax=dict(applied=True, iterations=200, final_move_mm=1.0, settle=dict(st, applied=False)))]))
    text = "\n".join(grid_lines(dict(exposure=dict(placed=20, grid=g))))
    assert "仕上げ" in text and "30 回反復" in text and "違反 1 件" in text and "違反 0 件で採用" in text
    assert "（仕上げ 不採用）" in text


def test_cvt_settle_fixes_unconverged_violations():
    """cvt の仕上げ（仮）: 反復が収束せず厳密判定も通らないとき、歩幅を減らす反復と押し戻しだけの走査で違反を消す。
    ここでは 1 回の反復の押し戻しを 1 走査・反復 2 回に絞って違反を残し、仕上げなし（0）と比べる。"""
    from sla_autoprep.prep.cvt import cvt_layout
    from sla_autoprep.prep.placement import regions
    W, H = 80.0, 60.0
    specs = [PartSpec(key="a" if k % 2 else "b", name=f"p#{k}", footprint=centered_box(10, 6) if k % 2 else centered_box(8, 6)) for k in range(40)]
    base = dict(gap_mm=1.0, margin_mm=2.0, center_keepout=CenterKeepout(enabled=False), layout="cvt", cvt_max_iterations=2, cvt_push_passes=1,
                cvt_balance_exposure=False, max_exposure_pct=0.0)
    cfg0 = PlacementCfg(cvt_settle_iterations=0, **base)
    r0 = cvt_layout(specs, W, H, cfg0, regions(W, H, cfg0), None)
    assert not r0.ok and not r0.converged and r0.violations and "settle" not in r0.info
    cfg = PlacementCfg(**base)
    r = cvt_layout(specs, W, H, cfg, regions(W, H, cfg), None)
    assert r.ok and not r.violations
    st = r.info["settle"]
    assert st["applied"] and st["iterations"] == 30 and st["violations_before"] and st["violations"] == []
    polys = [affinity.translate(s.footprint, x, y) for s, (x, y) in zip(specs, r.positions)]
    assert min(polys[i].distance(polys[j]) for i in range(40) for j in range(i + 1, 40)) >= 1.0 - 1e-9
    assert min(min(p.bounds[0], p.bounds[1], W - p.bounds[2], H - p.bounds[3]) for p in polys) >= 2.0 - 1e-9


# ---------------------------------------------------------------- cvt の速さ（結果は変わらない）
def half_ring(r_out, r_in, segs=256):
    """半円環（頂点が多い）。外接箱の中心が原点。"""
    from shapely.geometry import Point
    a = Point(0, 0).buffer(r_out, segs).difference(Point(0, 0).buffer(r_in, segs)).intersection(box(-r_out - 1, 0, r_out + 1, r_out + 1))
    b = a.bounds
    return affinity.translate(a, -(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)


def test_dist_filter_never_changes_the_decision():
    """間引いた外形で「need 以上」と分かる組だけ距離の計算を省く（_dist）。省いても「need 未満か」の判定と、計算した距離は元のまま。"""
    from sla_autoprep.prep.cvt import SIMPLE_TOL_MM, _dist, _moved, simplified
    A, B = half_ring(10, 7), half_ring(8, 5)
    assert len(A.exterior.coords) > 300 and len(simplified(A).exterior.coords) < len(A.exterior.coords)
    rng = np.random.default_rng(0)
    skipped = 0
    for _ in range(400):
        p, q = (rng.uniform(-30, 30), rng.uniform(-10, 10)), (rng.uniform(-30, 30), rng.uniform(-10, 10))
        pa, pb, sa, sb = _moved(A, p), _moved(B, q), _moved(simplified(A), p), _moved(simplified(B), q)
        exact = pa.distance(pb)
        assert abs(sa.distance(sb) - exact) <= 2 * SIMPLE_TOL_MM + 1e-9
        for need in (0.75, 1.0, 3.0):
            d = _dist(pa, pb, sa, sb, need)
            assert (d < need - 1e-9) == (exact < need - 1e-9)
            if d == float("inf"):
                skipped += 1
                assert exact >= need
            else:
                assert d == exact
    assert skipped > 100


def test_nearest_gaps_matches_all_pairs():
    from sla_autoprep.prep.cvt import nearest_gaps
    rng = np.random.default_rng(1)
    shapes = [half_ring(10, 7, 64), centered_box(8, 5), half_ring(6, 4, 64)]
    polys = [affinity.translate(shapes[k % 3], rng.uniform(0, 150), rng.uniform(0, 80)) for k in range(25)]
    brute = [min(polys[i].distance(polys[j]) for j in range(25) if j != i) for i in range(25)]
    assert nearest_gaps(polys) == brute
    assert nearest_gaps(polys[:1]) == [float("inf")]


def half_ring_specs(n_big, n_small, segs=256):
    big, small = half_ring(14, 10, segs), half_ring(9, 6, segs)
    sup_big, sup_small = big.buffer(1.5, 8), small.buffer(1.5, 8)     # サポート込みの外形（の代わり）
    return [PartSpec("big", f"big#{k + 1}", big, data=dict(area_per_layer_mm2=[float(big.area)] * 10), support=sup_big) for k in range(n_big)] + \
           [PartSpec("small", f"small#{k + 1}", small, data=dict(area_per_layer_mm2=[float(small.area)] * 10), support=sup_small) for k in range(n_small)]


def test_cvt_filter_gives_the_same_layout(monkeypatch):
    """間引きの判定（_dist）を入れても、元の外形だけで判定したのと同じ配置になる。"""
    from sla_autoprep.prep import cvt
    from sla_autoprep.prep.placement import regions
    specs = half_ring_specs(10, 14)
    cfg = PlacementCfg(gap_mm=1.0, margin_mm=5.0, layout="cvt", cvt_max_iterations=8, max_exposure_pct=0.0)
    run = lambda: cvt.cvt_layout(specs, BED_W, BED_H, cfg, regions(BED_W, BED_H, cfg), keepout_band(BED_W, BED_H, cfg))
    r = run()
    monkeypatch.setattr(cvt, "_dist", lambda pa, pb, sa, sb, need: pa.distance(pb))
    r_plain = run()
    assert r.positions == r_plain.positions and r.violations == r_plain.violations
    assert (r.iterations, r.final_move_mm) == (r_plain.iterations, r_plain.final_move_mm)


def test_place_all_runs_plates_together_with_the_same_result():
    """複数のプレートの cvt を同時に計算しても（cvt_workers）、1 CPU で 1 枚ずつ計算したのと同じ配置になる。"""
    specs = half_ring_specs(14, 18, segs=48)     # 露光の上限 15 % で 2 枚に分かれる
    base = dict(gap_mm=1.0, margin_mm=5.0, layout="cvt", cvt_max_iterations=3, max_exposure_pct=15.0, cvt_balance_exposure=False)
    one = place_all(specs, BED_W, BED_H, PlacementCfg(cvt_workers=1, **base))
    many = place_all(specs, BED_W, BED_H, PlacementCfg(cvt_workers=6, **base))
    assert len(one) >= 2 and all(p.layout == "cvt" or p.layout == "fallback" for p in one)
    for a, b in zip(one, many):
        assert [(it.name, it.x, it.y) for it in a.items] == [(it.name, it.x, it.y) for it in b.items]
        assert a.layout == b.layout
