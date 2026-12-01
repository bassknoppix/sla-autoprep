"""島の追跡（出現層・年齢・合流・分岐）と累積方式の本数を、合成した小さな層画像で確かめる。画素 1 つ = 1 mm 角。

本数ルール: 必要本数 = 密度(年齢) × その層の断面積。累積の点が足りなければ不足分を置く。累積は減らない。
"""
import numpy as np
import pytest
from shapely.geometry import box

from sla_autoprep.prep.config import Band, SupportCfg
from sla_autoprep.prep.geometry import slice_layers, stack_from_images, stack_from_polygons
from sla_autoprep.prep.islands import PolishCheck, final_island, island_at, plan_support_points, replace_failed


def img(rows):
    return np.array([[c == "#" for c in r] for r in rows])


# 前層をそのまま引く（候補を厳密に数えるため）。最小間隔は小さくして、点が入らないことによる不足を避ける。
# 帯は計算を追いやすいよう 100 / 80 / 45 に固定（既定は 120 / 80 / 60。test_config で確認）、最低本数 1。
# 被覆（coverage_radius_mm）は本数ルールだけを数えるテストでは切る（被覆のテストは test_coverage_*）
BANDS = [Band(3, 100), Band(10, 80), Band(-1, 45)]
CFG = SupportCfg(critical_angle_deg=0.0, min_spacing_mm=0.3, bands=BANDS, min_points_per_island=1, coverage_radius_mm=0.0)


def live(plan):
    return [i for i in plan.islands if i.merged_into is None]


def required_at(isl, layer):
    return next(t[3] for t in isl.trace if t[0] == layer)


def placed_at(isl, layer):
    return next(t[4] for t in isl.trace if t[0] == layer)


def test_single_island_required_follows_bands_and_cumulative_never_drops():
    layer = img(["##########"] * 10)              # 10×10 mm = 1 cm²
    plan = plan_support_points(stack_from_images([layer] * 30), CFG)
    isl = live(plan)
    assert len(isl) == 1
    i = isl[0]
    assert i.birth == 0 and i.end == 29
    # 必要本数: 年齢 0〜2 は 100 本/cm²、3〜9 は 80、10 以降は 45
    assert [required_at(i, L) for L in (0, 2, 3, 9, 10, 29)] == [100, 100, 80, 80, 45, 45]
    # 出現層で 100 本置き、以降は必要本数が減っても減らさない
    assert i.placed == 100 and len(plan.points) == 100
    assert [placed_at(i, L) for L in (0, 3, 10, 29)] == [100, 100, 100, 100]
    assert i.required_max == 100 and i.required_max_layer == 0 and i.shortfall_max == 0
    assert all(m["layer"] == 0 for m in plan.meta)


def test_required_uses_section_area_of_each_layer():
    small = img(["#####" + "....."] * 5 + ["." * 10] * 5)       # 5×5 = 0.25 cm²
    big = img(["##########"] * 10)                                 # 1 cm²（層 20 で広がる。年齢 20 → 45 本/cm²）
    plan = plan_support_points(stack_from_images([small] * 20 + [big] * 10), CFG)
    i = live(plan)[0]
    assert required_at(i, 0) == 25 and placed_at(i, 0) == 25
    assert required_at(i, 19) == pytest.approx(12) and placed_at(i, 19) == 25
    assert required_at(i, 20) == 45 and placed_at(i, 20) == 45       # 不足 20 本を新しい下向き面に置く
    new = [m for m in plan.meta if m["layer"] == 20]
    assert len(new) == 20
    xy = plan.points[[m["layer"] == 20 for m in plan.meta]][:, :2]
    assert np.all((xy[:, 0] > 5) | (xy[:, 1] > 5))                      # 新しい面（元の 5×5 の外）にだけ置く
    assert i.required_max == 45 and i.required_max_layer == 20


def test_section_shrink_keeps_points():
    wide = img(["##########"] * 10)
    narrow = img(["#####....."] * 10)
    plan = plan_support_points(stack_from_images([wide] * 5 + [narrow] * 5), CFG)
    i = live(plan)[0]
    assert i.placed == 100 and placed_at(i, 9) == 100 and required_at(i, 9) == 40
    assert len(plan.points) == 100


def test_second_island_has_own_birth_layer():
    a = img(["##########" + "." * 10] * 10)
    ab = img(["##########" + "...." + "######"] * 10)   # 右に 6×10 の島が追加
    layers = [a] * 5 + [ab] * 25
    plan = plan_support_points(stack_from_images(layers), CFG)
    isl = sorted(live(plan), key=lambda i: i.birth)
    assert [i.birth for i in isl] == [0, 5]
    assert required_at(isl[1], 5) == 60 and isl[1].placed == 60
    assert isl[0].placed == 100


def test_merge_sums_cumulative_and_keeps_dominant_birth():
    a = img(["##########" + "." * 14] * 10)
    ab = img(["##########" + "...." + "######" + "...."] * 10)
    bridge = img(["#" * 24] * 10)      # 層 10 で 2 つがつながり、断面 2.4 cm²
    layers = [a] * 4 + [ab] * 6 + [bridge] * 10
    plan = plan_support_points(stack_from_images(layers), CFG)
    merged = live(plan)
    assert len(merged) == 1
    m = merged[0]
    gone = [i for i in plan.islands if i.merged_into is not None]
    assert len(gone) == 1 and gone[0].merged_into == m.id and gone[0].end == 9
    assert m.birth == 0                                   # 重なり最大の親（出現層 0）を引き継ぐ（仮の解釈）
    assert m.parents == [gone[0].id]
    assert gone[0].placed == 60                           # 合流前の累積
    # 層 10: 年齢 10 → 45 本/cm² × 2.4 = 108 ≤ 100 + 60 なので追加なし
    assert required_at(m, 10) == 108 and placed_at(m, 10) == 160 and m.placed == 160
    assert len(plan.points) == 160
    moved = [md for md in plan.meta if md["moves"]]
    assert len(moved) == 60 and all(md["moves"] == [[10, m.id]] for md in moved)
    assert all(final_island(md) == m.id for md in plan.meta)
    assert island_at(moved[0], 9) == gone[0].id and island_at(moved[0], 10) == m.id


def test_merge_can_create_deficit_on_bridge():
    a = img(["##########" + "." * 14] * 10)
    ab = img(["##########" + "...." + "######" + "...."] * 10)
    bridge = img(["#" * 24] * 10)
    cfg = SupportCfg(critical_angle_deg=0.0, min_spacing_mm=0.3, bands=[Band(3, 100), Band(-1, 80)])
    plan = plan_support_points(stack_from_images([a] * 4 + [ab] * 6 + [bridge] * 10), cfg)
    m = live(plan)[0]
    assert required_at(m, 10) == 192 and m.placed == 192        # 80 × 2.4 = 192 → 不足 32 を橋に置く
    new = plan.points[[md["layer"] == 10 for md in plan.meta]]
    assert len(new) == 32 and np.all(((new[:, 0] > 10) & (new[:, 0] < 14)) | (new[:, 0] > 20))   # 橋（10〜14）と右端（20〜24）


def test_split_divides_points_by_xy_and_keeps_birth_layer():
    wide = img(["#" * 20] * 10)
    two = img(["########....########"] * 10)
    layers = [wide] * 10 + [two] * 10
    plan = plan_support_points(stack_from_images(layers), CFG)
    isl = sorted(live(plan), key=lambda i: i.id)
    assert len(isl) == 2
    assert isl[0].birth == 0 and isl[1].birth == 0
    assert isl[1].parents == [isl[0].id]
    assert isl[0].end == 19 and isl[1].end == 19
    assert required_at(isl[1], 10) == 36 and required_at(isl[0], 10) == 36    # 年齢 10 → 45 × 0.8
    # 層 0 の 200 本を XY で分ける。右の子は右の断面に入る点、残り（隙間の点も）は親を引き継いだ子
    assert isl[0].placed + isl[1].placed == 200 and len(plan.points) == 200
    right = plan.points[[final_island(md) == isl[1].id for md in plan.meta]]
    assert len(right) == isl[1].placed > 36 and np.all(right[:, 0] >= 12)
    assert isl[1].required_max == 36 and all(md["layer"] == 0 for md in plan.meta)   # 分岐で追加は無い


def test_island_ended_and_new_island_above_gets_fresh_candidates():
    base = img(["##########"] * 10)
    empty = np.zeros((10, 10), bool)
    layers = [base] * 5 + [empty] * 3 + [base] * 5
    plan = plan_support_points(stack_from_images(layers), CFG)
    isl = sorted(live(plan), key=lambda i: i.birth)
    assert [(i.birth, i.end) for i in isl] == [(0, 4), (8, 12)]
    assert [i.placed for i in isl] == [100, 100]           # 上の島は同じ XY に候補を作り直して置く
    zs = sorted({round(float(z), 3) for z in plan.points[:, 2]})
    assert zs == [0.0, 0.4]


def test_min_points_per_island():
    tiny = [[box(0, 0, 0.5, 0.5)]] * 5                           # 0.25 mm² → 100 × 0.0025 = 0.25 → 切り上げで 1
    plan = plan_support_points(stack_from_polygons(tiny), SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, min_spacing_mm=0.2,
                                                                    min_points_per_island=1))
    assert live(plan)[0].placed == 1 and len(plan.points) == 1
    plan = plan_support_points(stack_from_polygons(tiny), SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, min_spacing_mm=0.2))
    assert live(plan)[0].placed == 2                                                    # 既定は最低 2 本
    plan = plan_support_points(stack_from_polygons(tiny), SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, min_spacing_mm=0.2,
                                                                    min_points_per_island=3))
    assert live(plan)[0].placed == 3 and required_at(live(plan)[0], 0) == 3


def test_steep_face_uses_relaxed_critical_angle():
    # 幅 40 mm、片側だけ 1 層あたり 0.03 mm 広がる（0.05·tan(40°) = 0.042 より小さい = 40° より立った面）。
    # 底 0.3 mm 幅には全部入らないので、臨界角を 0° に緩和して斜面に置く
    layers = [[box(0, 0, 40, 0.3 + 0.03 * i)] for i in range(200)]
    cfg = SupportCfg(critical_angle_deg=40.0, edge_margin_mm=0.1, min_spacing_mm=0.5, bands=BANDS, coverage_radius_mm=0.0)
    plan = plan_support_points(stack_from_polygons(layers), cfg)
    i = live(plan)[0]
    assert i.required_max == 113 and i.placed == 113 and i.shortfall_max == 0     # 45 × 2.508 cm²（層 199、幅 6.27 mm）
    assert i.angle_relaxed > 0
    relaxed = [md for md in plan.meta if md["angle_level"] > 0]
    assert len(relaxed) == i.angle_relaxed
    assert all(md["angle_level"] == 0 for md in plan.meta if md["layer"] == 0)
    assert np.all(plan.points[[md["angle_level"] > 0 for md in plan.meta]][:, 1] > 0.3)   # 緩和した点は斜面（y > 0.3）
    # 緩和しない設定（臨界角 0°）なら全部が段階 0
    plan0 = plan_support_points(stack_from_polygons(layers), SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, min_spacing_mm=0.5, bands=BANDS,
                                                                        coverage_radius_mm=0.0))
    assert plan0.islands[0].angle_relaxed == 0 and plan0.islands[0].placed == 113


def test_trace_and_summary_shape():
    layer = img(["##########"] * 10)
    plan = plan_support_points(stack_from_images([layer] * 12), CFG, key="x")
    s = plan.summary()
    assert s["planned_total"] == 100 and s["required_peak"] == 100 and s["required_peak_layer"] == 0
    assert s["area_max_cm2"] == pytest.approx(1.0) and s["shortfall_max"] == 0
    t = s["island_table"][0]
    assert t["trace"][0] == [0, 0, 1.0, 100, 100] and t["trace"][3] == [3, 3, 1.0, 80, 100] and t["trace"][10] == [10, 10, 1.0, 45, 100]
    assert plan.required_per_layer[:4] == [100, 100, 100, 80]


def pairwise_min(pts):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=2)
    return d[:, 1]


def test_tip_layers_use_tight_spacing_then_normal():
    """真に新しい島の先端（年齢 0〜2）は 0.6 mm 間隔で置け、年齢 3 以降に置く点は既存点から 0.9 以上離れる。"""
    tiny = [[box(0, 0, 2, 2)]] * 3 + [[box(-3, -3, 5, 5)]] * 5      # 2×2 mm（0.04 cm²）の先端 3 層 → 8×8 mm に広がる
    cfg = SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, bands=[Band(3, 120), Band(-1, 60)], tip_layers=3)   # 既定の先端 5 層ではなく 3 層で検証
    plan = plan_support_points(stack_from_polygons(tiny), cfg)
    i = live(plan)[0]
    assert i.genuine and required_at(i, 0) == 5 and placed_at(i, 0) == 5         # 120 × 0.04 = 4.8 → 5（最低 2 本以上）
    tip = np.array([md["tip"] for md in plan.meta])
    assert tip.sum() == i.tip_points == 5 and all(md["spacing"] == 0.6 for md in plan.meta if md["tip"])
    d_tip = pairwise_min(plan.points[tip])
    assert d_tip.min() >= 0.6 - 1e-6 and d_tip.min() < 0.9                       # 2×2 に 5 本は 0.9 では入らない
    # 層 3（年齢 3）: 60 × 0.64 = 38.4 → 39 本、不足 34 本を 0.9 間隔で
    assert required_at(i, 3) == 39 and i.placed == 39
    later = ~tip
    assert later.sum() == 34 and all(md["spacing"] == 0.9 and not md["tip"] for md in plan.meta if md["layer"] >= 3)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(plan.points).query(plan.points[later], k=2)
    assert d[:, 1].min() >= 0.9 - 1e-6                                           # 先端の点からも 0.9 以上
    assert plan.summary()["tip_points"] == 5


def test_tip_spacing_not_applied_to_split_children():
    """分岐の子（出現層を継承）は年齢が若くても 0.9 間隔。親を引き継いだ子（真の新規島）は先端なら 0.6。"""
    layers = [[box(0, 0, 20, 10)], [box(-10, 0, 8, 10), box(12, 0, 30, 10)]]
    cfg = SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, bands=[Band(3, 120), Band(-1, 60)])
    plan = plan_support_points(stack_from_polygons(layers), cfg)
    isl = sorted(live(plan), key=lambda i: i.id)
    assert len(isl) == 2 and isl[0].genuine and not isl[1].genuine and isl[1].birth == 0 and isl[1].parents == [isl[0].id]
    new1 = [md for md in plan.meta if md["layer"] == 1]
    left = [md for md in new1 if md["island"] == isl[0].id]
    right = [md for md in new1 if md["island"] == isl[1].id]
    assert left and right
    assert all(md["tip"] and md["spacing"] == 0.6 for md in left)
    assert all(not md["tip"] and md["spacing"] == 0.9 for md in right) and isl[1].tip_points == 0
    from scipy.spatial import cKDTree
    rp = plan.points[[md["layer"] == 1 and md["island"] == isl[1].id for md in plan.meta]]
    d, _ = cKDTree(plan.points).query(rp, k=2)
    assert d[:, 1].min() >= 0.9 - 1e-6


def test_tip_layers_zero_disables_tightening():
    tiny = [[box(0, 0, 2, 2)]] * 3
    cfg = SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, tip_layers=0, bands=[Band(3, 120), Band(-1, 60)])
    plan = plan_support_points(stack_from_polygons(tiny), cfg)
    assert plan.islands[0].tip_points == 0 and all(md["spacing"] == 0.9 for md in plan.meta)


def test_plan_margin_pct_scales_required():
    layer = img(["##########"] * 10)
    cfg = SupportCfg(critical_angle_deg=0.0, min_spacing_mm=0.3, bands=BANDS, min_points_per_island=1, plan_margin_pct=10)
    plan = plan_support_points(stack_from_images([layer] * 12), cfg)
    i = live(plan)[0]
    assert required_at(i, 0) == 110 and i.placed == 110 and required_at(i, 3) == 88     # 100 × 1.1、80 × 1.1


def test_tiny_split_fragment_needs_no_points():
    """断面が 2 つに分かれる瞬間に 1 層だけ残る小さなかけら: 分岐の子で split_min_area_mm2 未満なら必要 0 本。
    かけらは親の断面に乗っているので置ける下向き面が無く、従来は「必要 1 本・計画 0 本」で不足が残った。"""
    base = box(0, 0, 10, 4)
    layers = [[base]] * 3 + [[box(0, 0, 4, 4), box(4.4, 1.0, 4.6, 1.2), box(5, 0, 10, 4)]] + [[box(0, 0, 4, 4), box(5, 0, 10, 4)]] * 2
    cfg = SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, bands=[Band(3, 120), Band(-1, 60)])
    plan = plan_support_points(stack_from_polygons(layers), cfg)
    frag = [i for i in plan.islands if not i.genuine and i.area_max_cm2 < 0.001]
    assert len(frag) == 1 and frag[0].birth == 0 and required_at(frag[0], 3) == 0 and frag[0].shortfall_max == 0
    assert plan.summary()["shortfall_max"] == 0
    # 無効（0）にすると従来どおり必要 1 本で、置ける面が無いので不足 1
    plan0 = plan_support_points(stack_from_polygons(layers), SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, bands=[Band(3, 120), Band(-1, 60)],
                                                                       split_min_area_mm2=0.0))
    frag0 = [i for i in plan0.islands if not i.genuine and i.area_max_cm2 < 0.001]
    assert required_at(frag0[0], 3) == 1 and frag0[0].shortfall_max == 1
    # 真に新しい島は小さくても最低本数（宙に浮くので支えが要る）
    tiny_new = [[base]] * 2 + [[base, box(20, 0, 20.2, 0.2)]]
    plan2 = plan_support_points(stack_from_polygons(tiny_new), cfg)
    new = [i for i in plan2.islands if i.genuine and i.birth == 2]
    assert len(new) == 1 and required_at(new[0], 2) == cfg.min_points_per_island


# ---------------------------------------------------------------- 研磨石が届かない凹部
def t_mesh(col_half, col_h, plate_half, plate_h, length):
    """T 字の断面（XZ。柱 |x| ≤ col_half・高さ col_h の上に板 |x| ≤ plate_half・厚さ plate_h）を Y 方向に length 伸ばした部品。
    板の下面のうち柱の壁から R 以内は内側の角（凹部）。外接箱の中心を原点に寄せる（load_part と同じ）。"""
    import trimesh
    from shapely.geometry import Polygon
    a, h, b, t = col_half, col_h, plate_half, plate_h
    prof = Polygon([(-a, 0), (a, 0), (a, h), (b, h), (b, h + t), (-b, h + t), (-b, h), (-a, h)])
    m = trimesh.creation.extrude_polygon(prof, length)                          # (x, z, y) の順に作られる
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))   # 押し出しを Y に、断面の縦を Z に
    m.apply_translation(-m.bounds.mean(axis=0))
    assert m.is_watertight and m.volume > 0
    return m


def test_polish_excludes_inner_corner_keeps_flat():
    """板の下面の内側の角（柱の壁から R = 1.5 mm 以内）の候補だけ除かれ、平らな面（柱の底、板の下面の外側）の候補は残る。
    柱の高さ 3 mm > R なので、研磨石の中心（下面から 1.5 mm 下）から壁までの距離は |x| − 1 → |x| < 1 + R − margin = 2.45 が凹部。"""
    from sla_autoprep.prep.geometry import slice_layers
    m = t_mesh(1.0, 3.0, 5.0, 1.0, 6.0)
    cfg = SupportCfg(bands=[Band(-1, 50)], coverage_radius_mm=0.0)
    plan = plan_support_points(slice_layers(m, 0.05), cfg, mesh=m)
    p = plan.pool
    z0 = m.bounds[0, 2]
    ceil_ = (p.birth >= 0) & (np.abs(p.z - z0 - 3.0) < 0.06)        # 板の下面（層 60）の候補
    bottom = (p.birth == 0)                                          # 柱の底（平ら）
    ax = np.abs(p.x)
    assert ceil_.sum() > 100 and bottom.sum() > 50
    assert p.unreachable[ceil_ & (ax < 2.4)].all()                   # 壁から 1.4 mm 以内は届かない
    assert not p.unreachable[ceil_ & (ax > 2.5)].any()               # 1.5 mm より外は届く（平面）
    assert not p.unreachable[bottom].any()
    s = plan.summary()
    assert s["polish_ball_radius_mm"] == 1.5 and s["polish_excluded_candidates"] == int(p.unreachable.sum()) > 0
    assert s["polish_shortfall_max"] == 0 and s["shortfall_max"] == 0     # 外側の平らな面に回るので不足は出ない
    assert s["island_table"][0]["polish_excluded_candidates"] == s["polish_excluded_candidates"]
    pts = plan.points
    on_ceil = np.abs(pts[:, 2] - z0 - 3.0) < 0.06
    assert on_ceil.sum() > 0 and (np.abs(pts[on_ceil, 0]) > 2.45).all()   # 下面の点はすべて凹部の外
    assert not PolishCheck(m, 1.5, 0.05)(pts).any()
    # 無効（0）かつ研磨の段なしなら除かれず、凹部にも置かれる
    plan0 = plan_support_points(slice_layers(m, 0.05), SupportCfg(coverage_radius_mm=0.0, bands=[Band(-1, 50)], polish_ball_radius_mm=0.0, polish_prefer_radii_mm=[]), mesh=m)
    s0 = plan0.summary()
    assert not plan0.pool.unreachable.any() and s0["polish_excluded_candidates"] == 0 and s0["polish_ball_radius_mm"] == 0.0
    assert s0["planned_total"] == s["planned_total"]                       # 本数ルールは変わらない
    assert PolishCheck(m, 1.5, 0.05)(plan0.points).any()                  # 無効なら内側の角にも点がある
    # R 1.5 の判定だけ無効で段がある（既定）なら、凹部を除きはしないが段 0 から使うので、平らな面で足りるうちは内側の角に置かない
    plan2 = plan_support_points(slice_layers(m, 0.05), SupportCfg(coverage_radius_mm=0.0, bands=[Band(-1, 50)], polish_ball_radius_mm=0.0), mesh=m)
    assert not plan2.pool.unreachable.any() and not PolishCheck(m, 1.5, 0.05)(plan2.points).any()
    # 置き直し先にも凹部の候補を使わない
    k = int(np.nonzero(on_ceil)[0][0])
    new_pts, meta, used, log = replace_failed(plan, plan.points, plan.meta, plan.used, [k], 0, cfg, mesh=m)
    assert log[0]["new"] is not None and not PolishCheck(m, 1.5, 0.05)(new_pts[k:k + 1]).any() and log[0]["polish_excluded"] > 0


def test_polish_only_concave_faces_left_is_reported_as_shortfall():
    """新しい下向き面が凹部だけ（板の張り出し 1.2 mm < R）で本数が足りないときは、凹部に置かず不足として summary に出る。
    柱の底 2 × 5 = 0.1 cm² で 10 本、板 4.4 × 5 = 0.22 cm² で必要 22 本。不足 12 本のうち柱の底の空き候補（間隔 0.9）に入る分を除いた残りは
    板の下面（凹部）にしか置けない。"""
    from sla_autoprep.prep.geometry import slice_layers
    m = t_mesh(1.0, 3.0, 2.2, 1.0, 5.0)
    cfg = SupportCfg(bands=[Band(-1, 100)])
    plan = plan_support_points(slice_layers(m, 0.05), cfg, mesh=m)
    s = plan.summary()
    z0 = m.bounds[0, 2]
    assert (np.abs(plan.points[:, 2] - z0) < 0.06).all()                 # 点は柱の底だけ（板の下面には置かない）
    short = 22 - s["planned_total"]
    assert short > 0 and s["shortfall_max"] == short and s["polish_excluded_candidates"] > 0
    i = s["island_table"][0]
    assert i["shortfall_max"] == short and i["polish_shortfall_max"] == s["polish_shortfall_max"] > 0
    # 無効なら板の下面（凹部）に置ける。不足の差 = 研磨石が原因の本数
    s0 = plan_support_points(slice_layers(m, 0.05), SupportCfg(bands=[Band(-1, 100)], polish_ball_radius_mm=0.0), mesh=m).summary()
    assert s0["planned_total"] > s["planned_total"] and s["shortfall_max"] - s0["shortfall_max"] == s["polish_shortfall_max"]
    # 置き直し（上の層の板の下面まで届くよう max_layers_up = 100）: 凹部の候補は除き、柱の底の空き候補へ移るか、無ければ元の位置に残す
    new_pts, _, _, log = replace_failed(plan, plan.points, plan.meta, plan.used, [0], 0, cfg, mesh=m, max_layers_up=100)
    assert log[0]["polish_excluded"] > 0 and abs(new_pts[0, 2] - z0) < 0.06


# ---------------------------------------------------------------- 研磨石の当たりやすさの段
# T 字（柱 |x| ≤ 1・高さ 3、板 |x| ≤ 8・厚さ 1、長さ 6）の板の下面では、法線の先の球（中心 (x, 3 − R)）から柱までの距離で段が決まる（余裕 0.05）:
#   R 5.0: √((|x| − 1)² + 2²) ≥ 4.95 → |x| ≥ 5.53、R 3.5: √((|x| − 1)² + 0.5²) ≥ 3.45 → |x| ≥ 4.41、R 2.5: |x| − 1 ≥ 2.45 → |x| ≥ 3.45、
#   R 1.5: |x| − 1 ≥ 1.45 → |x| ≥ 2.45（それより内側は届かない = 従来の凹部）。柱の底（平ら）は段 0。
# 既定の区切り（10 / 5 / 3.5 / 2.5）では板の下面に R 10 が接する所が無いので、仕組みの確かめには 5 / 3.5 / 2.5 を明示して使う
RADII = [5.0, 3.5, 2.5]


def test_polish_tiers_follow_ball_radius():
    m = t_mesh(1.0, 3.0, 8.0, 1.0, 6.0)
    z0 = m.bounds[0, 2]
    pts = np.array([[x, 0.3, z0 + 3.0 - 0.01] for x in (6.0, 5.0, 4.0, 3.0, 2.0, -6.0, -4.0)] + [[0.0, 0.3, z0 + 0.01]])
    pc = PolishCheck(m, 1.5, 0.05)
    bad, tier = pc.check(pts, RADII)
    assert bad.tolist() == [False, False, False, False, True, False, False, False]
    assert tier.tolist() == [0, 1, 2, 3, 3, 0, 2, 0]                 # 届かない点は最後の段
    assert np.array_equal(pc(pts), bad) and pc.check(pts)[1].tolist() == [0] * len(pts)    # 段なしなら全部 0
    # R 1.5 の判定が無効（半径 0）でも段だけは求まる
    bad0, tier0 = PolishCheck(m, 0.0, 0.05).check(pts, RADII)
    assert not bad0.any() and tier0.tolist() == [0, 1, 2, 3, 3, 0, 2, 0]
    # 既定の区切りの先頭 R 10 は板の下面のどこにも接しない（|x| ≥ 1 + √(9.95² − 7²) = 8.07 が要る）
    assert pc.check(pts, [10.0] + RADII)[1].tolist() == [1, 2, 3, 4, 4, 1, 3, 0]
    # 段の判定（_bad_fast）は R 1.5 の判定（_bad）と同じ結果
    g = np.array([[x, y, z0 + 3.0 - 0.01] for x in np.arange(-7.9, 8.0, 0.37) for y in (-2.9, 0.1, 2.9)]
                 + [[x, y, z0 + 0.01] for x in (-0.9, 0.0, 0.9) for y in (-2.9, 0.0, 2.9)])
    q, _, tri = pc.closest(g)
    for r in [10.0] + RADII + [1.5]:
        assert np.array_equal(pc._bad(q, tri, r), pc._bad_fast(q, tri, r)), r


def test_polish_tier_zero_suffices_no_points_in_shallow_concavity():
    """段 0（R 5 が接する）の候補だけで足りるなら、R 1.5 は通るが R 5 は接しない所（板の下面の |x| < 5.53）には置かない。段なしなら置く。"""
    m = t_mesh(1.0, 3.0, 8.0, 1.0, 6.0)
    z0 = m.bounds[0, 2]
    plan = plan_support_points(slice_layers(m, 0.05), SupportCfg(coverage_radius_mm=0.0, bands=[Band(-1, 20)], polish_prefer_radii_mm=RADII), mesh=m)
    s = plan.summary()
    on = np.abs(plan.points[:, 2] - z0 - 3.0) < 0.06
    assert on.sum() > 10 and (np.abs(plan.points[on, 0]) > 5.53).all()
    assert s["polish_prefer_radii_mm"] == RADII and s["polish_tier_points"] == [s["planned_total"], 0, 0, 0]
    assert all(md["polish_tier"] == 0 for md in plan.meta) and s["island_table"][0]["polish_tier_points"] == s["polish_tier_points"]
    plan0 = plan_support_points(slice_layers(m, 0.05), SupportCfg(coverage_radius_mm=0.0, bands=[Band(-1, 20)], polish_prefer_radii_mm=[]), mesh=m)
    on0 = np.abs(plan0.points[:, 2] - z0 - 3.0) < 0.06
    assert (np.abs(plan0.points[on0, 0]) < 5.53).any()                  # 段なしなら R 1.5 だけ守って谷側にも置く
    assert plan0.summary()["planned_total"] == s["planned_total"] and plan0.summary()["shortfall_max"] == s["shortfall_max"] == 0


def test_polish_lower_tier_used_after_tier_zero_and_edges_exhausted():
    """段 0 では足りないとき: 段 0 の候補を縁 0.5 → 0.25 → 0 まで詰めて使い切ってから段 1 を使い、点の meta に段が残る。本数・不足は段なしと同じ。"""
    m = t_mesh(1.0, 3.0, 8.0, 1.0, 6.0)
    z0 = m.bounds[0, 2]
    plan = plan_support_points(slice_layers(m, 0.05), SupportCfg(coverage_radius_mm=0.0, bands=[Band(-1, 60)], polish_prefer_radii_mm=RADII), mesh=m)
    s = plan.summary()
    tiers = np.array([md["polish_tier"] for md in plan.meta])
    assert s["polish_tier_points"] == np.bincount(tiers, minlength=4).tolist() and s["polish_tier_points"][1] > 0
    assert s["polish_tier_points"][2] == s["polish_tier_points"][3] == 0
    ax = np.abs(plan.points[:, 0])
    on = np.abs(plan.points[:, 2] - z0 - 3.0) < 0.06
    assert ((ax[on & (tiers == 1)] > 4.41) & (ax[on & (tiers == 1)] < 5.53)).all() and (ax[on & (tiers == 0)] > 5.53).all()
    # 板が現れた層（60）で置いた順: 段 0（縁を詰めた点を含む）が先、段 1 が後
    seq = [(md["polish_tier"], md["fallback"]) for md in plan.meta if md["layer"] == 60]
    assert seq == sorted(seq) and any(t == 0 and fb > 0 for t, fb in seq) and any(t == 1 for t, _ in seq)
    s0 = plan_support_points(slice_layers(m, 0.05), SupportCfg(coverage_radius_mm=0.0, bands=[Band(-1, 60)], polish_prefer_radii_mm=[]), mesh=m).summary()
    assert (s0["planned_total"], s0["shortfall_max"]) == (s["planned_total"], s["shortfall_max"])


def test_polish_tiers_empty_list_keeps_previous_points():
    """polish_prefer_radii_mm = [] なら点の位置は段を入れる前の islands.py と 1 点も変わらない。
    基準値は段を入れる前のコードで同じ計画を作って求めた（点 58、座標の和 (−7.25, −8.5, 22.0)、二乗和 1504.8125）。"""
    m = t_mesh(1.0, 3.0, 8.0, 1.0, 6.0)
    plan = plan_support_points(slice_layers(m, 0.05), SupportCfg(bands=[Band(-1, 60)], polish_prefer_radii_mm=[]), mesh=m)
    P = plan.points
    assert len(P) == 58 and P.sum(axis=0).round(4).tolist() == [-7.25, -8.5, 22.0] and round(float((P ** 2).sum()), 4) == 1504.8125
    assert not plan.pool.polish_tier.any() and all("polish_tier" not in md for md in plan.meta)
    assert plan.summary()["polish_tier_points"] == [] and plan.summary()["polish_prefer_radii_mm"] == []
    # 全候補が段 0 になる段（R 1.5 よりわずかに大きいだけ）を入れても同じ点
    plan1 = plan_support_points(slice_layers(m, 0.05), SupportCfg(bands=[Band(-1, 60)], polish_prefer_radii_mm=[1.5001]), mesh=m)
    assert np.array_equal(plan1.points, P) and plan1.summary()["polish_tier_points"] == [58, 0]


def test_polish_tier_order_tier_outer_edge_middle_angle_inner():
    """入れ子の順: 研磨の段（外側）→ 縁（中）→ 臨界角（内側）。同じ _place の中で置いた順に (段, 縁, 角) が辞書式に並ぶ。
    段 0 で縁を詰めた点が段 1 の縁 0.5 の点より先（段を下げる前に縁を詰める）、同じ縁の段階では臨界角を緩めた点が縁を詰めた点より先（従来どおり）。
    段は判定を差し替えて x > 5 を段 1 にする（幾何に依らず順だけを見る）。板（10 × 4）が 1 層あたり 0.03 mm ずつ（40° より立って）広がり、層 90 で密度が上がる。"""
    from sla_autoprep.prep.islands import _Planner
    layers = [[box(0, 0, 10, 4)]] + [[box(0, 0, 10, 4 + 0.03 * i)] for i in range(1, 101)]
    cfg = SupportCfg(bands=[Band(90, 20), Band(-1, 120)])
    pl = _Planner(stack_from_polygons(layers), cfg, [cfg.edge_margin_mm])
    pl.tier_radii, pl.n_tiers = [5.0], 2

    def mark(idx, isl):
        pl.pool.polish_tier[idx] = (pl.pool.x[idx] > 5).astype(int)
    pl._mark_unreachable = mark
    plan = pl.run()
    seq = [(md["polish_tier"], md["fallback"], md["angle_level"]) for md in plan.meta if md["layer"] == 90]
    assert seq == sorted(seq)
    first = lambda t, fb, a=None: min(n for n, x in enumerate(seq) if x[0] == t and x[1] == fb and (a is None or x[2] == a))
    assert first(0, 2) < first(1, 0)                    # 段を下げる前に縁を詰める
    assert first(0, 0, 1) < first(0, 1)                 # 縁を詰める前に臨界角を緩める（従来の順）
    assert first(0, 0, 1) < first(1, 0)                 # 段を下げる前に臨界角を緩める（緩める順は 臨界角 → 縁 → 段。sla_autoprep/prep/README.md 2 節）
    pts = plan.points[[md["layer"] == 90 for md in plan.meta]]
    assert (pts[np.array([t for t, _, _ in seq]) == 1, 0] > 5).all()


def test_polish_tier_replace_prefers_better_tier_over_edge_level():
    """置き直しも段が外側: 縁から遠い段階の段 1 より、縁に近い段階の段 0 を選ぶ。段 0 が尽きたら段 1 を使い、meta と記録に段が残る。"""
    m = t_mesh(1.0, 3.0, 8.0, 1.0, 6.0)
    z0 = m.bounds[0, 2]
    cfg = SupportCfg(bands=[Band(-1, 20)], polish_prefer_radii_mm=RADII)
    plan = plan_support_points(slice_layers(m, 0.05), cfg, [0.5, 0.75, 1.0], mesh=m)
    p = plan.pool
    k = int(np.nonzero(np.abs(plan.points[:, 2] - z0 - 3.0) < 0.06)[0][0])
    used = plan.used.copy()
    used[(p.polish_tier == 0) & (p.level >= 2)] = True              # 縁から 1.0 mm 以上内側の段 0 は使えない
    assert np.any(~used & (p.polish_tier == 1) & (p.level >= 2) & (p.birth >= 0))
    new_pts, meta, _, log = replace_failed(plan, plan.points, plan.meta, used, [k], 2, cfg, mesh=m)
    assert log[0]["new"] is not None and log[0]["polish_tier"] == 0 and log[0]["level"] < 2 and meta[k]["polish_tier"] == 0
    used[p.polish_tier == 0] = True                                  # 段 0 が尽きたら段 1
    new_pts, meta, _, log = replace_failed(plan, plan.points, plan.meta, used, [k], 2, cfg, mesh=m)
    assert log[0]["polish_tier"] == 1 and meta[k]["polish_tier"] == 1 and "研磨の段 1" in log[0]["how"]
    assert 4.41 < abs(new_pts[k, 0]) < 5.53


# ---------------------------------------------------------------- 被覆（coverage_radius_mm）
def overhang_stack():
    """10 × 10 mm の底（層 0）の上に、層 20（高さ 1.0 mm）で右へ 6 mm 張り出す（x 10〜16）。張り出した層の必要は 45 × 1.6 = 72 本で、
    底に置いた 100 本で足りるので、本数ルールだけでは張り出しに点が付かない。"""
    return stack_from_polygons([[box(0, 0, 10, 10)]] * 20 + [[box(0, 0, 16, 10)]] * 10)


def test_coverage_adds_points_where_count_is_satisfied():
    from dataclasses import replace
    from scipy.spatial import cKDTree
    cfg0 = SupportCfg(critical_angle_deg=0.0, min_spacing_mm=0.9, bands=BANDS, min_points_per_island=1, coverage_radius_mm=0.0)
    plan0 = plan_support_points(overhang_stack(), cfg0)
    assert len(plan0.points) == 100 and not any(md["layer"] == 20 for md in plan0.meta)      # 本数ルールだけでは張り出しに 0 本
    plan = plan_support_points(overhang_stack(), replace(cfg0, coverage_radius_mm=2.0))
    s = plan.summary()
    cov = np.array([bool(md.get("coverage")) for md in plan.meta])
    assert s["coverage_radius_mm"] == 2.0 and s["coverage_points"] == cov.sum() > 0 and s["coverage_uncovered"] == 0
    assert s["island_table"][0]["coverage_points"] == cov.sum()
    assert all(md["layer"] == 20 for md, c in zip(plan.meta, cov) if c) and (plan.points[cov, 0] > 10).all()
    # 張り出しの候補（層 20 で臨界角の面に入ったもの）はすべていずれかの点から 2 mm 以内
    p = plan.pool
    tgt = np.nonzero((p.birth == 20) & (p.angle == 0))[0]
    d, _ = cKDTree(plan.points).query(p.xyz(tgt))
    assert len(tgt) > 100 and d.max() <= 2.0
    assert cKDTree(plan0.points).query(p.xyz(tgt))[0].max() > 4.0     # 被覆なしでは 4 mm 以上離れた所が残る
    # 足した点は累積に数え、本数ルールの点（底の 100 本）は変わらない。点どうしは最小間隔以上
    assert plan.islands[0].placed == len(plan.points) == 100 + cov.sum()
    assert np.array_equal(plan.points[~cov], plan0.points)
    assert pairwise_min(plan.points[cov]).min() >= 0.9 - 1e-9 and cKDTree(plan.points[~cov]).query(plan.points[cov])[0].min() >= 0.9 - 1e-9


def test_coverage_skips_concave_and_never_places_there():
    """研磨石が届かない凹部（T 字の内側の角）は被覆の対象にも置き場所にもしない。届く下面はすべて 2 mm 以内になる。"""
    from scipy.spatial import cKDTree
    m = t_mesh(1.0, 3.0, 5.0, 1.0, 6.0)
    plan = plan_support_points(slice_layers(m, 0.05), SupportCfg(bands=[Band(-1, 5)], polish_prefer_radii_mm=[]), mesh=m)
    s = plan.summary()
    p = plan.pool
    z0 = m.bounds[0, 2]
    ceil_ = (p.birth >= 0) & (np.abs(p.z - z0 - 3.0) < 0.06) & (p.angle == 0)
    assert p.unreachable[ceil_].sum() > 50 and s["coverage_points"] > 0 and s["coverage_uncovered"] == 0
    d, _ = cKDTree(plan.points).query(p.xyz(np.nonzero(ceil_ & ~p.unreachable)[0]))
    assert d.max() <= 2.0
    assert not p.unreachable[[md["cand"] for md in plan.meta]].any() and not PolishCheck(m, 1.5, 0.05)(plan.points).any()
    # 被覆なしでは本数ルールの数本だけ（板の下面の外側に 2 mm より遠い所が残る）
    plan0 = plan_support_points(slice_layers(m, 0.05), SupportCfg(bands=[Band(-1, 5)], polish_prefer_radii_mm=[], coverage_radius_mm=0.0), mesh=m)
    assert len(plan0.points) < len(plan.points) and cKDTree(plan0.points).query(p.xyz(np.nonzero(ceil_ & ~p.unreachable)[0]))[0].max() > 2.0
