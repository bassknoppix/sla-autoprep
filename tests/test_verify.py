"""検査の判定ロジック（スライスファイル無しで、実測値を合成して確かめる）と、立たなかった点の置き直し。"""
import numpy as np
import pytest
import trimesh

from shapely.geometry import box

from sla_autoprep.prep.config import CenterKeepout, Display, Rules
from sla_autoprep.prep.geometry import slice_layers
from sla_autoprep.prep.islands import plan_support_points, replace_failed
from sla_autoprep.prep.verify import Measurement, ObjectInfo, _merge_contacts, keepout_measure, verify

DISPLAY = Display(218.88, 122.88, 11520, 5120, True, False)


def good_settings(rules):
    s = rules.support
    return {"support_tree_type": "branching", "support_object_elevation": str(s.elevation_mm),
            "branchingsupport_object_elevation": str(s.elevation_mm),
            "material_ow_branchingsupport_head_front_diameter": str(s.head_front_diameter_mm),
            "material_ow_branchingsupport_head_penetration": str(s.head_penetration_mm),
            "material_ow_branchingsupport_head_width": str(s.head_width_mm),
            "material_ow_branchingsupport_pillar_diameter": str(s.pillar_diameter_mm),
            "branchingsupport_base_diameter": f"{s.base_diameter_mm:g}",
            "material_ow_branchingsupport_small_pillar_diameter_percent": f"{s.small_pillar_diameter_percent:g}%",
            "branchingsupport_pillar_widening_factor": f"{s.pillar_widening_factor:g}", "pad_enable": "0"}


def make_meas(contacts, rules, gap=1.5, margin=6.0, empty=(), components=1):
    c = np.array(contacts, float).reshape(-1, 3)
    return Measurement(layers_with=100, layers_bodies=0, layer_height=0.05, elevation_measured_mm=5.0, contacts=c,
                       contact_areas_px=np.full(len(c), 20), merged_contacts=0, empty_layers=list(empty),
                       first_layer_empty=(0 in empty), body_components=components, min_body_gap_mm=gap,
                       min_margin_mm=margin, min_gap_with_supports_mm=0.5, settings=good_settings(rules))


def block_object(name="block#1", x=50.0, y=40.0):
    m = trimesh.creation.box(extents=(30, 20, 10))
    m.apply_translation(-m.bounds.mean(axis=0))
    rules = Rules()
    plan = plan_support_points(slice_layers(m, 0.05), rules.support, [0.5, 0.75, 1.0], mesh=m)
    return m, plan, ObjectInfo(name=name, part="block", x=x, y=y, rot_deg=0.0, minz=-5.0, points=plan.points, meta=plan.meta,
                               islands=plan.summary()["island_table"], bands=rules.support.bands)


def knob_object(name="knob#1", x=50.0, y=40.0):
    """柱 φ12 × 14 mm の上に φ24 のフランジ。層 280 で必要本数が 136 → 272 に増える。"""
    col = trimesh.creation.cylinder(radius=6, height=14, sections=64)
    col.apply_translation([0, 0, 7])
    fl = trimesh.creation.cylinder(radius=12, height=4, sections=64)
    fl.apply_translation([0, 0, 16])
    m = trimesh.util.concatenate([col, fl])
    m.apply_translation(-m.bounds.mean(axis=0))
    rules = Rules()
    rules.support.coverage_radius_mm = 0.0      # 検査の数え方を見るテストなので被覆は切る（フランジ下面の柱寄りに 42 本足される）
    plan = plan_support_points(slice_layers(m, 0.05), rules.support, [0.5, 0.75, 1.0], mesh=m)
    return m, plan, ObjectInfo(name=name, part="knob", x=x, y=y, rot_deg=0.0, minz=float(m.bounds[0, 2]), points=plan.points,
                               meta=plan.meta, islands=plan.summary()["island_table"], bands=rules.support.bands)


def contacts_for(obj, elevation=5.0):
    # 計画点の真下 1 層に接触があるとする（プレート座標）
    c = obj.points.copy()
    c[:, 0] += obj.x
    c[:, 1] += obj.y
    c[:, 2] += -obj.minz + elevation - 0.05
    return c


def test_merge_contacts_same_head_only():
    tips = np.array([[10.0, 10.0, 5.0], [10.0, 10.4, 5.05], [10.9, 10.0, 5.0], [10.0, 10.3, 7.0]])
    areas = np.array([9, 7, 9, 9])
    out, a, merged = _merge_contacts(tips, areas, 0.5, 0.5)
    assert merged == 1 and len(out) == 3
    assert a.max() == 16


def test_verify_ok_when_all_points_stand():
    m, plan, obj = block_object()
    rules = Rules()
    r = verify(make_meas(contacts_for(obj), rules), [obj], rules, DISPLAY)
    assert r.ok, r.reasons
    assert r.objects[0]["measured"] == 720 and r.failed_points["block#1"] == []
    row = r.objects[0]["islands"][0]
    assert row["required_max"] == 720 and row["required_max_layer"] == 0 and row["planned"] == 720 and row["stood"] == 720
    assert row["ok"] and row["worst_required"] == 720 and row["worst_stood"] == 720 and row["allowed_diff"] == 72
    assert [c["required"] for c in row["checkpoints"]] == [720, 720, 600]       # 出現層、3 層目、10 層目（帯 10 層 120 / 20 層 100）
    assert row["tip_points"] == 720 and row["genuine"]


def test_verify_detects_failed_points_and_tolerance():
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    r = verify(make_meas(c[:-5], rules), [obj], rules, DISPLAY)           # 5 本欠け（0.7 %）→ 許容差内で OK、欠けは記録
    assert r.ok and len(r.failed_points["block#1"]) == 5
    r = verify(make_meas(c[:-72], rules), [obj], rules, DISPLAY)          # 72 本欠け（10 %）→ 許容差ちょうどで OK
    assert r.ok
    r = verify(make_meas(c[:-73], rules), [obj], rules, DISPLAY)          # 73 本欠け → NG（層 0 で必要 720 に対し 647）
    assert not r.ok and any("必要 720 本に対し立った点 647 本（計画 720 本、許容差 −72）" in s for s in r.reasons)
    assert r.objects[0]["islands"][0]["worst_layer"] == 0


def test_verify_checks_cumulative_per_layer():
    """フランジで必要本数が増える部品: 層 280 以降の累積が足りなければ NG、柱の分だけでは層 279 まで OK。"""
    m, plan, obj = knob_object()
    rules = Rules()
    row0 = obj.islands[0]
    r1 = row0["required_max"]                                      # フランジ: 60 × 4.52 cm² = 271〜272（多角形近似による）
    assert row0["required_max_layer"] == 280 and r1 in (271, 272)
    r0 = row0["trace"][0][3]                                       # 柱の底: 120 × 1.13 cm² = 135〜136
    assert r0 in (135, 136)
    c = contacts_for(obj)
    flange = np.array([md["layer"] == 280 for md in obj.meta])
    assert flange.sum() == r1 - r0
    # フランジの点が 30 本立たない（r1 − 30 < r1 − 27）→ 層 280 で NG
    keep = np.ones(len(c), bool)
    keep[np.nonzero(flange)[0][:30]] = False
    r = verify(make_meas(c[keep], rules), [obj], rules, DISPLAY)
    assert not r.ok
    row = r.objects[0]["islands"][0]
    assert row["worst_layer"] >= 280 and row["worst_required"] == r1 and row["worst_stood"] == r1 - 30 and row["allowed_diff"] == 27
    # 柱の点が 30 本立たない: 層 0 で 136 − 30 = 106 < 136 − 14 → NG（層 0）
    keep = np.ones(len(c), bool)
    keep[np.nonzero(~flange)[0][:30]] = False
    r = verify(make_meas(c[keep], rules), [obj], rules, DISPLAY)
    assert not r.ok and r.objects[0]["islands"][0]["worst_layer"] == 0
    # 柱の点が 10 本立たない: 層 0 で 126 ≥ 136 − 14、層 280 で 262 ≥ 272 − 27 → OK
    keep = np.ones(len(c), bool)
    keep[np.nonzero(~flange)[0][:10]] = False
    r = verify(make_meas(c[keep], rules), [obj], rules, DISPLAY)
    assert r.ok, r.reasons


def test_verify_requires_at_least_one_contact_for_new_island():
    m, plan, obj = block_object()
    rules = Rules()
    tiny = ObjectInfo("t#1", "t", 10, 10, 0, -1.0, points=np.array([[0.0, 0.0, -1.0]]),
                      meta=[dict(island=0, layer=0, cand=0, fallback=0, angle_level=0, moves=[])],
                      islands=[dict(id=0, birth_layer=0, end_layer=4, birth_z_mm=-1.0, layer_height=0.05, parents=[], merged_into=None,
                                    required_max=1, required_max_layer=0, area_max_cm2=0.001, trace=[[L, L, 0.001, 1, 1] for L in range(5)])],
                      bands=rules.support.bands)
    r = verify(make_meas(np.zeros((0, 3)), rules), [tiny], rules, DISPLAY)
    assert not r.ok and "必要 1 本に対し立った点 0 本" in r.reasons[0]


def test_verify_geometry_rules():
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    r = verify(make_meas(c, rules, gap=0.8, components=2), [obj, ObjectInfo("b#2", "block", 120, 40, 0, -5.0, obj.points, obj.meta)],
               rules, DISPLAY)
    assert not r.ok and any("本体間隔" in s for s in r.reasons)
    r = verify(make_meas(c, rules, margin=4.0), [obj], rules, DISPLAY)
    assert any("余白" in s for s in r.reasons)
    r = verify(make_meas(c, rules, empty=(0, 7)), [obj], rules, DISPLAY)
    assert any("1 層目" in s for s in r.reasons) and any("空の層" in s for s in r.reasons)
    bad = make_meas(c, rules)
    bad.settings["material_ow_branchingsupport_head_front_diameter"] = "0.4"
    r = verify(bad, [obj], rules, DISPLAY)
    assert any("SL1 内のサポート設定" in s for s in r.reasons)


def test_verify_slicer_elevation_for_tip_ball():
    """先端の球: PrusaSlicer には突き出し分を引いた浮かせ高さ（4.7）を渡すので、SL1 内の設定はその値と照合し、
    実測の浮かせ高さ（部品の最下面 5.0）は設定の elevation_mm と比べる。"""
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    meas = make_meas(c, rules)
    meas.settings["support_object_elevation"] = meas.settings["branchingsupport_object_elevation"] = "4.7"
    r = verify(meas, [obj], rules, DISPLAY, slicer_elevation_mm=4.7)
    assert r.ok and r.settings_ok and not r.warnings
    r = verify(meas, [obj], rules, DISPLAY)                                   # 補正を伝えないと設定違いで NG
    assert not r.ok and "support_object_elevation" in r.settings_diff


def test_replace_failed_moves_inward():
    m, plan, obj = block_object()
    rules = Rules()
    # 縁に最も近い 3 点を「立たなかった」ことにする
    depth = np.minimum(15 - np.abs(plan.points[:, 0]), 10 - np.abs(plan.points[:, 1]))
    failed = [int(i) for i in np.argsort(depth)[:3]]
    pts, meta, used, log = replace_failed(plan, plan.points, plan.meta, plan.used, failed, 1, rules.support, mesh=m)
    assert len(pts) == 720 and sum(1 for l in log if l["new"]) == 3
    for l in log:
        nd = min(15 - abs(l["new"][0]), 10 - abs(l["new"][1]))
        assert nd >= 0.75 - 1e-6                       # 縁から 1 段階（0.25）内側
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=2)
    assert d[:, 1].min() >= rules.support.tip_min_spacing_mm - 1e-6      # 底面の点は先端（年齢 0）なので 0.6 間隔


# ---------------------------------------------------------------- 中央帯（切れ目の上にサポート・パッドが無いこと）
def test_keepout_measure_counts_pixels_and_distance():
    H, W = DISPLAY.pixels_y, DISPLAY.pixels_x
    k = CenterKeepout(enabled=True, axis="x", cut_width_mm=0.5, clearance_mm=3.0)
    proj = np.zeros((H, W), bool)
    # mirror_y = False: 行 r の y = (H − r − 0.5) × 0.024。y = 20 mm 付近（帯の外、帯まで 41 mm）に 10×10 画素
    r0 = int(H - 20 / DISPLAY.px_y_mm)
    proj[r0:r0 + 10, 100:110] = True
    info, n, d = keepout_measure(proj, DISPLAY, k)
    assert info["center_mm"] == pytest.approx(61.44) and info["half_width_mm"] == 0.25
    assert n == 0 and d == pytest.approx(61.44 - 0.25 - 20.0, abs=0.05)
    # 帯の中心行に画素を足すと数えられ、距離 0
    rc = int(H - 61.44 / DISPLAY.px_y_mm)
    proj[rc, 5000:5004] = True
    info, n, d = keepout_measure(proj, DISPLAY, k)
    assert n == 4 and d == 0.0
    assert keepout_measure(proj, DISPLAY, CenterKeepout(enabled=False)) == (None, 0, float("inf"))
    assert keepout_measure(proj, DISPLAY, None) == (None, 0, float("inf"))


def test_verify_ng_when_projection_touches_keepout_band():
    m, plan, obj = block_object(x=50.0, y=40.0)
    obj.footprint = box(35, 30, 65, 50)
    rules = Rules()
    ok = make_meas(contacts_for(obj), rules)
    ok.keepout = dict(axis="x", center_mm=61.44, half_width_mm=0.25, cut_width_mm=0.5, clearance_mm=3.0)
    ok.keepout_pixels, ok.keepout_min_distance_mm = 0, 8.0
    r = verify(ok, [obj], rules, DISPLAY)
    assert r.ok, r.reasons
    # ラフト層の足だけが帯に掛かるのは許容
    ok.keepout_raft_pixels, ok.keepout_raft_min_distance_mm = 500, 0.0
    assert verify(ok, [obj], rules, DISPLAY).ok
    bad = make_meas(contacts_for(obj), rules)
    bad.keepout = ok.keepout
    bad.keepout_pixels, bad.keepout_min_distance_mm, bad.keepout_first_layer, bad.keepout_raft_pixels = 37, 0.0, 12, 500
    r = verify(bad, [obj], rules, DISPLAY)
    assert not r.ok and any("ラフトより上の層 12 でサポート本体／モデルが切れ目の帯（Y 61.44 ± 0.25 mm）に掛かる（帯内 37 px。ラフト層の足 500 px は許容）"
                            "、最も近い物体 block#1（本体から帯まで 11.19 mm）" in s for s in r.reasons)
    # 無効なら画素があっても見ない
    rules.placement.center_keepout = CenterKeepout(enabled=False)
    r = verify(bad, [obj], rules, DISPLAY)
    assert r.ok


# ---------------------------------------------------------------- 置き直し: 点を削除しない、上の層へ移す、不足を記録
def column_with_wider_top():
    """1×1 mm の柱 10 層の上に 5×5 mm（層 10 で新しい下向き面）。底には 0.7 間隔で 2 本（最低本数）が対角に入るだけ。"""
    from shapely.geometry import box
    from sla_autoprep.prep.geometry import stack_from_polygons
    from sla_autoprep.prep.config import Band, SupportCfg
    cfg = SupportCfg(critical_angle_deg=0.0, edge_margin_mm=0.1, min_spacing_mm=0.7, tip_min_spacing_mm=0.7,
                     bands=[Band(3, 120), Band(10, 80), Band(-1, 10)], coverage_radius_mm=0.0)
    layers = [[box(0, 0, 1, 1)]] * 10 + [[box(-2, -2, 3, 3)]] * 5
    plan = plan_support_points(stack_from_polygons(layers), cfg, [0.1, 0.35, 0.6])
    return cfg, plan


def test_replace_failed_never_deletes_and_moves_up_when_exhausted():
    cfg, plan = column_with_wider_top()
    n = len(plan.points)
    bottom = [k for k, md in enumerate(plan.meta) if md["layer"] == 0]
    assert len(bottom) == 2 and n == 3
    # 底の 1 本が立たない: 底の面にはもう 1 本（立っている）と元の位置から 0.7 離れた候補が無いので、上の層（層 10 の面）に移る。削除はしない
    pts, meta, used, log = replace_failed(plan, plan.points, plan.meta, plan.used, [bottom[0]], 1, cfg, max_layers_up=20)
    assert len(pts) == n and log[0]["new"] is not None
    assert log[0]["layers_up"] == 10 and log[0]["birth_layer"] == 10 and meta[bottom[0]]["birth_layer"] == 10   # 同じ島の上の面（層 10）へ
    assert abs(pts[bottom[0], 2] - 0.5) < 1e-6 and meta[bottom[0]]["replaced"] == 1 and not meta[bottom[0]].get("unplaceable")
    # 上の層の候補が届かない（max_layers_up が小さい）と置き直せないが、点は元の位置に残り unplaceable が付く
    pts2, meta2, used2, log2 = replace_failed(plan, plan.points, plan.meta, plan.used, [bottom[0]], 1, cfg, max_layers_up=5)
    assert len(pts2) == n and log2[0]["new"] is None and log2[0]["old"] == [round(float(v), 3) for v in plan.points[bottom[0]]]
    assert meta2[bottom[0]].get("unplaceable") and meta2[bottom[0]]["replaced"] == 1
    assert np.array_equal(pts2, plan.points)


def test_replace_failed_twice_prefers_next_face_up():
    cfg, plan = column_with_wider_top()
    top = [k for k, md in enumerate(plan.meta) if md["layer"] == 10][0]
    meta = [dict(md) for md in plan.meta]
    meta[top]["replaced"] = 1                                      # 既に 1 回失敗している（層 10 の面には同じ面の候補が十分ある）
    pts, meta2, used, log = replace_failed(plan, plan.points, meta, plan.used, [top], 1, cfg, max_layers_up=20)
    assert len(pts) == len(plan.points) and meta2[top]["replaced"] == 2
    # 2 回目の失敗なので上の層を先に試すが、層 10 より上に新しい面は無い → 同じ面の候補（縁から内側）に置く
    assert log[0]["how"] != "上の層" and log[0]["birth_layer"] == 10
    # 1 回目の失敗なら同じ面の候補をそのまま使う
    pts, meta3, used, log = replace_failed(plan, plan.points, plan.meta, plan.used, [top], 1, cfg, max_layers_up=20)
    assert log[0]["how"].startswith("縁") and meta3[top]["replaced"] == 1


def test_verify_reports_shortfall_for_unplaceable_points():
    """置き直せなかった点は計画に残り、立たなければ必要本数との差が NG 理由に出る。"""
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    for md in obj.meta[:80]:
        md["unplaceable"] = True
    r = verify(make_meas(c[80:], rules), [obj], rules, DISPLAY)
    assert not r.ok and r.objects[0]["planned"] == 720 and r.objects[0]["islands"][0]["worst_stood"] == 640
    assert any("必要 720 本に対し立った点 640 本（計画 720 本、許容差 −72）" in s for s in r.reasons)


# ---------------------------------------------------------------- 露光面積（層 1 以降の最大）
def test_verify_ng_when_exposure_exceeds_limit():
    m, plan, obj = block_object()
    rules = Rules()
    ms = make_meas(contacts_for(obj), rules)
    # 判定はモデルのみ（サポートなしスライス、ラフト層を除く）。サポート込みの値は参考で、超えていても NG にしない
    ms.exposure_max_mm2, ms.exposure_max_layer, ms.exposure_max_pct = 13000.0, 1, 13000.0 / (218.88 * 122.88) * 100
    ms.exposure_model_max_mm2, ms.exposure_model_max_layer, ms.exposure_model_max_pct = 9000.0, 107, 9000.0 / (218.88 * 122.88) * 100
    assert verify(ms, [obj], rules, DISPLAY).ok
    ms.exposure_model_max_mm2, ms.exposure_model_max_pct = 12000.0, 12000.0 / (218.88 * 122.88) * 100     # 44.6 %
    r = verify(ms, [obj], rules, DISPLAY)
    assert not r.ok and any("最大露光面積（モデルのみ、ラフト層を除く）12000 mm²（層 107、44.6 %） > 上限 40 %" in s for s in r.reasons)
    assert not r.fixable_by_retry                                     # 置き直しでは直らない
    c = contacts_for(obj)
    assert verify(make_meas(c[:-100], rules), [obj], rules, DISPLAY).fixable_by_retry   # 本数だけの NG は直せる
    rules.placement.max_exposure_pct = 0.0
    assert verify(ms, [obj], rules, DISPLAY).ok


# ---------------------------------------------------------------- パッド無し: 足の検査と SL1 内設定の照合
def test_verify_ng_when_tree_has_no_foot():
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    ms = make_meas(c, rules)
    # 全接触が木 1 に属し、木 1 に足がある → OK
    ms.feet = dict(foot_layers=10, trees=1, trees_with_foot=1, tip_labels=[1] * len(c), label_has_foot=[False, True])
    r = verify(ms, [obj], rules, DISPLAY)
    assert r.ok and r.objects[0]["feet"] == dict(contacts=len(c), trees=1, without_foot=0)
    # 足の無い木 2 に 10 本が属する → NG
    ms.feet = dict(foot_layers=10, trees=2, trees_with_foot=1, tip_labels=[1] * (len(c) - 10) + [2] * 10, label_has_foot=[False, True, False])
    r = verify(ms, [obj], rules, DISPLAY)
    assert not r.ok and any("block#1: サポートの木 1 本に層 0〜9 の足が無い" in s for s in r.reasons) and not r.fixable_by_retry
    assert r.objects[0]["feet"]["without_foot"] == 1


def test_verify_requires_pad_disabled_in_sl1():
    m, plan, obj = block_object()
    rules = Rules()
    bad = make_meas(contacts_for(obj), rules)
    bad.settings["pad_enable"] = "1"
    r = verify(bad, [obj], rules, DISPLAY)
    assert not r.ok and any("pad_enable=1(期待 0)" in s for s in r.reasons)


def test_template_mode_ignores_plate_only_checks():
    """型（ベッド中央の 1 個）の検査では中央帯・露光・間隔・余白を見ない（本数・足・空の層・設定だけ）。置き直しで直せる判定も本数だけで決まる。"""
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    ms = make_meas(c[:-100], rules, gap=0.5, margin=1.0)
    ms.keepout = dict(axis="x", center_mm=61.44, half_width_mm=0.25, cut_width_mm=0.5, clearance_mm=3.0)
    ms.keepout_pixels, ms.keepout_first_layer = 5000, 12
    ms.exposure_model_max_mm2, ms.exposure_model_max_layer, ms.exposure_model_max_pct = 12000.0, 107, 50.0
    r = verify(ms, [obj], rules, DISPLAY)
    assert not r.ok and not r.fixable_by_retry and len(r.reasons) >= 3
    rt = verify(ms, [obj], rules, DISPLAY, template=True)
    assert not rt.ok and rt.fixable_by_retry and len(rt.reasons) == 1 and "必要 720 本" in rt.reasons[0]
    ms2 = make_meas(c, rules, gap=0.5, margin=1.0)
    ms2.keepout, ms2.keepout_pixels, ms2.keepout_first_layer = ms.keepout, 5000, 12
    assert verify(ms2, [obj], rules, DISPLAY, template=True).ok


# ---------------------------------------------------------------- 地面の検査（サポートの 3D の連結が層 0 に届くか）
def _ground(layers_top_down, bodies=None, min_mm3=0.0):
    """layers_top_down: 上の層から順の (i, サポートあり側の画素) 。bodies: 層番号 → 本体の画素。"""
    from sla_autoprep.prep.verify import _Grounding
    g = _Grounding()
    for i, w in layers_top_down:
        b = (bodies or {}).get(i, np.zeros_like(w))
        g.add(i, w & ~b, b)
    return g, g.result(min_mm3, 0.019, 0.024, 0.05, lambda cx, cy: (cx, cy))


def test_grounding_finds_branch_that_ends_in_the_air():
    H, W = 60, 80
    n = 12
    layers = []
    for i in range(n - 1, -1, -1):
        w = np.zeros((H, W), bool)
        w[10:20, 10:20] = True                  # 層 0 から立つ柱
        if 5 <= i <= 10:
            w[30:40, 50:60] = True              # 層 5〜10 だけの枝（下に何も無い）
        layers.append((i, w))
    g, (floating, bad) = _ground(layers)
    assert len(floating) == 1
    f = floating[0]
    assert f["layer_min"] == 5 and f["layer_max"] == 10 and not f["landed"]
    assert f["z_min_mm"] == 0.25 and f["z_max_mm"] == 0.55
    assert f["volume_mm3"] == pytest.approx(6 * 100 * 0.019 * 0.024 * 0.05, abs=1e-4)
    # 小さい塊は数えない
    _, (floating, _) = _ground(layers, min_mm3=1.0)
    assert floating == []


def test_grounding_follows_slanted_branch_and_merges():
    """1 層ごとに 1 画素ずつ斜めにずれる細い枝（上下の層で重ならない）も 1 画素の余裕でつながる。下で別の柱に合流する枝も届く。"""
    H, W = 40, 120
    n = 30
    layers = []
    for i in range(n - 1, -1, -1):
        w = np.zeros((H, W), bool)
        w[5:8, 5:8] = True                       # 層 0 から立つ柱
        if i >= 10:
            x = 10 + 2 * (n - 1 - i)             # 1 層ごとに 2 画素ずつずれる幅 2 の枝（上下で重ならず、斜めに隣接するだけ）
            w[20:22, x:x + 2] = True
        if 10 <= i <= 12:
            w[20:22, 40:110] = True              # 枝の下端を柱へつなぐ横の梁
            w[5:22, 105:110] = True
        if i < 12:
            w[5:22, 105:110] = True              # 梁から下は柱
        layers.append((i, w))
    _, (floating, _) = _ground(layers)
    assert floating == []


def test_grounding_marks_branch_landing_on_model():
    H, W = 40, 40
    body = np.zeros((H, W), bool)
    body[5:35, 5:35] = True
    layers, bodies = [], {}
    for i in range(9, -1, -1):
        w = np.zeros((H, W), bool)
        if i <= 3:                               # 層 0〜3 は本体（地面に立つ部品ではなく、別の木が支える想定で層 0 に届く）
            w |= body
            bodies[i] = body
        if 4 <= i <= 8:
            w[15:20, 15:20] = True               # 本体の上に乗る枝
        layers.append((i, w))
    _, (floating, _) = _ground(layers, bodies)
    assert len(floating) == 1 and floating[0]["landed"]


def test_merge_contacts_carries_tags():
    tips = np.array([[10.0, 10.0, 5.0], [10.0, 10.4, 5.05], [20.0, 10.0, 5.0]])
    out, a, merged, tags = _merge_contacts(tips, np.array([9, 7, 9]), 0.5, 0.5, tags=np.array([False, True, False]))
    assert merged == 1 and tags.tolist() == [True, False]


def test_verify_floating_branch_contacts_are_replaced():
    m, plan, obj = block_object()
    rules = Rules()
    c = contacts_for(obj)
    ms = make_meas(c, rules)
    cf = np.zeros(len(c), bool)
    cf[:3] = True
    ms.grounding_checked, ms.contact_floating = True, cf
    ms.floating = [dict(z_min_mm=6.6, z_max_mm=12.05, layer_min=132, layer_max=240, volume_mm3=7.55, max_area_mm2=2.79,
                        landed=False, x_mm=60.0, y_mm=40.0, contacts=3)]
    r = verify(ms, [obj], rules, DISPLAY, template=True)
    assert not r.ok and r.fixable_by_retry           # 付いた計画点を置き直せば直る見込み
    assert any("層 0 に届かないサポートの塊（宙に浮いて終わる）" in s for s in r.reasons)
    assert len(r.failed_points["block#1"]) == 3 and r.objects[0]["floating_points"] == 3
    # 計画点に付いていない塊は置き直しでは直らない
    ms.contact_floating = np.zeros(len(c), bool)
    ms.floating[0]["contacts"] = 0
    r = verify(ms, [obj], rules, DISPLAY, template=True)
    assert not r.ok and not r.fixable_by_retry and r.failed_points["block#1"] == []
