"""ダミー部品（samples/。samples/make_samples.py で作る）での回帰: 累積方式の本数ルールの計画本数と配置。スライスはしない。
実測の基準値は sla_autoprep/prep/README.md 5 節。
設定は config/rules.toml ではなく tests/data/rules_regression.toml（回帰用に固定した値。config/rules.toml を変えてもこのテストは落ちない）。

検算: block（平らな底 30×20 = 6 cm²）は出現層で 120 × 6 = 720 本（先端なので 0.6 間隔で選ぶ）、以降は断面が同じで密度が下がるので増えない。
      knob（φ12 柱の上に φ24 フランジ）は柱の底 1.124 cm² × 120 = 135 本、層 280 のフランジ 4.495 cm² × 60 = 270 本 → 135 本を追加。
      ring（φ16〜24）は 2.497 cm² × 120 = 300 本。
      bracket_tilt（35° の L 字板）は断面が高さとともに増え、最大 3.23 cm² × 60 = 194 本。"""
import os

import numpy as np
import pytest

from sla_autoprep.prep.config import Display, load_rules, read_ini
from sla_autoprep.prep.geometry import footprint, load_part, slice_layers
from sla_autoprep.prep.islands import plan_support_points
from dataclasses import replace

from sla_autoprep.prep.placement import PartSpec, keepout_band, place_all
from tests.conftest import ROOT

SAMPLES = os.path.join(ROOT, "samples")
RULES = os.path.join(ROOT, "tests", "data", "rules_regression.toml")   # 回帰専用に固定した設定（密度帯 120 / 100 / 60）
EXPECT = {  # 計画本数（累積）, 必要本数の最大, その層, 縁を緩和して置いた点, 臨界角を緩和して置いた点, 先端で詰めた点, 不足の最大
    # 帯 10 層 120 / 20 層 100 / 以降 60、先端 10 層。5 層 120 / 10 層 80 / 60・先端 5 層では bracket_tilt (194, 194, 81, 45, 0, 23, 0)
    "block": (720, 720, 0, 0, 0, 720, 0),
    # knob: 研磨の段（R 10 / 5 / 3.5 / 2.5）でフランジ下面の柱寄り（大きい球が接しない）を後回しにし、良い段の外周を縁を詰めて使う
    # （縁を緩和 0 → 36。R 5 が接しない段 2 が 30 本残る）。段なし（polish_prefer_radii_mm = []）では (270, 270, 280, 0, 0, 135, 0)
    # 被覆（R 2.0 mm）: フランジ下面の柱寄り（研磨の段 2〜3）に 37 本（被覆なしでは 270 = 柱の底 135 ＋ フランジ 135 で、柱寄りに 2 mm より遠い所が残った）
    "knob": (307, 270, 280, 36, 0, 135, 0),
    # 35° の板: 10 層目（0.40 cm²）で必要 49 に対し置ける面が足りず不足 1（検査の許容差内）。被覆で 154 本（うち 15 本は本数ルールの点の代わり）。
    # 被覆なしでは 194 本で、必要本数の最大（層 81）より上の斜面の下面には 1 本も足されなかった（被覆を入れた理由と同じ）。縁の緩和は 84 → 88
    "bracket_tilt": (333, 194, 81, 88, 4, 49, 1),
    "ring": (300, 300, 0, 0, 0, 300, 0),
}
EXPECT_TIERS = {"block": [720, 0, 0, 0, 0], "knob": [156, 84, 48, 19, 0], "bracket_tilt": [333, 0, 0, 0, 0], "ring": [300, 0, 0, 0, 0]}   # 研磨の段ごとの本数（R 10 / 5 / 3.5 / 2.5）
EXPECT_COVERAGE = {"block": 0, "knob": 37, "bracket_tilt": 154, "ring": 0}   # 被覆（R 2.0 mm）で足した点


@pytest.fixture(scope="module")
def rules():
    return load_rules(RULES)


@pytest.mark.parametrize("name", list(EXPECT))
def test_planned_counts(rules, name):
    path = os.path.join(SAMPLES, name + ".stl")
    if not os.path.exists(path):
        pytest.skip("samples/ にダミー部品の STL が無い（samples/make_samples.py で作る）")
    m = load_part(path)
    plan = plan_support_points(slice_layers(m, 0.05), rules.support, [0.5, 0.75, 1.0], mesh=m, key=name)
    s = plan.summary()
    assert s["islands"] == 1
    assert (s["planned_total"], s["required_peak"], s["required_peak_layer"], s["fallback_points"], s["angle_relaxed_points"],
            s["tip_points"], s["shortfall_max"]) == EXPECT[name]
    assert len(plan.points) == EXPECT[name][0] and plan.islands[0].placed == EXPECT[name][0]
    assert s["polish_tier_points"] == EXPECT_TIERS[name]
    assert (s["coverage_radius_mm"], s["coverage_points"], s["coverage_uncovered"]) == (2.0, EXPECT_COVERAGE[name], 0)


def test_placement_of_ten_parts(rules):
    paths = {n: os.path.join(SAMPLES, n + ".stl") for n in EXPECT}
    if not all(os.path.exists(p) for p in paths.values()):
        pytest.skip("samples/ にダミー部品の STL が無い（samples/make_samples.py で作る）")
    d = Display.from_ini(read_ini(rules.slicer.printer_ini))
    specs = []
    for n, cnt in (("block", 2), ("knob", 3), ("bracket_tilt", 2), ("ring", 3)):
        m = load_part(paths[n])
        fp = footprint(m)
        area = [a * 100.0 for a in plan_support_points(slice_layers(m, 0.05), rules.support, [0.5, 0.75, 1.0], mesh=m, key=n).area_per_layer]
        specs += [PartSpec(n, f"{n}#{k + 1}", fp, data=dict(area_per_layer_mm2=area, height_mm=float(m.extents[2]))) for k in range(cnt)]   # __main__ と同じく高さも渡す
    plates = place_all(specs, d.width_mm, d.height_mm, rules.placement, pixel_mm=(d.px_x_mm, d.px_y_mm))
    assert len(plates) == 1 and len(plates[0].items) == 10
    assert all(it.rot_deg == 0 for it in plates[0].items)
    # 露光面積上限 40 %: 10 個の見積もりは 2933 mm² = 13.3 %（分母 = 配置できる面積 22116 mm²（切れ目 1.0 mm）、層 137）で上限に届かない。
    # 複数種類なので layout = auto → 均等分散（cvt）＋釣り合い（部品の入れ替え）。画素格子に丸めた後の値。
    # 初期格子で種類を交互に入れ、入れ替えの目的関数の主項を種類の偏りにした。10 個では升目が 1×1 になり（min_per_cell 6）偏りは常に 0 なので
    # 種類ごとの重心のずれの最大（25.7 mm）→ 全体の重心 → 4 区画の比 の順。入れ替え 2 回、最近接 8.85 → 11.91 mm
    # 接触組: 天面が最大 − 0.5 mm 以内 = bracket_tilt（高さ 21.30 mm）2 個だけ（knob 18.0、block 10.0、ring 8.0）。
    # 目的関数の先頭に接触の散らばり（最大空白の半径）を置いても、選ばれる入れ替えは同じ 2 回で配置は変わらない（113.41 → 101.77 mm。
    # 大きな bracket_tilt（40 × 27.4）は小さい部品の升目に入らない）
    e = plates[0].exposure
    assert e["max_count"] == 10 and e["estimate_mm2"] == pytest.approx(2933, abs=2) and e["estimate_pct"] == pytest.approx(13.26, abs=0.05)
    assert e["areas"]["basis"] == "placeable" and e["areas"]["basis_mm2"] == pytest.approx(22116, abs=1) and e["grid"]["method"] == "cvt"
    assert plates[0].layout == "cvt" and e["grid"]["iterations"] == 28 and e["grid"]["converged"]
    assert [d_["count"] for d_ in e["grid"]["init"]] == [5, 5]
    b = e["grid"]["balance"]
    assert b["enabled"] and b["swaps"] == 2 and [r["swaps"] for r in b["rounds"]] == [2, 0]
    assert b["before"]["offset_mm"] == pytest.approx(2.778, abs=1e-3) and b["before"]["quadrant_ratio"] == pytest.approx(1.235, abs=1e-3)
    assert b["before"]["type_mix_rms"] == 0.0 and b["before"]["max_type_offset_mm"] == pytest.approx(25.742, abs=1e-3) and b["mix_cells"] == [1, 1]
    assert plates[0].min_gap() == pytest.approx(11.912, abs=1e-3) and plates[0].min_gap() == pytest.approx(e["gap_mm"], abs=1e-5)
    assert plates[0].min_margin() == pytest.approx(11.883, abs=1e-3) and plates[0].min_keepout_distance() == pytest.approx(12.707, abs=1e-3)
    ev = e["layout_eval"]
    assert (ev["nearest_gap_mm"]["min"], ev["nearest_gap_mm"]["max"]) == (pytest.approx(11.912, abs=1e-3), pytest.approx(14.247, abs=1e-3))
    assert ev["centroid_offset_mm"] == [pytest.approx(-0.081, abs=1e-3), pytest.approx(0.926, abs=1e-3)]
    assert ev["quadrant_ratio"] == pytest.approx(1.635, abs=1e-3)
    assert ev["type_mix"]["cells"] == [1, 1] and ev["max_type_offset_mm"] < 25.742 and len(ev["by_type"]) == 4
    assert b["after"]["offset_mm"] == pytest.approx(float(np.hypot(*ev["centroid_offset_mm"])), abs=1e-6)
    ct = ev["contact"]
    assert ct["enabled"] and ct["objective"] and ct["count"] == 2 and ct["height_max_mm"] == pytest.approx(21.303, abs=1e-3)
    assert {m_["name"]: m_["contact"] for m_ in ct["members"]} == dict(block=False, knob=False, bracket_tilt=True, ring=False)
    assert ct["spread_mm"] == pytest.approx(101.773, abs=1e-3) and ct["spread_point_mm"] == pytest.approx([88.0, 6.0]) and ct["points"] == 5408
    assert b["objective"].startswith("辞書式: 主 = 接触の散らばり") and b["before"]["contact_spread_mm"] == pytest.approx(113.413, abs=1e-3)
    assert b["after"]["contact_spread_mm"] == pytest.approx(ct["spread_mm"])
    pc = place_all(specs, d.width_mm, d.height_mm, replace(rules.placement, contact_spread=False), pixel_mm=(d.px_x_mm, d.px_y_mm))[0]
    assert [(it.name, it.x, it.y) for it in pc.items] == [(it.name, it.x, it.y) for it in plates[0].items]     # 無効でも同じ配置
    assert not pc.exposure["layout_eval"]["contact"]["objective"] and pc.exposure["layout_eval"]["contact"]["spread_mm"] == pytest.approx(101.773, abs=1e-3)
    # 釣り合いを無効にすると入れ替え前（cvt のみ）と同じ
    pn = place_all(specs, d.width_mm, d.height_mm, replace(rules.placement, cvt_balance_exposure=False), pixel_mm=(d.px_x_mm, d.px_y_mm))[0]
    evn = pn.exposure["layout_eval"]
    assert pn.exposure["grid"]["balance"]["swaps"] == 0 and pn.min_gap() == pytest.approx(4.084, abs=1e-3)
    assert evn["centroid_offset_mm"] == [pytest.approx(-2.035, abs=1e-3), pytest.approx(-1.891, abs=1e-3)] and evn["quadrant_ratio"] == pytest.approx(1.235, abs=1e-3)
    assert sum(it.poly.bounds[3] <= 61.44 for it in plates[0].items) == 5
    for it in plates[0].items:
        for jt in plates[0].items:
            assert it is jt or not it.poly.intersects(jt.poly)
    band = keepout_band(d.width_mm, d.height_mm, rules.placement)
    assert all(it.poly.distance(band) >= 1.0 - 1e-6 for it in plates[0].items)
    # 固定 gap（露光上限なし）なら従来どおり帯の下側に 1 mm 間隔で詰まる
    cfg0 = replace(rules.placement, max_exposure_pct=0.0)
    plates0 = place_all(specs, d.width_mm, d.height_mm, cfg0)
    assert len(plates0) == 1 and plates0[0].min_gap() == pytest.approx(1.0, abs=1e-5)
    assert plates0[0].min_keepout_distance() == pytest.approx(7.94, abs=1e-5) and max(it.poly.bounds[3] for it in plates0[0].items) == pytest.approx(50.0, abs=1e-5)
