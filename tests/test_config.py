"""prep の設定（sla_autoprep.prep.config）のテスト。

- コードの既定値（dataclass の既定 = 設定ファイルに書かない項目の値）が想定どおりであること。
- リポジトリの config/rules.toml は**値を固定しない**（config/postprocess.toml と同じ考え方、tests/test_postprocess_pipeline.py
  test_default_config_file_loads）。読めて検証を通ること・項目間の整合性だけを見る。運用の値を変えてもテストを直さなくてよい。
- 旧形式の本数キーはエラーになること。
"""
import os
from dataclasses import replace

import pytest

from sla_autoprep.prep.config import Band, Display, Rules, SupportCfg, load_rules, read_ini
from tests.conftest import ROOT

RULES_FILE = os.path.join(ROOT, "config", "rules.toml")


def test_rules_file_loads_and_is_consistent():
    """config/rules.toml: 読めて検証を通る（load_rules が各節の値を検証する）。値は見ず、項目間の整合性だけ。"""
    r = load_rules(RULES_FILE)
    assert os.path.exists(r.slicer.printer_ini) and os.path.exists(r.slicer.print_ini)
    s, pl = r.support, r.placement
    # 本数の帯: 最後は -1（以降すべて）、境界は増えていく、密度は正
    assert s.bands and s.bands[-1].max_age_layers == -1 and all(b.density_per_cm2 > 0 for b in s.bands)
    bounds = [b.max_age_layers for b in s.bands[:-1]]
    assert bounds == sorted(bounds) and len(set(bounds)) == len(bounds)
    # 先端の間隔は先端径以上で、通常の最小間隔より小さい（先端だけ詰める）
    assert s.head_front_diameter_mm <= s.tip_min_spacing_mm <= s.min_spacing_mm
    # 先端の球を使うなら食い込みは半径以下
    if s.tip_ball:
        assert 0 < s.tip_ball_depth_mm <= s.tip_ball_radius_mm
    # 被覆の半径は 0（無効）か最小間隔以上、研磨の段は研磨石の半径より大きい順
    assert s.coverage_radius_mm == 0 or s.coverage_radius_mm >= s.min_spacing_mm
    assert s.polish_prefer_radii_mm == sorted(s.polish_prefer_radii_mm, reverse=True)
    assert all(x > s.polish_ball_radius_mm for x in s.polish_prefer_radii_mm)
    # 露光率の分母: 基準どおりの面積を返す
    a = pl.exposure_areas(218.88, 122.88)
    assert a["basis_mm2"] == (a["placeable_mm2"] if pl.exposure_area_basis == "placeable" else a["display_mm2"])
    assert 0 < a["placeable_mm2"] <= a["display_mm2"]
    # ラフト層・切れ目の幅は後処理（config/postprocess.toml）と一致させる（test_postprocess_pipeline.py test_default_config_file_loads が照合する）
    assert r.verify.raft_layers >= 1 and r.verify.foot_layers >= 1


def test_code_defaults():
    """コードの既定値（設定ファイルに書かない項目の値）。例外: center_keepout.cut_width_mm（既定 0.5）と verify.raft_layers（既定 10）は
    運用の値（1.0 mm、3 層）より前の値のままなので、ここでは 1.0 mm を明示して面積を計算し、raft_layers は見ない。"""
    r = Rules()
    r.placement = replace(r.placement, center_keepout=replace(r.placement.center_keepout, cut_width_mm=1.0))
    assert r.placement.gap_mm == 1.0
    assert r.placement.margin_mm == 5.0
    assert r.placement.rotations_deg == [0]
    assert r.placement.max_exposure_pct == 40.0 and r.placement.exposure_tolerance_pct == 3.0 and r.placement.mode == "composite"
    assert r.placement.exposure_area_basis == "placeable"
    a = r.placement.exposure_areas(218.88, 122.88)          # 既定値: (218.88 − 10) × (122.88 − 10) − 7.0 × 208.88 ≈ 22,116 mm²（切れ目 1.0 mm）
    assert a["display_mm2"] == pytest.approx(26895.97, abs=0.01) and a["band_mm2"] == pytest.approx(7.0 * 208.88, abs=0.01)
    assert a["placeable_mm2"] == pytest.approx(208.88 * 112.88 - 7.0 * 208.88, abs=0.01) and a["placeable_mm2"] == pytest.approx(22116.2, abs=1.0)
    assert a["basis_mm2"] == a["placeable_mm2"]
    k = r.placement.center_keepout
    assert k.enabled and k.axis == "x" and k.cut_width_mm == 1.0 and k.clearance_mm == 3.0   # 切れ目 0.5 → 1.0 mm
    assert k.half_cut_mm == 0.5 and k.half_keepout_mm == 3.5 and k.center_mm(218.88, 122.88) == pytest.approx(61.44)
    # 本数ルールの帯（コードの既定）: 出現から 10 層は 120、20 層は 100、以降 60 本/cm²
    assert [(b.max_age_layers, b.density_per_cm2) for b in r.support.bands] == [(10, 120.0), (20, 100.0), (-1, 60.0)]
    assert [r.support.density_for_age(a) for a in (0, 2, 9, 10, 19, 20, 500)] == [120.0, 120.0, 120.0, 100.0, 100.0, 60.0, 60.0]   # 最初の帯 5 層
    assert r.support.min_points_per_island == 2
    assert (r.support.tip_min_spacing_mm, r.support.tip_layers) == (0.6, 10)
    assert [r.support.spacing_for(True, a) for a in (0, 9, 10)] == [0.6, 0.6, 0.9] and r.support.spacing_for(False, 0) == 0.9   # 先端 10 層
    assert r.support.critical_angle_deg == 40.0 and r.support.angle_levels_deg == [40.0, 0.0]
    assert r.support.edge_margin_mm == 0.5
    assert r.support.head_front_diameter_mm == 0.20 and r.support.head_radius_mm == 0.10       # 先端の球は部品側（tip_ball）、PrusaSlicer の先端径 0.20
    assert r.support.tip_ball and r.support.tip_ball_diameter_mm == 0.6 and r.support.tip_ball_depth_mm == 0.3 and r.support.head_penetration_mm == 0.462
    assert r.support.elevation_mm == 5.0
    assert r.support.pillar_diameter_mm == 1.8 and r.support.head_width_mm == 2.0
    assert r.support.base_diameter_mm == 4.0 and r.support.small_pillar_diameter_percent == 50.0
    assert r.support.pillar_widening_factor == 0.5
    # Erode の補正: 上は Erode 1 px 用。--erode N で径 (N − 1) × 0.055 mm 太らせる
    assert r.support.erode_base_px == 1 and r.support.erode_grow_mm_per_px == 0.055 and r.support.erode_px is None
    # 最小間隔は先端径以上、先端の間隔は先端径と同じ 0.6
    assert r.support.head_front_diameter_mm <= r.support.tip_min_spacing_mm < r.support.min_spacing_mm
    assert r.verify.max_retries == 5 and r.verify.retry_max_layers_up == 20       # 置き直し 5 回、上の層へ最大 20 層
    assert r.verify.foot_layers == 10
    assert r.verify.floating_min_mm3 == 0.05     # 地面の検査で数えない小さい塊（仮）
    assert r.support.plan_margin_pct == 0
    assert r.support.split_min_area_mm2 == 0.1 and r.placement.grid_nest      # 仮
    with pytest.raises(ValueError, match="split_min_area_mm2"):
        SupportCfg(split_min_area_mm2=-0.1)
    # バレル研磨の研磨石（R 1.5 mm。余裕 0.05 mm は仮）。0 で無効、負はエラー
    assert r.support.polish_ball_radius_mm == 1.5 and r.support.polish_margin_mm == 0.05
    assert SupportCfg().polish_ball_radius_mm == 1.5 and SupportCfg(polish_ball_radius_mm=0.0).polish_ball_radius_mm == 0.0
    with pytest.raises(ValueError, match="polish_ball_radius_mm"):
        SupportCfg(polish_ball_radius_mm=-1.0)
    with pytest.raises(ValueError, match="polish_margin_mm"):
        SupportCfg(polish_margin_mm=-0.01)
    assert r.composite.workers == 4                 # 仮: 同時に持つ全層画像（59 MB/層）の枚数の上限


def test_polish_prefer_radii_defaults_and_validation(tmp_path):
    """研磨石の当たりやすさの段（区切り 10 / 5 / 3.5 / 2.5 も）: コードの既定、大きい順で
    すべて polish_ball_radius_mm より大きい。空なら段なし。"""
    assert SupportCfg().polish_prefer_radii_mm == [10.0, 5.0, 3.5, 2.5]
    assert SupportCfg().polish_tier_count == 5 and SupportCfg(polish_prefer_radii_mm=[]).polish_tier_count == 0
    assert SupportCfg(polish_prefer_radii_mm=[4]).polish_prefer_radii_mm == [4.0]
    assert SupportCfg(polish_ball_radius_mm=0.0, polish_prefer_radii_mm=[3.0, 1.0]).polish_tier_count == 3   # R 1.5 の判定なしで段だけ
    for bad in ([2.5, 3.5], [5.0, 5.0], [5.0, 1.5], [1.0], [5.0, 3.5, 0.0]):
        with pytest.raises(ValueError, match="polish_prefer_radii_mm"):
            SupportCfg(polish_prefer_radii_mm=bad)
    with pytest.raises(ValueError, match="polish_prefer_radii_mm"):
        SupportCfg(polish_prefer_radii_mm=5.0)
    p = tmp_path / "rules.toml"
    p.write_text("[support]\npolish_prefer_radii_mm = []\n", encoding="utf8")
    assert load_rules(p).support.polish_prefer_radii_mm == []
    p.write_text("[support]\npolish_prefer_radii_mm = [3, 4]\n", encoding="utf8")
    with pytest.raises(ValueError, match="大きい順"):
        load_rules(p)
    # for_erode（replace）でも値は引き継ぐ
    assert SupportCfg().for_erode(2).polish_prefer_radii_mm == [10.0, 5.0, 3.5, 2.5]


def test_composite_workers_must_be_positive(tmp_path):
    p = tmp_path / "rules.toml"
    p.write_text("[composite]\nworkers = 0\n", encoding="utf8")
    with pytest.raises(ValueError, match="composite.workers"):
        load_rules(p)
    p.write_text("[composite]\nworkers = 2\n", encoding="utf8")
    assert load_rules(p).composite.workers == 2


def test_display_is_non_square():
    r = load_rules(RULES_FILE)
    d = Display.from_ini(read_ini(r.slicer.printer_ini))
    assert (d.pixels_x, d.pixels_y) == (11520, 5120)
    assert abs(d.px_x_mm - 0.019) < 1e-9 and abs(d.px_y_mm - 0.024) < 1e-9
    assert d.mirror_x and not d.mirror_y


def test_old_support_keys_are_rejected(tmp_path):
    p = tmp_path / "rules.toml"
    p.write_text("[support]\ndensity_near = 60\ndensity_far = 45\nband_layers = 10\n", encoding="utf8")
    with pytest.raises(ValueError, match="旧形式の項目 density_near.*bands"):
        load_rules(p)
    p.write_text("[support]\nround_leftover = 0.5\n", encoding="utf8")
    with pytest.raises(ValueError, match="round_leftover"):
        load_rules(p)


def test_bands_validation(tmp_path):
    p = tmp_path / "rules.toml"
    p.write_text("[support]\n[[support.bands]]\nmax_age_layers = 5\ndensity_per_cm2 = 70\n", encoding="utf8")
    with pytest.raises(ValueError, match="max_age_layers = -1"):
        load_rules(p)
    p.write_text("[support]\n[[support.bands]]\nmax_age_layers = 5\ndensity_per_cm2 = 70\n"
                 "[[support.bands]]\nmax_age_layers = 3\ndensity_per_cm2 = 50\n[[support.bands]]\nmax_age_layers = -1\ndensity_per_cm2 = 40\n",
                 encoding="utf8")
    with pytest.raises(ValueError, match="前の帯より大きい"):
        load_rules(p)
    p.write_text("[support]\n[[support.bands]]\nmax_age_layers = -1\ndensity_per_cm2 = 40\n", encoding="utf8")
    r = load_rules(p)
    assert r.support.bands == [Band(-1, 40.0)] and r.support.density_for_age(0) == 40.0
    # 帯を省略すると既定の 3 帯
    assert SupportCfg().bands == [Band(10, 120.0), Band(20, 100.0), Band(-1, 60.0)]
    with pytest.raises(ValueError, match="tip_min_spacing_mm"):
        SupportCfg(tip_min_spacing_mm=0.0)
    assert SupportCfg(tip_min_spacing_mm=1.0).spacing_for(True, 0) == 0.9          # min_spacing_mm を超えない
    assert SupportCfg(critical_angle_deg=0.0).angle_levels_deg == [0.0]
    assert SupportCfg(relax_angles_deg=[20, 0]).angle_levels_deg == [40.0, 20.0, 0.0]


def test_center_keepout_validation(tmp_path):
    p = tmp_path / "rules.toml"
    p.write_text('[placement.center_keepout]\nenabled = true\naxis = "z"\n', encoding="utf8")
    with pytest.raises(ValueError, match="axis"):
        load_rules(p)
    p.write_text('[placement.center_keepout]\nenabled = false\n', encoding="utf8")
    assert not load_rules(p).placement.center_keepout.enabled


def test_support_slice_disables_pad():
    from sla_autoprep.prep.config import SupportCfg
    from sla_autoprep.prep.slicer import support_args
    a = support_args(SupportCfg())
    assert "--pad-enable=0" in a and "--supports-enable=1" in a and a[a.index("--support-object-elevation") + 1] == "5"
    # 土台と細い柱もコマンドラインで渡す（print.ini には書かない）
    assert a[a.index("--branchingsupport-base-diameter") + 1] == "4"
    assert a[a.index("--branchingsupport-small-pillar-diameter-percent") + 1] == "50%"
    assert a[a.index("--material-ow-branchingsupport-small-pillar-diameter-percent") + 1] == "50%"


def test_for_erode_grows_supports():
    """--erode N: 径を (N − erode_base_px) × erode_grow_mm_per_px 太らせ、球・小球・大球の中心は据え置く。"""
    from sla_autoprep.prep.config import SupportCfg
    from sla_autoprep.prep.slicer import support_args
    base = SupportCfg()
    same = base.for_erode(1)
    assert same.erode_px == 1 and same.erode_grow_mm == 0.0
    assert (same.tip_ball_diameter_mm, same.head_front_diameter_mm, same.head_penetration_mm, same.head_width_mm, same.pillar_diameter_mm) == (0.6, 0.2, 0.462, 2.0, 1.8)
    s = base.for_erode(2)        # 型で確かめた値（Erode 後の太さが Erode 1 px のときとほぼ同じ）
    assert s.erode_px == 2 and s.erode_grow_mm == pytest.approx(0.055)
    assert (s.tip_ball_diameter_mm, s.tip_ball_depth_mm, s.head_front_diameter_mm, s.head_penetration_mm) == (0.655, 0.3275, 0.255, 0.517)
    assert (s.head_width_mm, s.pillar_diameter_mm, s.base_diameter_mm, s.small_pillar_diameter_percent) == (1.945, 1.855, 4.055, 51.482)
    # 中心は据え置き: 球の中心（表面から r − depth）、小球の中心（球の中心から depth_tip = pen − r + front/2）、大球の中心（小球の中心 + front/2 + width + pillar/2）
    for a, b in ((base, s),):
        assert b.tip_ball_radius_mm - b.tip_ball_depth_mm == pytest.approx(a.tip_ball_radius_mm - a.tip_ball_depth_mm)
        pin = lambda c: c.head_penetration_mm - c.tip_ball_radius_mm - c.head_radius_mm
        assert pin(b) == pytest.approx(pin(a))
        back = lambda c: c.head_radius_mm + c.head_width_mm + c.pillar_diameter_mm / 2
        assert back(b) == pytest.approx(back(a))
    assert s.pillar_diameter_mm * s.small_pillar_diameter_percent / 100 == pytest.approx(0.9 + 0.055, abs=1e-4)   # 細い柱 0.9 → 0.955
    a = support_args(s)
    assert a[a.index("--material-ow-branchingsupport-head-front-diameter") + 1] == "0.255" and a[a.index("--branchingsupport-base-diameter") + 1] == "4.055"
    assert a[a.index("--material-ow-branchingsupport-small-pillar-diameter-percent") + 1] == "51.482%"
    # 球なしなら先端の食い込みは小球が太ったぶん（+g/2）だけ
    assert SupportCfg(tip_ball=False).for_erode(2).head_penetration_mm == pytest.approx(0.462 + 0.0275)
    with pytest.raises(ValueError, match="1 回だけ"):
        s.for_erode(3)
    with pytest.raises(ValueError, match="0 以上"):
        base.for_erode(-1)


def test_erode_px_is_not_a_config_key(tmp_path):
    p = tmp_path / "r.toml"
    p.write_text("[support]\nerode_px = 2\n", encoding="utf8")
    with pytest.raises(ValueError, match="erode_px"):
        load_rules(p)
    p.write_text("[support]\nerode_grow_mm_per_px = -0.1\n", encoding="utf8")
    with pytest.raises(ValueError, match="erode_grow_mm_per_px"):
        load_rules(p)


def test_check_settings_accepts_percent_strings():
    """SL1 の small_pillar_diameter_percent は "51.482%" の形で入る。"""
    from sla_autoprep.prep.config import SupportCfg
    from sla_autoprep.prep.verify import _check_settings
    s = SupportCfg().for_erode(2)
    got = {"support_tree_type": "branching", "support_object_elevation": "5", "branchingsupport_object_elevation": "5",
           "material_ow_branchingsupport_head_front_diameter": "0.255", "material_ow_branchingsupport_head_penetration": "0.517",
           "material_ow_branchingsupport_head_width": "1.945", "material_ow_branchingsupport_pillar_diameter": "1.855",
           "branchingsupport_base_diameter": "4.055", "material_ow_branchingsupport_small_pillar_diameter_percent": "51.482%",
           "branchingsupport_pillar_widening_factor": "0.5", "pad_enable": "0"}
    assert _check_settings(got, s) == {}
    got["material_ow_branchingsupport_small_pillar_diameter_percent"] = "50%"
    assert set(_check_settings(got, s)) == {"material_ow_branchingsupport_small_pillar_diameter_percent"}


def test_support_body_gap_and_type_mix_defaults():
    # サポートと他のコピーの本体の間隔 0.75 mm、種類の均等分散は有効。外形に入れる層の範囲と升目は仮
    from sla_autoprep.prep.config import PlacementCfg
    c = PlacementCfg()
    assert c.support_body_gap_mm == 0.75 and c.support_outline_below_mm == 0.75
    assert c.cvt_mix_types and c.cvt_mix_cells == [4, 2] and c.cvt_mix_step == 0.01
    with pytest.raises(ValueError):
        PlacementCfg(support_body_gap_mm=-0.1)
    with pytest.raises(ValueError):
        PlacementCfg(cvt_mix_cells=[0, 2])
    with pytest.raises(ValueError):
        PlacementCfg(cvt_mix_step=0)


def test_contact_spread_defaults_and_validation():
    # 接触組: 天面が最大 − 0.5 mm 以内の部品を散らす。丸めの単位と点の間隔は仮
    from sla_autoprep.prep.config import PlacementCfg
    c = PlacementCfg()
    assert c.contact_spread is True and c.contact_tol_mm == 0.5
    assert c.contact_spread_step_mm == 0.5 and c.contact_point_spacing_mm == 2.0
    assert PlacementCfg(contact_tol_mm=0.0).contact_tol_mm == 0.0
    for bad in (dict(contact_tol_mm=-0.1), dict(contact_spread_step_mm=0.0), dict(contact_point_spacing_mm=0.0), dict(contact_point_spacing_mm=-1.0)):
        with pytest.raises(ValueError, match="contact_"):
            PlacementCfg(**bad)


def test_cvt_settle_defaults_and_validation():
    # cvt の仕上げ（仮）: 収束せず厳密判定も通らないとき、歩幅を減らして 30 回反復し、押し戻しだけを 200 回まで。0 で仕上げなし
    from sla_autoprep.prep.config import PlacementCfg
    c = PlacementCfg()
    assert c.cvt_settle_iterations == 30 and c.cvt_settle_push_passes == 200
    assert PlacementCfg(cvt_settle_iterations=0).cvt_settle_iterations == 0
    for bad in (dict(cvt_settle_iterations=-1), dict(cvt_settle_push_passes=0)):
        with pytest.raises(ValueError, match="cvt_settle"):
            PlacementCfg(**bad)


def test_cvt_workers_default_and_validation():
    # cvt を同時に計算するプレートの数の上限: 0 = CPU の数（os.cpu_count()）。結果には影響しない
    from sla_autoprep.prep.config import PlacementCfg
    c = PlacementCfg()
    assert c.cvt_workers == 0 and c.cvt_parallel_plates() == (os.cpu_count() or 1)
    assert PlacementCfg(cvt_workers=3).cvt_parallel_plates() == 3
    with pytest.raises(ValueError, match="cvt_workers"):
        PlacementCfg(cvt_workers=-1)


def test_coverage_radius_default_and_validation(tmp_path):
    """被覆（R = 2.0 mm）: コードの既定。0 で無効、0 < R < min_spacing_mm は設定エラー。"""
    assert SupportCfg().coverage_radius_mm == 2.0
    assert SupportCfg(coverage_radius_mm=0.0).coverage_radius_mm == 0.0
    with pytest.raises(ValueError, match="coverage_radius_mm"):
        SupportCfg(coverage_radius_mm=0.5)
