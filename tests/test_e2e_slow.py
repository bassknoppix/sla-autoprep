"""ダミー部品の end-to-end 回帰（PrusaSlicer 2.9.6 ＋ UVtools 7.0.1 を実際に呼ぶ。約 3〜4 分）。

固定値はコンテナ（PrusaSlicer-2.9.6+flathub.org、UVtools 7.0.1、Saturn 4 プロファイル）で
`python -m sla_autoprep run --out out/job samples/block.stl:2 samples/knob.stl:3 samples/bracket_tilt.stl:2 samples/ring.stl:3` を通した結果
（sla_autoprep/prep/README.md 5 節）。
PrusaSlicer の版や printer.ini / print.ini を変えると変わる。prep の設定は tests/data/rules_regression.toml に固定してあるので
config/rules.toml の値を変えても変わらない。後処理の期待値は config/postprocess.toml から導出する。
計画本数・配置（スライスなし）の回帰は tests/test_regression_dummy.py。
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from sla_autoprep import __main__ as cli
from sla_autoprep.postprocess import gcode as gc_mod
from tests.conftest import ROOT

SAMPLES = Path(ROOT) / "samples"
# prep の設定は config/rules.toml ではなく回帰専用に固定したもの（密度帯 120 / 100 / 60。tests/test_regression_dummy.py と同じ）。
# 後処理は config/postprocess.toml のまま（期待値は設定から導出する。_expected_exposure）
RULES = Path(ROOT) / "tests" / "data" / "rules_regression.toml"
PARTS = [("block", 2), ("knob", 3), ("bracket_tilt", 2), ("ring", 3)]
# 部品 1 個あたり（累積。block は出現層の 120 本/cm² × 6 cm²）。被覆（R 2.0 mm）で knob +37（フランジ下面の柱寄り）、bracket_tilt +139（斜面の下面。被覆なしは 270 / 194）
PLANNED = {"block": 720, "knob": 135 + 135 + 37, "bracket_tilt": 333, "ring": 300}

pytestmark = pytest.mark.slow


def _tools_available() -> bool:
    return bool(shutil.which(os.environ.get("PRUSA_SLICER", "prusa-slicer")) and shutil.which(os.environ.get("UVTOOLS_CMD", "UVtoolsCmd")))


def _skip_unless_ready():
    if not _tools_available():
        pytest.skip("PrusaSlicer / UVtoolsCmd が無い（docker/run.sh python -m pytest で回す）")
    if not all((SAMPLES / f"{n}.stl").exists() for n, _ in PARTS):
        pytest.skip("samples/ にダミー部品の STL が無い（samples/make_samples.py で作る）")


def _klipper_layers(zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        assert ".klipper" in names and any(n.endswith(".gcode") for n in names)
        return sum(1 for n in names if n[:-4].isdigit() and n.endswith(".png"))


def _lift_profile(zip_path: Path) -> dict[tuple[float, float, float], list[int]]:
    """出力 zip の gcode を全層走査し、(リフト高さ, 上昇 F, 下降 F) → 層番号の一覧。"""
    from sla_autoprep.postprocess import gcode as gc
    with zipfile.ZipFile(zip_path) as z:
        doc = gc.parse_gcode(z.read([n for n in z.namelist() if n.endswith(".gcode")][0]))
    out: dict[tuple[float, float, float], list[int]] = {}
    for layer in doc.layers:
        v = gc.lift_values(layer)
        out.setdefault((float(v.height_mm), float(v.lift_f), float(v.retract_f)), []).append(layer.index)
    return out


def _gcode_doc(zip_path: Path) -> "gc_mod.GCodeDoc":
    with zipfile.ZipFile(zip_path) as z:
        return gc_mod.parse_gcode(z.read([n for n in z.namelist() if n.endswith(".gcode")][0]))


def _expected_exposure(out_doc: "gc_mod.GCodeDoc") -> dict:
    """リポジトリの config/postprocess.toml（[exposure] / [thermal]）から、層ごとの露光・M1400 の分割数・ヘッダの値を導出する。
    露光の値は固定値で書かない（設定を変えるたびにこのテストを直さなくてよいように）。
    露光の計画に入らない層は後処理で変わらないので、出力の値をそのまま使う。"""
    from sla_autoprep.postprocess.config import load_config
    cfg = load_config(Path(ROOT) / "config" / "postprocess.toml")
    out = [gc_mod.layer_values(l.lines).exposure_ms for l in out_doc.layers]     # 分割後は M1400 の P の合計 = 露光
    n = len(out)
    plan = gc_mod.plan_exposures(cfg.exposure, n) if cfg.exposure.enabled else {}
    exps = [plan.get(i, out[i]) for i in range(n)]
    max_ms = int(cfg.thermal.max_exposure_s * 1000)
    segs = [len(gc_mod.split_exposure_time(e, max_ms)) if cfg.thermal.enabled else 1 for e in exps]
    bottom = next((i for i in range(1, n) if abs(exps[i] - exps[0]) > 10), 0)           # UVtools の規則（gcode.update_header）
    normal = next((e for e in reversed(exps[bottom:]) if e > 0), None)
    return {"cfg": cfg, "exposures": exps, "segments": segs, "split_lines": sum(k > 1 for k in segs),
            "cooling_ms": sum((k - 1) * int(cfg.thermal.cooling_s * 1000) for k in segs),
            "BottomLayerCount": str(bottom), "ExposureTime": gc_mod.fmt_seconds(normal),
            "BottomExposureTime": gc_mod.fmt_seconds(normal if bottom == 0 else next(e for e in exps if e > 0))}


def test_dummy_parts_end_to_end(tmp_path: Path):
    _skip_unless_ready()
    out = tmp_path / "out"
    rc = cli.main(["run", "--out", str(out / "job"), "--rules", str(RULES)] + [f"{SAMPLES / n}.stl:{c}" for n, c in PARTS])
    assert rc == 0
    summ = json.loads((out / "job_summary.json").read_text(encoding="utf8"))
    assert summ["ok"] is True and len(summ["plates"]) == 1 and summ["plates"][0]["ok"] is True
    assert summ["versions"]["uvtools"] == "7.0.1" and "2.9.6" in summ["versions"]["prusa_slicer"]
    zip_path = out / "job_p1.zip"
    assert zip_path.is_file() and zip_path.stat().st_size > 40_000_000     # 先端の球・先端径 0.35 で 49.6 MB（0.20 でも同程度の見込み。球なし・先端径 0.6 では 51.1 MB）
    rep = json.loads((out / "job_p1_report.json").read_text(encoding="utf8"))
    v = rep["prep"]["verification"]
    m = v["measurement"]
    # 本数（120/80/60・最低 2 本・先端 0.6）：型（種類ごとに 1 個）で検査し、全コピー同一。計画 3538 本、型の立った本数 × コピー数 = 3538、
    # 合成したプレートの接触の実測も 3538。型の試行: 先端の球では 4 種とも 1 回で全立ち（球なし・先端径 0.6 では knob 6 → 0 の 2 回）
    # 100/80/45・最低 1 本では 2851 / 2851、旧方式（60/45 本/cm²）では 2026）
    # 被覆で 3538 → 3927。型はどれも 1 回で全立ち
    assert v["planned_total"] == sum(PLANNED[n] * c for n, c in PARTS) == 3927
    assert v["stood_total"] == 3927 and m["contacts"] == 3927 and v["unmatched_contacts"] == 0
    assert sum(v["failed_points"].values()) == 0 and not v.get("unplaceable_points")
    tpls = rep["prep"]["templates"]
    assert set(tpls) == {n for n, _ in PARTS} and all(t["ok"] for t in tpls.values())
    assert {n: (t["planned"], t["copies"], t["verification"]["stood_total"]) for n, t in tpls.items()} == {n: (PLANNED[n], c, PLANNED[n]) for n, c in PARTS}
    assert [a["failed_points"] for a in tpls["knob"]["attempts"]] == [0] and len(tpls["block"]["attempts"]) == 1
    # 先端の球: 球の突き出し分（平面 0.3、bracket_tilt 0.290）を引いた浮かせ高さ（＋0.0005）を PrusaSlicer に渡し、部品の最下面は 5.00 のまま
    assert {n: t["tip_ball"]["protrusion_mm"] for n, t in tpls.items()} == {"block": 0.3, "knob": 0.3, "bracket_tilt": pytest.approx(0.2898, abs=1e-3), "ring": 0.3}
    assert all(t["tip_ball"]["elevation_for_slicer_mm"] == pytest.approx(5.0 - t["tip_ball"]["protrusion_mm"] + 0.0005, abs=1e-3) for t in tpls.values())
    assert {n: t["verification"]["measurement"]["layers_with"] for n, t in tpls.items()} == {"block": 300, "knob": 460, "bracket_tilt": 526, "ring": 260}
    assert all(t["verification"]["measurement"]["elevation_measured_mm"] == pytest.approx(5.0, abs=0.01) for t in tpls.values())
    assert {p["part"].split("/")[-1]: p["planned_total"] for p in rep["prep"]["parts"]} == {f"{n}.stl": PLANNED[n] for n, _ in PARTS}
    assert {p["part"].split("/")[-1]: (p["required_peak"], p["required_peak_layer"], p["fallback_points"], p["angle_relaxed_points"], p["tip_points"], p["shortfall_max"])
            for p in rep["prep"]["parts"]} == {"block.stl": (720, 0, 0, 0, 720, 0), "knob.stl": (270, 280, 36, 0, 135, 0),   # knob の縁 36: 研磨の段
                                               "bracket_tilt.stl": (194, 81, 88, 4, 49, 1), "ring.stl": (300, 0, 0, 0, 300, 0)}   # bracket_tilt の縁 84 → 88: 被覆
    assert {p["part"].split("/")[-1]: p["coverage_points"] for p in rep["prep"]["parts"]} == {"block.stl": 0, "knob.stl": 37, "bracket_tilt.stl": 154, "ring.stl": 0}
    assert all(o["template"] == f"{o['part']}#型" and o["islands"] == [] for o in v["objects"])      # プレートでは本数を再実施しない
    knob = tpls["knob"]["verification"]["objects"][0]["islands"][0]
    assert (knob["required_max"], knob["required_max_layer"], knob["planned"], knob["stood"]) == (270, 280, 307, 307)
    assert [c["required"] for c in knob["checkpoints"]] == [135, 135, 113]      # 出現層 120 × 1.124、10 層目 100 × 1.124（帯 10 層 120 / 20 層 100）
    # 間隔・余白・層数・空の層
    # 露光面積上限 40 %: 見積もり 2933 mm² = 10.9 %（層 137）で上限に当たらず、間隔を 15.25 mm に広げて散らす。
    # 判定はモデルのみ（サポートなしスライス、ラフト層を除く）: 2933 mm² = 13.2 %（分母 = 配置できる面積。サポートあり側の層 237 = 浮かせ 100 層 + 137）で見積もりと一致。
    # 参考のサポート込みは層 1（足）で 4020 mm² = 14.9 %（パッドありでは層 2 で 6117 mm² = 22.7 % だった）
    # 複数種類: layout = auto → 均等分散（cvt）＋釣り合い（入れ替え 2 回。初期格子で種類を交互に入れ、主項は種類ごとの重心のずれ。10 個は升目 1×1）。
    # 上下に 5 個ずつ、最近接の本体間隔 11.91〜14.25 mm（計画、画素格子に丸めた後）、
    # 重心のずれ 6.23 → 0.34 mm、4 区画の比 2.01 → 1.37
    pl = rep["prep"]["plate"]
    assert pl["mode"] == "composite" and pl["exposure"]["grid"]["method"] == "cvt" and pl["layout_method"] == "cvt"
    assert pl["gap_mm"] == pytest.approx(11.912, abs=0.01) and pl["exposure"]["max_count"] == 10 and pl["exposure"]["placed"] == 10
    assert pl["planned_min_keepout_mm"] == pytest.approx(12.707, abs=0.01)   # 切れ目 1.0 mm（0.5 mm では 12.957）
    assert pl["layout_eval"]["nearest_gap_mm"]["min"] == pytest.approx(11.912, abs=0.01) and pl["layout_eval"]["quadrant_ratio"] == pytest.approx(1.635, abs=0.01)
    assert pl["layout_eval"]["type_mix"]["cells"] == [1, 1] and len(pl["layout_eval"]["by_type"]) == 4
    # 接触組: 天面が最大 − 0.5 mm 以内 = bracket_tilt（高さ 21.30 mm）2 個。目的関数の先頭に置いても選ばれる入れ替えは同じで配置は変わらない
    ct = pl["layout_eval"]["contact"]
    assert ct["enabled"] and ct["objective"] and ct["count"] == 2 and ct["height_max_mm"] == pytest.approx(21.303, abs=1e-3)
    assert ct["spread_mm"] == pytest.approx(101.77, abs=0.05) and pl["exposure"]["grid"]["balance"]["objective"].startswith("辞書式: 主 = 接触の散らばり")
    assert rep["prep"]["placement_rule"]["contact_spread"] is True and rep["prep"]["placement_rule"]["contact_tol_mm"] == 0.5
    assert pl["planned_min_support_body_gap_mm"] >= 0.75 and pl["layout_eval"]["nearest_support_body_gap_mm"] >= 0.75      # 型の投影（サポート込み）と他の本体 ≥ 0.75 mm
    assert pl["exposure"]["grid"]["balance"]["swaps"] == 2 and pl["exposure"]["grid"]["balance"]["before"]["quadrant_ratio"] == pytest.approx(1.235, abs=0.01)
    assert pl["exposure"]["estimate_pct"] == pytest.approx(13.26, abs=0.05)       # 分母 = 配置できる面積 22116 mm²（切れ目 1.0 mm。印刷領域全体なら 10.9 %）
    assert pl["exposure"]["areas"]["basis"] == "placeable" and pl["exposure"]["areas"]["basis_mm2"] == pytest.approx(22116, abs=1)
    assert m["min_body_gap_mm"] == pytest.approx(11.93, abs=0.05) and m["min_margin_mm"] == pytest.approx(11.89, abs=0.05)
    cc = rep["prep"]["verification"]["copy_clearance"]
    assert cc and cc["violations"] == [] and cc["gap_mm"] == 0.75
    assert cc["pairs_checked"] == 0 and cc["min_mm"] is None        # 11.9 mm 以上離れていて、ルール + 1 mm 以内に近づく組が無い
    assert m["exposure_model_max_pct"] == pytest.approx(13.26, abs=0.1) and m["exposure_model_max_layer"] == 237
    assert m["exposure_basis_mm2"] == pytest.approx(22116, abs=1)
    assert m["exposure_model_max_mm2"] == pytest.approx(2933, abs=10)
    # 参考（サポート込み）も同じ分母。先端の球（先端径 0.35）で 18.0 → 17.3。研磨の段で knob の点がフランジ下面の外周へ移り、木の足が変わって
    # 17.3 → 17.98 %（3844 → 3976 mm²、層 1。区切り 5 / 3.5 / 2.5 での値で、確定した 10 / 5 / 3.5 / 2.5 でも下の許容差に入る）。
    # 段なし（polish_prefer_radii_mm = []）では従来の値のまま（17.3 ± 0.3 / 3844 ± 80 を通ることを確認）
    # 被覆で点が増え、足が増えて 17.98 → 18.61 %（3976 → 4115 mm²）
    assert m["exposure_max_pct"] == pytest.approx(18.61, abs=0.3) and m["exposure_max_layer"] in (1, 2)
    assert m["exposure_max_mm2"] == pytest.approx(4115, abs=80)
    # パッド無し: SL1 の pad_enable = 0、サポートの木 10 本すべてに層 0〜9 の足、張り出し 1.87 mm
    assert m["settings"]["pad_enable"] == "0" and m["feet"]["trees"] == m["feet"]["trees_with_foot"] >= 10   # 全部の木に足がある。木は 2D 投影の連結成分なので部品より多いことがある（帯 10/20 層・normal 付けで 12）。    # cvt では離れているので 10 本（行の均等割りでは隣の足が投影でつながり 3 本だった）
    assert m["settings"]["material_ow_branchingsupport_head_front_diameter"] == "0.2" and m["settings"]["support_object_elevation"] == "4.7005"   # 合成 SL1 の設定は最初の型（block）のもの
    assert m["support_overhang_mm"] == pytest.approx(2.11, abs=0.1)   # 被覆で 1.73 → 2.11。normal 付け・帯 10 層 120 / 20 層 100。bottom 付けでは 1.84
    assert all(t["verification"]["measurement"]["feet"]["foot_layers"] == 10 and t["verification"]["measurement"]["feet"]["trees"] == t["verification"]["measurement"]["feet"]["trees_with_foot"] >= 1 for t in tpls.values())   # 型ごとに全部の木に足がある（木が 2 本に分かれる型もある）
    # 中央帯（1 層目の切れ目）: 帯の上下に 5 個ずつ（cvt）。判定はラフトより上の層の投影: 帯まで 15.72 mm（切れ目 1.0 mm。0.5 mm では 15.97）、帯内 0 px。
    # ラフト層（0〜2）の足は帯まで 16.08 mm（0.5 mm では 16.33）、帯内 0 px（掛かっても許容）
    assert m["keepout"]["center_mm"] == pytest.approx(61.44) and m["keepout_pixels"] == 0
    assert m["keepout_min_distance_mm"] == pytest.approx(13.64, abs=0.05) and m["keepout_first_layer"] == -1      # 被覆でサポートが広がった分を含む
    assert m["keepout_raft_pixels"] == 0 and m["keepout_raft_min_distance_mm"] == pytest.approx(14.09, abs=0.05) and m["raft_layers"] == 3
    assert sum(o["bounds"][3] <= 61.44 for o in pl["layout"]) == 5
    assert all("pixel_shift" in o for o in pl["layout"])                      # 座標は画素格子に丸めた後の値
    assert m["body_components"] == 10 and m["empty_layers"] == 0 and not m["first_layer_empty"]
    # パッド無しで 526 層（パッドありは 529）。実測の浮かせ高さは設定どおり 5.00 mm（5.15 はパッドの 3 層分だった）
    assert (m["layers_with"], m["layers_bodies"]) == (526, 426) and m["elevation_measured_mm"] == pytest.approx(5.0, abs=0.01)
    assert v["settings_ok"] is True
    # プレートは合成 1 回（置き直しは型で済んでいる）
    assert [a.get("composite") for a in rep["prep"]["attempts"]] == [True] and rep["prep"]["timing"]["compose_seconds"] > 0   # 最初の帯 5 層・先端 5 層
    # 後処理: 526 層（パッド無し）、層 0〜2 は無加工。露光・M1400 の分割・ヘッダは config/postprocess.toml から導出して比べる（
    # 固定値だった頃: 層 0〜2 = 120 s、層 3〜10 = 91.64 … 25.45 s、層 11 以降 16 s、分割 11 行（層 0 は 8 分割）、BottomLayerCount 3）
    ps = rep["postprocess"]
    assert ps["layer_count"] == 526 and ps["resolution"] == [11520, 5120]
    assert ps["image_layers_processed"] == 523 and ps["exposure_layers_set"] == 526 and ps["wait_layers_set"] == 526
    out_doc = _gcode_doc(zip_path)
    exp = _expected_exposure(out_doc)
    assert [gc_mod.layer_values(l.lines).exposure_ms for l in out_doc.layers] == exp["exposures"]                  # 全層の露光
    assert [len(gc_mod.find_exposure_lines(l.lines)) for l in out_doc.layers] == exp["segments"]                 # 全層の分割数
    assert ps["exposures_ms_first_layers"] == exp["exposures"][:24]
    assert ps["split_lines"] == exp["split_lines"] and ps["layer0_segments"] == exp["segments"][0]
    assert {k: ps["header_changed"][k] for k in ("BottomLayerCount", "BottomExposureTime", "ExposureTime")} == {
        k: exp[k] for k in ("BottomLayerCount", "BottomExposureTime", "ExposureTime")}
    assert _klipper_layers(zip_path) == 526
    assert ps["lift_layers_set"] == 526     # リフトの時間・M204 の行数・層ごとの値は下で config/postprocess.toml の [[lift.ranges]] から導出して比べる
    # 時間の増減 = 露光の増減 + 分割の冷却 + 待機の増減（後処理前の raw zip と設定から導出）＋ リフト ＋ 引き抜き
    # （固定値だった頃: 526 層・通常露光 16 s で 11754.36 + 912 + 5100 s）
    raw_doc = _gcode_doc(out / "work" / "job" / "job_p1_raw.zip")
    raw_vals = [gc_mod.layer_values(l.lines) for l in raw_doc.layers]
    cfg_pp = exp["cfg"]
    # 待機は [[lift.ranges]] の範囲ごと（書いた項目だけ置き換わる）
    lplan = gc_mod.plan_lifts(cfg_pp.lift, len(raw_vals), []) if cfg_pp.lift.enabled else {}
    # リフト（[[lift.ranges]] と後処理前の raw zip から導出。固定値だった頃: printer.ini の 15 / 8 mm F10 に対し層 1〜19 だけ 8 → 12 mm で
    # +48 s × 19 = 912 s、加速度 全層 S1 で M204 1 行、層ごとの値 15/12/8 mm F10。以前の設定変更で層 20 以降の下降 F150・加速度 25 にしてから固定値が合わなくなっていた）
    lift_ms, acc_lines, acc_cur, prof_exp = 0, 0, None, {}
    for i, rng in sorted(lplan.items()):
        r = gc_mod.lift_values(raw_doc.layers[i])
        old = gc_mod.lift_motor_ms(r.height_mm, r.lift_f, r.retract_f) if r.height_mm > 0 else Decimal(0)
        new = gc_mod.lift_motor_ms(Decimal(str(rng.height_mm)), Decimal(str(rng.lift_speed)), Decimal(str(rng.retract_speed)))
        lift_ms += int((new - old).to_integral_value(rounding=ROUND_HALF_UP))
        for a in (rng.lift_acceleration, rng.retract_acceleration):
            if a > 0 and Decimal(str(a)) != acc_cur:
                acc_lines, acc_cur = acc_lines + 1, Decimal(str(a))
        prof_exp.setdefault((float(rng.height_mm), float(rng.lift_speed), float(rng.retract_speed)), []).append(i)
    assert ps["lift_delta_s"] == pytest.approx(lift_ms / 1000, abs=1e-3) and ps["accel_lines"] == acc_lines
    wait_attr = {gc_mod.WAIT_AFTER_LIFT: "after_lift_ms", gc_mod.WAIT_BEFORE_CURE: "before_cure_ms", gc_mod.WAIT_AFTER_CURE: "after_cure_ms"}
    wait_delta_ms = sum(ms - getattr(raw_vals[i], wait_attr[label]) for i, rng in lplan.items() for label, ms in gc_mod.range_waits_ms(rng).items())
    exposure_delta_ms = sum(e - v.exposure_ms for e, v in zip(exp["exposures"], raw_vals))
    drain_ms = (ps.get("drain") or {}).get("total_ms", 0)
    assert ps["total_delta_s"] == pytest.approx((exposure_delta_ms + exp["cooling_ms"] + wait_delta_ms + drain_ms) / 1000 + ps["lift_delta_s"], abs=0.01)
    # 終了時の引き抜き（[drain]）: 最終層 Z 26.3（526 層 × 0.05）から 40 mm を 0.5 mm × 80 回、PRINT_END の直前
    dr = ps["drain"]
    assert (dr["start_z_mm"], dr["end_z_mm"], dr["steps"], dr["total_ms"]) == (pytest.approx(26.3), pytest.approx(66.3), 80, 5100000)
    assert not any("MachineZ" in w for w in ps.get("warnings", []))
    tail = out_doc.tail
    assert tail[tail.index(gc_mod.DRAIN_END) + 1] == "PRINT_END" and "G1 Z66.3 F1;Drain lift +40mm" in tail
    assert _lift_profile(zip_path) == prof_exp
    # 1 層目のベタ塗り（[first_layer_fill]: 全層の論理和の bbox + 5 mm（263 / 208 px）、切れ目 1.0 mm = 42 px を X 方向に）。矩形の幾何だけ検査
    fs = ps["first_layer_fill"]
    assert fs["layer"] == 0 and fs["pixel_mm"] == [0.019, 0.024] and fs["margin_px"] == [263, 208]
    assert fs["layers"] == 3 and fs["layer_range"] == [0, 2] and fs["thickness_mm"] == pytest.approx(0.15) and len(fs["added_pixels_per_layer"]) == 3  # ラフト 3 層 = 0.15 mm
    bx0, by0, bx1, by1 = fs["bbox_px"]
    assert fs["rect_px"] == [max(0, bx0 - 263), max(0, by0 - 208), min(11519, bx1 + 263), min(5119, by1 + 208)]
    assert fs["cut"]["axis"] == "x" and fs["cut"]["width_px"] == 42 and fs["cut"]["width_mm"] == pytest.approx(1.008)
    # 切れ目は表示領域の Y 中央 61.44 mm（5120 / 2 = 2560 px → 開始 2560 − 21 = 2539、行 2539〜2580 = 60.94〜61.94 mm）に固定。矩形と交わるときだけ入る
    assert fs["cut"]["position"] == "display_center" and (fs["cut"]["start_px"], fs["cut"]["end_px"]) == (2539, 2581)
    assert fs["cut"]["center_mm"] == pytest.approx(61.44) and abs(fs["cut"]["center_mm"] - 61.44) <= 0.5
    assert fs["cut"]["applied"] == (fs["rect_px"][1] <= 2580 and fs["rect_px"][3] >= 2539)
    assert fs["fill_pixels"] > 0 and all(0 < a <= fs["fill_pixels"] for a in fs["added_pixels_per_layer"])  # 層ごとの追加 ≤ 1 層の塗り領域
    assert fs["added_pixels"] == sum(fs["added_pixels_per_layer"]) and ps["seconds_fill"] > 0
    assert fs["cut"]["through_existing"] is True and len(fs["cut"]["removed_pixels_per_layer"]) == 3  # 切れ目は足ごと消す（ラフト 3 層）
    assert fs["cut"]["removed_pixels"] == sum(fs["cut"]["removed_pixels_per_layer"]) and (fs["cut"]["removed_pixels"] == 0 or fs["cut"]["applied"])
    # 中間ファイルとレポート
    work = out / "work" / "job"
    assert (work / "job_p1.sl1").is_file() and (work / "job_p1_bodies.sl1").is_file() and (work / "job_p1_raw.zip").is_file()
    assert (work / "job_p1_report.json").is_file() and (work / "job_p1.3mf").is_file()
    md = (out / "job_p1_report.md").read_text(encoding="utf8")
    assert "**OK**" in md and "UVtools: 7.0.1" in md
    assert "型（部品 1 個）の本数検査 — 全コピー同一" in md and "| block | 2 | OK | 720 | 720 | 1 回（0） |" in md
    assert "接触組（天面が最大 − 0.5 mm 以内）: bracket_tilt（高さ 21.30 mm）2 個" in md


def test_japanese_names_end_to_end(tmp_path: Path):
    """日本語の STL 名・ジョブ名が STL → 3MF → SL1 → Klipper zip まで通る（コンテナは LC_ALL=C.UTF-8）。--clean も確認。"""
    _skip_unless_ready()
    d = tmp_path / "入力"
    d.mkdir()
    shutil.copy(SAMPLES / "block.stl", d / "ブロック.stl")
    (d / "試験ジョブ.toml").write_text('[job]\nname = "試験ジョブ"\n[[parts]]\nfile = "ブロック.stl"\ncount = 1\n', encoding="utf8")
    rc = cli.main(["run", "--job", str(d / "試験ジョブ.toml"), "--rules", str(RULES), "--clean"])
    assert rc == 0
    out = tmp_path / "out"  # 省略時の出力先は job.toml の 1 つ上の out/
    zip_path = out / "試験ジョブ_p1.zip"
    assert zip_path.is_file() and _klipper_layers(zip_path) == 300          # パッド無し（パッドありは 303）
    assert not (out / "work").exists()
    rep = json.loads((out / "試験ジョブ_p1_report.json").read_text(encoding="utf8"))
    v = rep["prep"]["verification"]
    assert v["planned_total"] == 720 and v["stood_total"] == 720 and v["measurement"]["contacts"] == 720
    assert rep["prep"]["plate"]["layout"][0]["name"] == "ブロック#1"
    assert rep["postprocess"]["layer_count"] == 300 and rep["postprocess"]["split_lines"] == _expected_exposure(_gcode_doc(zip_path))["split_lines"]
    assert rep["postprocess"]["lift_layers_set"] == 300     # リフトの時間は test_dummy_parts_end_to_end で設定から導出して比べる（--clean で raw zip が残らない）
    assert rep["postprocess"]["first_layer_fill"]["cut"]["width_px"] == 42 and rep["postprocess"]["first_layer_fill"]["added_pixels"] > 0
    assert rep["postprocess"]["first_layer_fill"]["cut"]["start_px"] == 2539
    assert rep["postprocess"]["first_layer_fill"]["layers"] == 3   # ラフト 3 層
