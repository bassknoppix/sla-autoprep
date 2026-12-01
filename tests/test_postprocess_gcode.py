"""sla_autoprep.postprocess.gcode のテスト（分割・傾斜・待機・リフト・M73・ヘッダ）。"""
from __future__ import annotations

import importlib.util
import os
import random
import re
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import pytest

from sla_autoprep.postprocess import gcode as gc
from sla_autoprep.postprocess.config import LIFT_WAIT_KEYS, ConfigError, ExposureCfg, LiftCfg, LiftRangeCfg, from_dict
from tests.conftest import ROOT

# 元実装（gcode_thermal_slicer.py）と参考 gcode（Chitubox の出力と、それを元実装で分割したもの）の置き場所。公開リポジトリには無い。
# 環境変数 SLA_SNIPET_DIR を設定したときだけ比較し、未設定なら skip する（既定の場所は持たない）。
# 参考 gcode のファイル名は環境変数 SLA_SNIPET_REF_GCODE / SLA_SNIPET_REF_SLICE_GCODE で変えられる（既定 reference.gcode / reference-slice.gcode）。
SNIPET = Path(os.environ["SLA_SNIPET_DIR"]) if os.environ.get("SLA_SNIPET_DIR") else None
ORIGINAL_SLICER = SNIPET / "gcode_thermal_slicer.py" if SNIPET else None
REF = SNIPET / (os.environ.get("SLA_SNIPET_REF_GCODE") or "reference.gcode") if SNIPET else None
REF_SLICE = SNIPET / (os.environ.get("SLA_SNIPET_REF_SLICE_GCODE") or "reference-slice.gcode") if SNIPET else None


def _skip_unless_snipet(*paths):
    """SLA_SNIPET_DIR が未設定、またはファイルが無ければ skip。"""
    if SNIPET is None:
        pytest.skip("SLA_SNIPET_DIR が未設定（元実装・参考 gcode との比較は行わない）")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        pytest.skip(f"元実装・参考 gcode が無い: {' / '.join(missing)}")


# 実機の印刷データ（UVtools の出力。層 0 = 15 mm、層 1 以降 = 8 mm、上昇・下降とも F10、CRLF、分割済み）。
# 公開リポジトリには含めていない。場所は環境変数 SLA_REFERENCE_PRINT_GCODE（既定 リポジトリ直下の reference_print.gcode）。無ければ skip。
REF_PRINT = Path(os.environ.get("SLA_REFERENCE_PRINT_GCODE") or Path(ROOT) / "reference_print.gcode")

# 参考 gcode（REF）の実測（Chitubox Transition Layers = 10、底 120 s × 1 層、通常 16 s）
REF_TRANSITION_MS = [110550, 101090, 91640, 82180, 72730, 63270, 53820, 44360, 34910, 25450]


def _load_original():
    _skip_unless_snipet(ORIGINAL_SLICER)
    spec = importlib.util.spec_from_file_location("gcode_thermal_slicer", ORIGINAL_SLICER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 分割
@pytest.mark.parametrize("total", [0, 1, 15999, 16000, 16001, 25450, 32000, 32001, 91640, 110550, 120000, 123457, 300000])
@pytest.mark.parametrize("max_ms", [16000, 10000, 7])
def test_split_exposure_time_matches_original(total, max_ms):
    orig = _load_original()
    assert gc.split_exposure_time(total, max_ms) == orig.split_exposure_time(total, max_ms)


def test_split_exposure_time_random_matches_original():
    orig = _load_original()
    rng = random.Random(1)
    for _ in range(2000):
        total = rng.randint(0, 400000)
        max_ms = rng.randint(1, 50000)
        mine = gc.split_exposure_time(total, max_ms)
        assert mine == orig.split_exposure_time(total, max_ms)
        assert sum(mine) == total
        assert max(mine) <= max(max_ms, total if total <= max_ms else 0) or all(x <= max_ms for x in mine)


@pytest.mark.parametrize(
    "line",
    [
        "M1400 S255 P120000;Exposure for 120s",
        "M1400 S255 P110550;Exposure for 110.55s",
        "M1400 S255 P16000;Exposure for 16s",
        "M1400 S255 P16001;Exposure for 16.001s",
        "M1400 S0;LED off for cooling",
        "G4 P30000;Wait before cure",
        ";LAYER_START:0",
        "  M1400 S200 P40000   ",
    ],
)
def test_process_m1400_line_matches_original(line):
    orig = _load_original()
    assert orig.MAX_EXPOSURE_TIME_MS == 16000 and orig.COOLING_TIME_MS == 16000
    assert gc.process_m1400_line(line, 16000, 16000) == orig.process_m1400_line(line)


def test_split_reproduces_reference_slice():
    """参考 gcode（REF）を 16 s 分割すると REF_SLICE と同じ行列になる（空行は無視。CR は元スクリプトの text モード読みで落ちている）。"""
    _skip_unless_snipet(REF, REF_SLICE)
    src = REF.read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n")
    expected = [l for l in REF_SLICE.read_text(encoding="utf-8").split("\n") if l.strip()]
    out, n_split = gc.split_lines(src, 16000, 16000)
    out = [l for l in out if l.strip()]
    assert n_split == 11  # 層 0〜10 の 120 → 25.45 s
    assert out == expected


# --------------------------------------------------------------------------- 傾斜
def test_transition_formula_reproduces_reference():
    got = [gc.transition_exposure_ms(120.0, 16.0, 1, 10, i) for i in range(1, 11)]
    assert got == REF_TRANSITION_MS


def test_transition_from_reference_file():
    _skip_unless_snipet(REF)
    doc = gc.parse_gcode(REF.read_bytes())
    assert doc.newline == "\r\n"
    assert doc.layer_count == len(doc.layers) >= 12
    exps = [gc.layer_values(l.lines).exposure_ms for l in doc.layers[:12]]
    assert exps == [120000] + REF_TRANSITION_MS + [16000]
    # 丸めの往復: 入力をそのまま書き戻すとバイト一致
    assert doc.to_bytes() == REF.read_bytes()


def test_plan_exposures_default_bottom_priority():
    cfg = ExposureCfg()  # 既定: bottom 0〜2 = 120、transition 1〜10 120→16、normal 16、bottom 優先
    plan = gc.plan_exposures(cfg, 30)
    assert [plan[i] for i in range(0, 3)] == [120000] * 3
    assert [plan[i] for i in range(3, 11)] == REF_TRANSITION_MS[2:]
    assert all(plan[i] == 16000 for i in range(11, 30))


def test_plan_exposures_transition_priority_and_disabled_normal():
    cfg = from_dict({"exposure": {"overlap_priority": "transition", "normal": {"enabled": False}}, "image": {"enabled": False}}).exposure
    plan = gc.plan_exposures(cfg, 30)
    assert plan[0] == 120000
    assert [plan[i] for i in range(1, 11)] == REF_TRANSITION_MS
    assert 11 not in plan  # normal 無効 → gcode の値を保つ


@pytest.mark.parametrize("priority", ["bottom", "transition"])
def test_plan_exposures_first_layer_overrides_bottom_and_transition(priority):
    """[exposure.first_layer] は層 0 だけを決め、bottom_layers / transition（overlap_priority に依らず）/ normal より優先する。"""
    d = {"image": {"enabled": False},
         "exposure": {"overlap_priority": priority, "first_layer": {"time_s": 120.0},   # enabled は省略 → 節があれば true
                      "bottom_layers": {"end_layer": 2, "time_s": 100.0},
                      "transition": {"start_layer": 0, "end_layer": 10, "from_s": 100.0, "to_s": 16.0}}}
    cfg = from_dict(d).exposure
    assert cfg.first_layer.enabled and cfg.first_layer.time_s == 120.0
    plan = gc.plan_exposures(cfg, 30)
    assert plan[0] == 120000          # transition（層 0 を含む）にも bottom（層 0〜2）にも当たるが first_layer が勝つ
    trans = {i: gc.transition_exposure_ms(100.0, 16.0, 0, 10, i) for i in range(0, 11)}
    if priority == "bottom":
        assert [plan[i] for i in (1, 2)] == [100000, 100000]
    else:
        assert [plan[i] for i in (1, 2)] == [trans[1], trans[2]]
    assert [plan[i] for i in range(3, 11)] == [trans[i] for i in range(3, 11)]
    assert all(plan[i] == 16000 for i in range(11, 30))
    # 層 0 だけ: 層 0 が bottom / transition の範囲外でも、normal が無効でも入る
    d2 = {"image": {"enabled": False},
          "exposure": {"first_layer": {"enabled": True, "time_s": 90.5}, "bottom_layers": {"enabled": False},
                       "transition": {"enabled": False}, "normal": {"enabled": False}}}
    assert gc.plan_exposures(from_dict(d2).exposure, 5) == {0: 90500}


def test_plan_exposures_first_layer_absent_or_disabled_keeps_previous_behavior():
    """節が無ければ無効（従来どおり）。enabled = false でも無効。"""
    base = gc.plan_exposures(ExposureCfg(), 30)
    cfg = from_dict({"image": {"enabled": False}}).exposure
    assert not cfg.first_layer.enabled
    assert gc.plan_exposures(cfg, 30) == base
    off = from_dict({"image": {"enabled": False}, "exposure": {"first_layer": {"enabled": False, "time_s": 300.0}}}).exposure
    assert not off.first_layer.enabled and gc.plan_exposures(off, 30) == base
    assert base[0] == 120000      # 既定の bottom_layers（層 0〜2 = 120 s）


def test_first_layer_config_errors():
    with pytest.raises(ConfigError, match="first_layer.time_s"):
        from_dict({"image": {"enabled": False}, "exposure": {"first_layer": {"time_s": 0}}})
    with pytest.raises(ConfigError, match="first_layer"):
        from_dict({"image": {"enabled": False}, "exposure": {"first_layer": 120}})
    # 無効なら time_s は見ない
    assert not from_dict({"image": {"enabled": False}, "exposure": {"first_layer": {"enabled": False, "time_s": 0}}}).exposure.first_layer.enabled


def test_seconds_formatting():
    assert gc.seconds_to_ms(110.545454) == 110550
    assert gc.seconds_to_ms(16) == 16000
    assert gc.seconds_to_ms(0.5) == 500
    assert gc.fmt_seconds(120000) == "120"
    assert gc.fmt_seconds(110550) == "110.55"
    assert gc.fmt_seconds(15793) == "15.793"
    assert gc.fmt_float(1089.15) == "1089.15"
    assert gc.fmt_float(1094.9) == "1094.9"
    assert gc.fmt_time_string(10158.5) == "02h49m"
    assert gc.fmt_time_string(345) == "05m45s"
    assert gc.fmt_time_string(26) == "26s"
    assert gc.parse_time_string("02h49m") == 10140
    assert gc.parse_time_string("05m45s") == 345
    assert gc.parse_time_string("26s") == 26


# --------------------------------------------------------------------------- 層ブロックの編集
LAYER_LF = [
    ";LAYER_START:5",
    ";PositionZ:0.3mm",
    "SET_PRINT_STATS_INFO CURRENT_LAYER=6",
    "M73 P0.95 R162.17;Set print progress",
    'M1451 F"6.png";Show image',
    "G1 Z7.3 F70;Z Lift (1)",
    "G1 Z0.3 F100;Retract (1)",
    "G4 P500;Wait before cure",
    "M1400 S255 P15000;Exposure for 15s",
    "SET_PRINT_STATS_INFO CONSUME_MATERIAL=0.1262",
    "AFTER_LAYER_CHANGE",
    ";LAYER_END",
]


def test_set_wait_insert_replace_remove():
    layer = gc.Layer(5, list(LAYER_LF))
    warnings: list[str] = []
    gc.set_wait(layer, gc.WAIT_AFTER_LIFT, 5000, warnings)
    gc.set_wait(layer, gc.WAIT_BEFORE_CURE, 30000, warnings)
    gc.set_wait(layer, gc.WAIT_AFTER_CURE, 10000, warnings)
    assert warnings == []
    i_lift = layer.lines.index("G1 Z7.3 F70;Z Lift (1)")
    assert layer.lines[i_lift + 1] == "G4 P5000;Wait after lift"
    assert layer.lines[i_lift + 2] == "G1 Z0.3 F100;Retract (1)"
    i_exp = layer.lines.index("M1400 S255 P15000;Exposure for 15s")
    assert layer.lines[i_exp - 1] == "G4 P30000;Wait before cure"
    assert layer.lines[i_exp + 1] == "G4 P10000;Wait after cure"
    # 0 にすると行が消える
    gc.set_wait(layer, gc.WAIT_AFTER_CURE, 0, warnings)
    assert not any("Wait after cure" in l for l in layer.lines)
    gc.set_wait(layer, gc.WAIT_BEFORE_CURE, 0, warnings)
    assert not any("Wait before cure" in l for l in layer.lines)
    assert gc.layer_values(layer.lines) == gc.LayerValues(15000, 0, 0, 5000)


def test_set_exposure_and_split_order():
    layer = gc.Layer(5, list(LAYER_LF))
    gc.set_exposure(layer, 120000)
    assert "M1400 S255 P120000;Exposure for 120s" in layer.lines
    lines, n = gc.split_lines(layer.lines, 16000, 16000)
    assert n == 1
    segs = [l for l in lines if l.startswith("M1400 S255")]
    assert len(segs) == 8 and all(" P15000;Segment " in l for l in segs)
    assert segs[0] == "M1400 S255 P15000;Segment 1/8 (15.0s);Exposure for 120s"
    assert lines.count("M1400 S0;LED off for cooling") == 7
    assert lines.count("G4 P16000;Wait 16.0s for cooling") == 7
    assert gc.layer_time_ms(lines) == 120000 + 7 * 16000 + 500
    with pytest.raises(gc.GCodeFormatError):
        gc.set_exposure(gc.Layer(5, lines), 1000)  # 分割済みは 1 行前提に反する


def test_set_waits_only_given_items():
    """[[lift.ranges]] の待機: 書いた項目だけ置き換え・挿入し、0 は行を消す。書かない項目は gcode のまま。"""
    rng = LiftRangeCfg(0, -1, 8.0, 10.0, 10.0, wait_after_lift_s=5, wait_before_cure_s=0)
    assert gc.range_waits_ms(rng) == {gc.WAIT_AFTER_LIFT: 5000, gc.WAIT_BEFORE_CURE: 0}
    layer = gc.Layer(5, list(LAYER_LF))
    warnings: list[str] = []
    assert gc.set_waits(layer, rng, warnings) is True and warnings == []
    assert gc.layer_values(layer.lines) == gc.LayerValues(15000, 0, 0, 5000)   # 露光前 0.5 s の行は消え、露光後は無いまま
    assert layer.lines[layer.lines.index("G1 Z7.3 F70;Z Lift (1)") + 1] == "G4 P5000;Wait after lift"
    # 待機を書かない範囲は層に触らない
    layer = gc.Layer(5, list(LAYER_LF))
    assert gc.set_waits(layer, LiftRangeCfg(0, -1, 8.0, 10.0, 10.0), warnings) is False and layer.lines == LAYER_LF


# --------------------------------------------------------------------------- リフト
# リフトだけを確かめる: 既定の 3 範囲（高さ・速度・加速度）から待機を除く（書かない待機は gcode のまま）
LIFT_RANGES_NO_WAIT = [{k: v for k, v in asdict(r).items() if k not in LIFT_WAIT_KEYS} for r in LiftCfg().ranges]
LIFT_ONLY = {"image": {"enabled": False}, "exposure": {"enabled": False}, "thermal": {"enabled": False}, "lift": {"ranges": LIFT_RANGES_NO_WAIT}}


def _ranges(*rs):
    return [dict(start_layer=s, end_layer=e, height_mm=h, lift_speed=f1, retract_speed=f2) for s, e, h, f1, f2 in rs]


def test_set_lift_rewrites_z_and_f_and_returns_motor_delta():
    """LAYER_LF: PositionZ 0.3、7 mm F70 / F100 → 12 mm F10 / F10。旧 = 7/70×60 + 7/100×60 = 10.2 s、新 = 12/10×60×2 = 144 s。"""
    layer = gc.Layer(5, list(LAYER_LF))
    warnings: list[str] = []
    delta = gc.set_lift(layer, LiftRangeCfg(1, 19, 12.0, 10.0, 10.0), warnings)
    assert warnings == []
    assert delta == 144000 - 10200
    assert layer.lines[5] == "G1 Z12.3 F10;Z Lift (1)"
    assert layer.lines[6] == "G1 Z0.3 F10;Retract (1)"  # Z は元のまま、F だけ
    assert [l for i, l in enumerate(layer.lines) if i not in (5, 6)] == [l for i, l in enumerate(LAYER_LF) if i not in (5, 6)]
    v = gc.lift_values(layer)
    assert (v.height_mm, v.lift_f, v.retract_f) == (Decimal("12.0"), Decimal(10), Decimal(10))
    # 同じ値をもう一度当てると増減 0、行も不変
    assert gc.set_lift(layer, LiftRangeCfg(1, 19, 12.0, 10.0, 10.0), warnings) == 0
    assert layer.lines[5] == "G1 Z12.3 F10;Z Lift (1)"


def test_set_lift_formats_like_uvtools():
    """整数になる Z は "Z13"（UVtools の C# float 書式に合わせる）。速度の小数も末尾 0 を落とす。"""
    lines = [l.replace(";PositionZ:0.3mm", ";PositionZ:1mm").replace("G1 Z7.3 F70", "G1 Z8 F70").replace("G1 Z0.3 F100", "G1 Z1 F100") for l in LAYER_LF]
    layer = gc.Layer(5, lines)
    delta = gc.set_lift(layer, LiftRangeCfg(0, -1, 12.0, 10.5, 20.0), [])
    assert layer.lines[5] == "G1 Z13 F10.5;Z Lift (1)" and layer.lines[6] == "G1 Z1 F20;Retract (1)"
    assert delta == round((12 / 10.5 * 60 + 12 / 20 * 60 - (7 / 70 * 60 + 7 / 100 * 60)) * 1000)


def test_set_lift_rejects_two_stage_and_missing_lines():
    two = list(LAYER_LF)
    two.insert(6, "G1 Z9.3 F300;Z Lift (2)")
    with pytest.raises(gc.GCodeFormatError, match="2 段目"):
        gc.set_lift(gc.Layer(5, two), LiftRangeCfg(0, -1, 8.0, 10.0, 10.0), [])
    two = list(LAYER_LF)
    two.insert(7, "G1 Z0.3 F80;Retract (2)")
    with pytest.raises(gc.GCodeFormatError, match="2 段目"):
        gc.set_lift(gc.Layer(5, two), LiftRangeCfg(0, -1, 8.0, 10.0, 10.0), [])
    with pytest.raises(gc.GCodeFormatError, match="PositionZ"):
        gc.set_lift(gc.Layer(5, [l for l in LAYER_LF if not l.startswith(";PositionZ")]), LiftRangeCfg(0, -1, 8.0, 10.0, 10.0), [])
    with pytest.raises(gc.GCodeFormatError, match="リフト行"):
        gc.set_lift(gc.Layer(5, [l for l in LAYER_LF if "Z Lift" not in l]), LiftRangeCfg(0, -1, 8.0, 10.0, 10.0), [])
    with pytest.raises(gc.GCodeFormatError, match="下降行"):
        gc.set_lift(gc.Layer(5, [l for l in LAYER_LF if "Retract" not in l]), LiftRangeCfg(0, -1, 8.0, 10.0, 10.0), [])


def test_plan_lifts_default_and_gaps():
    warnings: list[str] = []
    plan = gc.plan_lifts(LiftCfg(), 30, warnings)
    assert warnings == [] and len(plan) == 30
    assert plan[0].height_mm == 15.0 and plan[1].height_mm == plan[19].height_mm == 12.0 and plan[20].height_mm == plan[29].height_mm == 8.0
    # 最終層より上の範囲は切り詰める。隙間はまとめて 1 つの警告
    plan = gc.plan_lifts(LiftCfg(ranges=(LiftRangeCfg(0, 0, 15.0, 10.0, 10.0), LiftRangeCfg(5, 7, 12.0, 10.0, 10.0), LiftRangeCfg(50, -1, 8.0, 10.0, 10.0))), 10, warnings)
    assert sorted(plan) == [0, 5, 6, 7]
    assert len(warnings) == 1 and "層 1〜4, 8〜9 は" in warnings[0]


def _accel_doc(n: int, extra: dict[int, list[tuple[int, str]]] | None = None) -> gc.GCodeDoc:
    layers = []
    for i in range(n):
        lines = list(LAYER_LF)
        for idx, line in (extra or {}).get(i, []):
            lines.insert(idx, line)
        layers.append(gc.Layer(i, lines))
    return gc.GCodeDoc(newline="\n", head=[], layers=layers, tail=[])


def _m204(doc: gc.GCodeDoc) -> list[tuple[int, int, str]]:
    """(層, 次の行の種類 'L' / 'R', M204 行)。M204 は必ず Z Lift / Retract の直前に入る。"""
    out = []
    for layer in doc.layers:
        for i, line in enumerate(layer.lines):
            if line.startswith("M204"):
                nxt = layer.lines[i + 1]
                out.append((layer.index, "L" if ";Z Lift (1)" in nxt else "R" if ";Retract (1)" in nxt else "?", line))
    return out


def test_lift_acceleration_only_on_change():
    """全層 S1（既定）は最初のリフトの前に 1 行だけ。範囲ごとに上昇・下降で値が違えば変わる所ごとに入る。0 は入れない。"""
    doc = _accel_doc(4)
    plan = gc.plan_lifts(LiftCfg(), 4, [])
    assert gc.set_lift_accelerations(doc, plan) == 1
    assert _m204(doc) == [(0, "L", "M204 S1;Set acceleration")]
    doc = _accel_doc(4)
    rs = (LiftRangeCfg(0, 1, 15.0, 10.0, 10.0, 1.0, 5.0), LiftRangeCfg(2, 2, 8.0, 10.0, 10.0, 0.5, 0.0), LiftRangeCfg(3, -1, 8.0, 10.0, 10.0, 0.5, 0.5))
    n = gc.set_lift_accelerations(doc, gc.plan_lifts(LiftCfg(ranges=rs), 4, []))
    assert _m204(doc) == [(0, "L", "M204 S1;Set acceleration"), (0, "R", "M204 S5;Set acceleration"),
                          (1, "L", "M204 S1;Set acceleration"), (1, "R", "M204 S5;Set acceleration"),
                          (2, "L", "M204 S0.5;Set acceleration")] and n == 5


def test_lift_acceleration_replaces_existing_and_keeps_unplanned():
    """加速度を指定する層の元の M204 は消して入れ直す。範囲外の層の M204 は残し、その値を引き継ぐ。"""
    doc = _accel_doc(3, {0: [(5, "M204 S10;Set acceleration")], 1: [(5, "M204 S1;Set acceleration")]})
    rs = (LiftRangeCfg(0, 0, 15.0, 10.0, 10.0, 1.0, 1.0), LiftRangeCfg(2, -1, 8.0, 10.0, 10.0, 1.0, 1.0))
    assert gc.set_lift_accelerations(doc, gc.plan_lifts(LiftCfg(ranges=rs), 3, [])) == 1
    assert _m204(doc) == [(0, "L", "M204 S1;Set acceleration"), (1, "L", "M204 S1;Set acceleration")]   # 層 2 は S1 のままなので入れない


def test_lift_acceleration_config():
    cfg = from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((0, -1, 8, 10, 10))}})
    assert cfg.lift.ranges[0].lift_acceleration == 0 and cfg.lift.ranges[0].retract_acceleration == 0   # 省略 = 入れない
    r = _ranges((0, -1, 8, 10, 10))
    r[0].update(lift_acceleration=1, retract_acceleration=5)
    cfg = from_dict({**LIFT_ONLY, "lift": {"ranges": r}})
    assert (cfg.lift.ranges[0].lift_acceleration, cfg.lift.ranges[0].retract_acceleration) == (1.0, 5.0)
    r[0].update(retract_acceleration=-1)
    with pytest.raises(ConfigError, match="acceleration"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": r}})
    assert all((x.lift_acceleration, x.retract_acceleration) == (1.0, 1.0) for x in LiftCfg().ranges)   # 既定 全層 S1


def test_lift_config_overlap_and_values_rejected():
    with pytest.raises(ConfigError, match="重なっている"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((0, 5, 15, 10, 10), (5, -1, 8, 10, 10))}})
    with pytest.raises(ConfigError, match="重なっている"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((0, -1, 15, 10, 10), (5, 9, 8, 10, 10))}})
    with pytest.raises(ConfigError, match="重なっている"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((10, 19, 12, 10, 10), (0, 10, 15, 10, 10))}})  # 順不同でも検出
    with pytest.raises(ConfigError, match="height_mm"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((0, -1, 0, 10, 10))}})
    with pytest.raises(ConfigError, match="speed"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((0, -1, 8, 10, 0))}})
    with pytest.raises(ConfigError, match="end_layer"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((5, 2, 8, 10, 10))}})
    with pytest.raises(ConfigError, match="必須"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": [{"start_layer": 0, "height_mm": 8}]}})
    cfg = from_dict({**LIFT_ONLY, "lift": {"ranges": _ranges((0, 0, 15, 10, 10), (1, 9, 12, 10, 10))}})  # 隙間は設定では通る（実行時に警告）
    assert [r.end_layer for r in cfg.lift.ranges] == [0, 9]
    assert from_dict({k: v for k, v in LIFT_ONLY.items() if k != "lift"}).lift.ranges == LiftCfg().ranges  # 節が無ければ既定の 3 範囲


def test_lift_wait_config():
    """待機は [[lift.ranges]] に書く。省略は None（触らない）、0 は可、負はエラー。旧 [wait] / [wait.rest] はエラーで移行を案内する。"""
    r = _ranges((0, 0, 15, 10, 10), (1, -1, 8, 10, 10))
    r[0].update(wait_after_lift_s=5, wait_before_cure_s=30, wait_after_cure_s=0)
    r[1].update(wait_before_cure_s=12.5)
    cfg = from_dict({**LIFT_ONLY, "lift": {"ranges": r}})
    assert [(x.wait_after_lift_s, x.wait_before_cure_s, x.wait_after_cure_s) for x in cfg.lift.ranges] == [(5.0, 30.0, 0.0), (None, 12.5, None)]
    r[1].update(wait_after_cure_s=-1)
    with pytest.raises(ConfigError, match=r"lift.ranges\[1\].wait_after_cure_s は 0 以上"):
        from_dict({**LIFT_ONLY, "lift": {"ranges": r}})
    for old in ({"before_cure_s": 30}, {"enabled": False}, {"rest": {"after_lift_s": 0.5}}):
        with pytest.raises(ConfigError, match="廃止"):
            from_dict({**LIFT_ONLY, "wait": old})
    # 既定（節が無いとき）は [wait] / [wait.rest] だった頃と同じ値: 層 0〜19 = 5 / 30 / 10 s、層 20〜 = 0.5 / 12 / 0.5 s
    assert [(x.start_layer, x.end_layer, x.wait_after_lift_s, x.wait_before_cure_s, x.wait_after_cure_s) for x in LiftCfg().ranges] == [
        (0, 0, 5.0, 30.0, 10.0), (1, 19, 5.0, 30.0, 10.0), (20, -1, 0.5, 12.0, 0.5)]


def test_waits_follow_lift_ranges():
    """process_gcode: 範囲ごとの待機が入り、待機を書かない範囲とどの範囲にも入らない層は元のまま。待機の増減は M73 R / PrintTime に入る。"""
    r = _ranges((0, 0, 8, 10, 10), (1, 1, 8, 10, 10), (2, 2, 8, 10, 10))   # 高さ・速度は入力と同じ（リフトの増減 0）
    r[0].update(wait_after_lift_s=5, wait_before_cure_s=30, wait_after_cure_s=10)
    r[1].update(wait_before_cure_s=2)
    data = _drain_gcode(4)   # 層 0〜3、待機の行なし
    res = gc.process_gcode(data, from_dict({**LIFT_ONLY, "lift": {"ranges": r}}))
    assert res.lift_layers_set == 3 and res.wait_layers_set == 2 and res.lift_delta_ms == 0
    assert len(res.warnings) == 1 and "層 3 は" in res.warnings[0] and "リフトと待機" in res.warnings[0]
    doc = gc.parse_gcode(res.data)
    vals = [gc.layer_values(l.lines) for l in doc.layers]
    assert [(v.after_lift_ms, v.before_cure_ms, v.after_cure_ms) for v in vals] == [(5000, 30000, 10000), (0, 2000, 0), (0, 0, 0), (0, 0, 0)]
    lines0 = doc.layers[0].lines
    i = lines0.index("G1 Z8.05 F10;Z Lift (1)")
    assert lines0[i + 1:i + 4] == ["G4 P5000;Wait after lift", "G1 Z0.05 F10;Retract (1)", "G4 P30000;Wait before cure"]
    assert lines0[i + 5] == "G4 P10000;Wait after cure" and lines0[i + 4].startswith("M1400 S255")
    src = gc.parse_gcode(data)
    no_m73 = lambda lines: [l for l in lines if not l.startswith("M73 ")]   # M73 は増減 0 でも書式が整え直される（R8.00 → R8）
    assert no_m73(doc.layers[2].lines) == no_m73(src.layers[2].lines) and no_m73(doc.layers[3].lines) == no_m73(src.layers[3].lines)
    # 45 s + 2 s = 47 s。層 0 の M73 R は 47/60 分、層 1 は 2/60 分増える
    assert res.total_delta_ms == 47000 and res.header_changed["PrintTime"] == "1047"
    rr = lambda dd, k: Decimal(re.search(r"R([\d.]+);", dd.layers[k].lines[2]).group(1))
    assert [rr(doc, k) - rr(src, k) for k in range(4)] == [Decimal("0.78"), Decimal("0.03"), 0, 0]


def test_lift_on_reference_gcode():
    """参考 gcode（層 0 = 15 mm、層 1 以降 = 8 mm、F10）に既定の 3 範囲を当てる: 層 1〜19 だけ 8 → 12 mm（+48 s × 19 = 912 s）。
    M73 R と PrintTime、末尾の時間コメントが同じ分だけ増える。CRLF と他の行は不変。"""
    if not REF_PRINT.is_file():
        pytest.skip(f"参考 gcode が無い: {REF_PRINT}")
    data = REF_PRINT.read_bytes()
    res = gc.process_gcode(data, from_dict(LIFT_ONLY))
    assert res.layer_count >= 21 and res.newline == "\r\n" and res.warnings == []
    assert res.lift_layers_set == res.layer_count and res.lift_delta_ms == 912000 and res.total_delta_ms == 912000
    assert b"\r\n" in res.data
    doc = gc.parse_gcode(res.data)
    src = gc.parse_gcode(data)
    # 加速度（既定 全層 S1）: 値が変わらないので層 0 の Z Lift の直前に 1 行だけ。比べる前に取り除く
    assert res.accel_lines == 1 and doc.layers[0].lines[6] == "M204 S1;Set acceleration" and ";Z Lift (1)" in doc.layers[0].lines[7]
    assert not any(l.startswith("M204") for layer in doc.layers[1:] for l in layer.lines)
    doc.layers[0].lines.pop(6)
    for layer, orig in zip(doc.layers, src.layers):
        v = gc.lift_values(layer)
        want = 15 if layer.index == 0 else 12 if layer.index < 20 else 8
        assert (v.height_mm, v.lift_f, v.retract_f) == (want, 10, 10), layer.index
        # 変わるのは層 1〜19 の Z Lift 行と M73 行だけ
        diff = [(a, b) for a, b in zip(layer.lines, orig.lines) if a != b]
        assert len(layer.lines) == len(orig.lines)
        if 1 <= layer.index <= 19:
            assert len(diff) == 2 and diff[0][0].startswith("M73 ") and ";Z Lift (1)" in diff[1][0], layer.index
        elif layer.index == 0:
            assert len(diff) == 1 and diff[0][0].startswith("M73 ")  # 層 0 は高さ不変、R だけ増える
        else:
            assert diff == [], layer.index
    assert doc.layers[1].lines[6] == "G1 Z12.1 F10;Z Lift (1)" and doc.layers[1].lines[8] == "G1 Z0.1 F10;Retract (1)"
    assert doc.layers[19].lines[6] == "G1 Z13 F10;Z Lift (1)"
    r = lambda d, i: Decimal(re.search(r"M73 P[\d.]+ R([\d.]+)", d.layers[i].lines[4]).group(1))
    assert r(doc, 0) - r(src, 0) == Decimal("15.2") and r(doc, 19) - r(src, 19) == Decimal("0.8")   # 912 s / 48 s
    last = len(doc.layers) - 1
    assert r(doc, 20) == r(src, 20) and r(doc, last) == r(src, last)
    pt0 = Decimal(re.search(r";PrintTime:([\d.]+)", "\n".join(src.head)).group(1))
    assert Decimal(res.header_changed["PrintTime"]) - pt0 == Decimal("912")                      # + 912 s
    first0 = re.search(r"estimated first layer printing time = (\S+)", "\n".join(src.tail)).group(1)
    assert "estimated printing time" in res.header_changed
    assert res.header_changed["estimated first layer printing time"] == first0                  # 層 0 は不変
    head = "\n".join(doc.head)
    assert ";BottomLiftHeight:15" in head and ";LiftHeight:8" in head and ";LiftSpeed:10" in head  # ヘッダは触らない


def test_parse_errors():
    with pytest.raises(gc.GCodeFormatError):
        gc.parse_gcode(b";LAYER_START:1\n;LAYER_END\n")
    with pytest.raises(gc.GCodeFormatError):
        gc.parse_gcode(b";LAYER_START:0\nM1400 S255 P1000\n")
    with pytest.raises(gc.GCodeFormatError):
        gc.parse_gcode(b"nothing\n")


# --------------------------------------------------------------------------- 終了時の引き抜き（[drain]）
DRAIN = {"resin_level_mm": 30, "resin_level_tol_mm": 5}   # 液面 30 ± 5 mm、他は既定（余裕 5、0.5 mm、F1、停止 = 移動、液切り 300 s）
DRAIN_ONLY = {**LIFT_ONLY, "lift": {"enabled": False}, "drain": DRAIN}


def _drain_gcode(n: int = 3, machine_z: str | None = "220", print_end: bool = True) -> bytes:
    """UVtools の出力に似せた最小の gcode（層の Z = 0.05 × (i + 1)、リフト 8 mm、末尾に PRINT_END）。"""
    lines = ["; Generated by UVtools", ";PrintTime:1000", *([f";MachineZ:{machine_z}"] if machine_z else []), ";START_GCODE_BEGIN",
             "PRINT_START", ";END_GCODE_BEGIN", ""]
    for i in range(n):
        z = (i + 1) * 0.05
        lines += [f";LAYER_START:{i}", f";PositionZ:{z:.2f}mm", f"M73 P{i * 100 / n:.2f} R{10 - i:.2f};Set print progress",
                  f"G1 Z{z + 8:.2f} F10;Z Lift (1)", f"G1 Z{z:.2f} F10;Retract (1)", "M1400 S255 P16000;Exposure for 16s", ";LAYER_END", ""]
    lines += [";START_GCODE_END", *(["PRINT_END"] if print_end else []), ";END_GCODE_END", ";<Completed>", "",
              "; estimated printing time = 16m40s", ""]
    return "\n".join(lines).encode()


def _drain_block(data: bytes) -> list[str]:
    tail = gc.parse_gcode(data).tail
    i, j = tail.index(gc.DRAIN_START), tail.index(gc.DRAIN_END)
    return tail[i:j + 1]


def test_drain_inserts_before_print_end_with_absolute_z():
    """既定: 最終層の Z 0.15 から 40 mm（30 + 5 + 5）を 0.5 mm × 80 回、F1（30 s）＋ 停止 30 s、液切り 60 s × 5 = 5100 s。
    PRINT_END の直前に入り、Z は絶対座標（G91 なし）。M73 R / PrintTime / 末尾の推定時間に 85 分を足す。"""
    data = _drain_gcode()
    res = gc.process_gcode(data, from_dict(DRAIN_ONLY))
    assert res.warnings == [] and res.total_delta_ms == 5100000
    d = res.drain
    assert (d["start_z_mm"], d["end_z_mm"], d["distance_mm"], d["steps"], d["move_ms"], d["pause_ms"], d["drip_s"], d["total_ms"]) == (
        0.15, 40.15, 40.0, 80, 30000, 30000, 300.0, 5100000)
    doc = gc.parse_gcode(res.data)
    blk = _drain_block(res.data)
    assert doc.tail[doc.tail.index(gc.DRAIN_END) + 1] == "PRINT_END" and doc.tail[doc.tail.index(gc.DRAIN_START) - 1] == ";START_GCODE_END"
    assert blk[2:5] == ["M1401;UV LED off", "G90;Absolute positioning", "M204 S1;Set acceleration"] and d["lines"] == len(blk)
    assert not any(l.startswith("G91") for l in blk)
    moves = [l for l in blk if l.startswith("G1 ")]
    zs = [Decimal(re.match(r"G1 Z([\d.]+) F1;", l).group(1)) for l in moves]
    assert len(moves) == 80 and zs[0] == Decimal("0.65") and zs[-1] == Decimal("40.15")
    assert all(b - a == Decimal("0.5") for a, b in zip(zs, zs[1:]))
    assert [l for l in blk if l.startswith("G4 ")] == ["G4 P30000;Drain pause"] * 80 + [f"G4 P60000;Drain drip {s}/300s" for s in (60, 120, 180, 240, 300)]
    # 画面表示は 1 mm ごと（M117 の行にコメントを付けない）、残り時間は 85 分から減っていく
    msgs = [l for l in blk if l.startswith("M117")]
    assert msgs == ["M117 Drain 0/40mm", *(f"M117 Drain {k}/40mm" for k in range(1, 41)), "M117 Drain drip"] and not any(";" in l for l in msgs)
    rs = [Decimal(re.match(r"M73 P66.67 R([\d.]+);Set print progress", l).group(1)) for l in blk if l.startswith("M73")]
    assert rs[0] == 85 and rs[1] == Decimal("83.5") and rs[-1] == Decimal("5.5") and rs == sorted(rs, reverse=True) and len(rs) == 41
    # 全層の M73 R に 85 分、PrintTime に 5100 s
    src = gc.parse_gcode(data)
    r = lambda dd, i: Decimal(re.search(r"R([\d.]+);", dd.layers[i].lines[2]).group(1))
    assert [r(doc, i) - r(src, i) for i in range(3)] == [85, 85, 85]
    assert res.header_changed["PrintTime"] == "6100" and res.header_changed["estimated printing time"] == "01h41m"


def test_drain_partial_step_and_options():
    """距離が step で割り切れなければ最後の 1 回が短い。停止 0・加速度 0・M73 更新なしなら、その行を出さない。液切りは端数も出す。"""
    cfg = from_dict({**DRAIN_ONLY, "gcode": {"update_m73": False},
                     "drain": {**DRAIN, "clear_margin_mm": 2.2, "pause_ratio": 0, "acceleration": 0, "drip_s": 90, "speed": 2}})
    res = gc.process_gcode(_drain_gcode(), cfg)
    blk = _drain_block(res.data)
    moves = [l for l in blk if l.startswith("G1 ")]
    assert len(moves) == 75 and moves[-2] == "G1 Z37.15 F2;Drain lift +37mm" and moves[-1] == "G1 Z37.35 F2;Drain lift +37.2mm"
    assert res.drain["last_step_mm"] == pytest.approx(0.2) and res.drain["steps"] == 75
    assert [l for l in blk if l.startswith("G4 ")] == ["G4 P60000;Drain drip 60/90s", "G4 P30000;Drain drip 90/90s"]
    assert not any(l.startswith(("M204", "M73")) for l in blk)
    assert len([l for l in blk if l.startswith("M117 Drain ") and "mm" in l]) == 38   # 0〜37 mm
    # 移動 37.2 mm / F2 × 60 = 1116 s ＋ 液切り 90 s
    assert res.drain["total_ms"] == 1206000 and res.total_delta_ms == 1206000


def test_drain_errors_and_warnings():
    with pytest.raises(gc.GCodeFormatError, match="PRINT_END が無い"):
        gc.process_gcode(_drain_gcode(print_end=False), from_dict(DRAIN_ONLY))
    once = gc.process_gcode(_drain_gcode(), from_dict(DRAIN_ONLY)).data
    with pytest.raises(gc.GCodeFormatError, match="既に入っている"):
        gc.process_gcode(once, from_dict(DRAIN_ONLY))
    with pytest.raises(gc.GCodeFormatError, match="MachineZ"):
        gc.process_gcode(_drain_gcode(machine_z="40"), from_dict(DRAIN_ONLY))   # 0.15 + 40 > 40
    res = gc.process_gcode(_drain_gcode(machine_z=None), from_dict(DRAIN_ONLY))
    assert len(res.warnings) == 1 and "MachineZ" in res.warnings[0] and res.drain is not None
    # 無効なら何も入らない
    res = gc.process_gcode(_drain_gcode(), from_dict({**DRAIN_ONLY, "drain": {"enabled": False}}))
    assert res.drain is None and gc.DRAIN_START not in res.data.decode() and res.total_delta_ms == 0


def test_drain_starts_from_last_commanded_z():
    """開始位置は最終層で最後に指令した Z（Retract (1)）。移動が無い層なら ;PositionZ。"""
    layer = gc.Layer(9, ["G1 Z29.15 F10;Z Lift (1)", ";PositionZ:21.15mm", "G1 Z21.15 F10;Retract (1)", "M1400 S255 P16000"])
    assert gc.last_commanded_z(layer) == Decimal("21.15")
    assert gc.last_commanded_z(gc.Layer(9, [";PositionZ:3.5mm", "M1400 S255 P16000"])) == Decimal("3.5")
    with pytest.raises(gc.GCodeFormatError):
        gc.last_commanded_z(gc.Layer(9, ["M1400 S255 P16000"]))


def test_drain_config():
    assert from_dict(LIFT_ONLY).drain.enabled is False   # 節が無ければ無効
    cfg = from_dict({**LIFT_ONLY, "drain": DRAIN})
    assert cfg.drain.enabled and cfg.drain.distance_mm == 40.0 and (cfg.drain.step_mm, cfg.drain.speed, cfg.drain.pause_ratio) == (0.5, 1.0, 1.0)
    for missing in ("resin_level_mm", "resin_level_tol_mm"):   # 液面の深さは設定ファイルに必ず書く
        with pytest.raises(ConfigError, match=missing):
            from_dict({**LIFT_ONLY, "drain": {k: v for k, v in DRAIN.items() if k != missing}})
    assert from_dict({**LIFT_ONLY, "drain": {"enabled": False}}).drain.enabled is False
    for bad in ({"step_mm": 0}, {"speed": 0}, {"resin_level_mm": 0}, {"drip_chunk_s": 0}, {"pause_ratio": -1}, {"drip_s": -1},
                {"clear_margin_mm": -1}, {"acceleration": -1}):
        with pytest.raises(ConfigError):
            from_dict({**LIFT_ONLY, "drain": {**DRAIN, **bad}})
