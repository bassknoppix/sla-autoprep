"""UVtools が書いた Klipper gcode の加工（露光・待機・リフト・M1400 分割・終了時の引き抜き・M73・ヘッダ）。

前提とする書式（UVtools 7.0.1 KlipperFile / GCodeBuilder の出力。README「gcode 書式の前提」参照）:
    ;LAYER_START:n ... ;LAYER_END                 層ブロック（n は 0 始まり、連番）
    ;PositionZ:<z>mm                              層の Z（リフトの基準）
    M73 P<percent> R<remaining_min>;Set print progress
    G1 Z.. F..;Z Lift (1)  /  G1 Z.. F..;Retract (1)   （2 段リフト "(2)" のある入力はリフト書き換えの対象外 → エラー）
    G4 P<ms>;Wait after lift / ;Wait before cure / ;Wait after cure   （値 0 のときは行ごと無い）
    M1400 S<pwm> P<ms>;Exposure for <s>s          露光（層に 1 行）
改行コードは入力のまま（CRLF / LF）を保つ。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable

from .config import DrainCfg, ExposureCfg, LiftCfg, LiftRangeCfg, PostprocessConfig, ThermalCfg

RE_LAYER_START = re.compile(r"^;LAYER_START:(\d+)\s*$")
RE_LAYER_END = re.compile(r"^;LAYER_END\s*$")
RE_POSITION_Z = re.compile(r"^;PositionZ:(-?[\d.]+)mm\s*$")
# UVtools GCodeBuilder: "G1 Z{z} F{speed};Z Lift (n)" / "G1 Z{z} F{speed};Retract (n)"（n は 1 始まりの段）
RE_LIFT = re.compile(r"^G1\s+Z(-?[\d.]+)\s+F([\d.]+)\s*;\s*Z Lift \((\d+)\)\s*$")
RE_RETRACT = re.compile(r"^G1\s+Z(-?[\d.]+)\s+F([\d.]+)\s*;\s*Retract \((\d+)\)\s*$")
# gcode_thermal_slicer.py / ScriptCustomProcessing.cs と同じパターン（strip した行に対して match）
RE_M204 = re.compile(r"^M204\s+S([\d.]+)")
RE_M1400 = re.compile(r"M1400\s+S(\d+)\s+P(\d+)(.*)")
RE_G4 = re.compile(r"^G4\s+P(\d+)(.*)$")
RE_M73 = re.compile(r"^(M73\s+P[\d.]+)\s+R([\d.]+)(.*)$")
RE_TIME_STR = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$")

WAIT_AFTER_LIFT = "Wait after lift"
WAIT_BEFORE_CURE = "Wait before cure"
WAIT_AFTER_CURE = "Wait after cure"
WAIT_LABELS = (WAIT_AFTER_LIFT, WAIT_BEFORE_CURE, WAIT_AFTER_CURE)

LED_OFF_COMMAND = "M1400 S0"  # gcode_thermal_slicer.py と同じ


class GCodeFormatError(ValueError):
    pass


# ----------------------------------------------------------------------------- 数値の書式
def seconds_to_ms(seconds: float | Decimal) -> int:
    """秒 → ms。UVtools は露光・待機を 0.01 s 単位に丸める（KlipperFile の setter: MathF.Round(value, 2)）ので、
    0.01 s に四捨五入してから ms にする。"""
    d = Decimal(str(seconds)) if not isinstance(seconds, Decimal) else seconds
    d = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int((d * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def fmt_seconds(ms: int) -> str:
    """ms → 秒の文字列。末尾の 0 と小数点を落とす（120000 → "120", 110550 → "110.55"）。
    UVtools の "Exposure for {Math.Round(s, 2)}s"（C# float の既定書式）に合わせる。"""
    return format((Decimal(ms) / 1000).normalize(), "f")


def fmt_float(value: float | Decimal, places: int = 2) -> str:
    d = Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return format(d.normalize(), "f")


def fmt_time_string(total_seconds: float) -> str:
    """UVtools の末尾コメント "estimated printing time = 02h49m" / "05m45s" / "26s" の書式（実例からの推定）。"""
    s = int(round(total_seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}h{m:02d}m"
    if m > 0:
        return f"{m:02d}m{sec:02d}s"
    return f"{sec}s"


def parse_time_string(text: str) -> int | None:
    m = RE_TIME_STR.match(text.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, s = (int(x) if x else 0 for x in m.groups())
    return h * 3600 + mi * 60 + s


# ----------------------------------------------------------------------------- 文書構造
@dataclass
class Layer:
    index: int
    lines: list[str]  # ;LAYER_START 行から ;LAYER_END 行まで（両端を含む。改行なし）


@dataclass
class GCodeDoc:
    newline: str
    head: list[str]
    layers: list[Layer]
    tail: list[str]
    encoding_errors: str = "surrogateescape"

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    def all_lines(self) -> list[str]:
        out = list(self.head)
        for layer in self.layers:
            out.extend(layer.lines)
        out.extend(self.tail)
        return out

    def to_text(self) -> str:
        return self.newline.join(self.all_lines())

    def to_bytes(self) -> bytes:
        return self.to_text().encode("utf-8", self.encoding_errors)


def parse_gcode(data: bytes) -> GCodeDoc:
    newline = "\r\n" if b"\r\n" in data else "\n"
    text = data.decode("utf-8", "surrogateescape")
    lines = text.split(newline)
    head: list[str] = []
    layers: list[Layer] = []
    pending: list[str] = []  # 直前の ;LAYER_END から次の ;LAYER_START までの行（空行）。次の層が来たら前の層に付ける
    current: Layer | None = None
    for line in lines:
        m = RE_LAYER_START.match(line)
        if m:
            if current is not None:
                raise GCodeFormatError(f";LAYER_START:{m.group(1)} の前に ;LAYER_END が無い（層 {current.index}）")
            idx = int(m.group(1))
            if idx != len(layers):
                raise GCodeFormatError(f"層番号が連番でない: ;LAYER_START:{idx}（期待 {len(layers)}）")
            if layers:
                layers[-1].lines.extend(pending)
                pending = []
            current = Layer(idx, [line])
            continue
        if current is not None:
            current.lines.append(line)
            if RE_LAYER_END.match(line):
                layers.append(current)
                current = None
            continue
        if layers:
            pending.append(line)
        else:
            head.append(line)
    if current is not None:
        raise GCodeFormatError(f"層 {current.index} に ;LAYER_END が無い")
    if not layers:
        raise GCodeFormatError(";LAYER_START が見つからない")
    return GCodeDoc(newline=newline, head=head, layers=layers, tail=pending)


# ----------------------------------------------------------------------------- 行の検索
def find_exposure_lines(lines: list[str]) -> list[int]:
    """S>0 かつ P 付きの M1400 行（露光）の index。"""
    out = []
    for i, line in enumerate(lines):
        m = RE_M1400.match(line.strip())
        if m and int(m.group(1)) > 0:
            out.append(i)
    return out


def _wait_regex(label: str) -> re.Pattern[str]:
    return re.compile(r"^G4\s+P(\d+)\s*;\s*" + re.escape(label) + r"\s*$")


def find_wait_line(lines: list[str], label: str) -> int | None:
    rx = _wait_regex(label)
    for i, line in enumerate(lines):
        if rx.match(line):
            return i
    return None


def layer_time_ms(lines: list[str]) -> int:
    """層内の露光（M1400 S>0 の P）と待機（G4 の P）の合計 ms。M73 の残り時間の増減計算に使う。"""
    total = 0
    for line in lines:
        s = line.strip()
        m = RE_M1400.match(s)
        if m:
            if int(m.group(1)) > 0:
                total += int(m.group(2))
            continue
        g = RE_G4.match(s)
        if g:
            total += int(g.group(1))
    return total


@dataclass
class LayerValues:
    exposure_ms: int = 0
    before_cure_ms: int = 0
    after_cure_ms: int = 0
    after_lift_ms: int = 0


def layer_values(lines: list[str]) -> LayerValues:
    """層のコメント付き行から露光・待機の値を取る（露光は M1400 S>0 の P の合計。分割後は合計 = 元の露光）。"""
    v = LayerValues()
    for line in lines:
        s = line.strip()
        m = RE_M1400.match(s)
        if m:
            if int(m.group(1)) > 0:
                v.exposure_ms += int(m.group(2))
            continue
    for label, attr in ((WAIT_BEFORE_CURE, "before_cure_ms"), (WAIT_AFTER_CURE, "after_cure_ms"), (WAIT_AFTER_LIFT, "after_lift_ms")):
        rx = _wait_regex(label)
        for line in lines:
            mm = rx.match(line)
            if mm:
                setattr(v, attr, getattr(v, attr) + int(mm.group(1)))
    return v


# ----------------------------------------------------------------------------- 露光
def transition_exposure_ms(from_s: float, to_s: float, start_layer: int, end_layer: int, layer: int) -> int:
    """傾斜層の露光（ms）。参考 gcode（Chitubox の出力、Transition Layers = 10）の実測から割り出した式:

        n    = end_layer - start_layer + 1          （傾斜の層数）
        step = (from_s - to_s) / (n + 1)
        層 i = from_s - (i - start_layer + 1) * step  を 0.01 s に四捨五入

    from_s は start_layer の 1 つ下の層、to_s は end_layer の 1 つ上の層の露光で、傾斜層自体はその両端を含まない
    n+1 等分の内分点になる（120 → 16 s、層 1〜10 なら step = 104/11 = 9.4545 s: 110.55, 101.09, ..., 25.45）。
    """
    n = end_layer - start_layer + 1
    if n <= 0:
        raise ValueError("transition: end_layer < start_layer")
    k = layer - start_layer + 1
    if not 1 <= k <= n:
        raise ValueError(f"transition: 層 {layer} は範囲 {start_layer}〜{end_layer} の外")
    f = Decimal(str(from_s))
    t = Decimal(str(to_s))
    step = (f - t) / (n + 1)
    return seconds_to_ms(f - step * k)


def plan_exposures(cfg: ExposureCfg, layer_count: int) -> dict[int, int]:
    """層 → 露光 ms。指定の無い層は dict に入らない（gcode の値を保つ）。

    優先順位（上ほど強い）:
      1. first_layer（有効なら層 0 だけ）
      2. bottom_layers と transition（どちらが勝つかは overlap_priority。"bottom" なら bottom_layers）
      3. normal（上のどれにも該当しない層）
    """
    last = layer_count - 1
    bottom: dict[int, int] = {}
    if cfg.bottom_layers.enabled:
        end = last if cfg.bottom_layers.end_layer == -1 else min(cfg.bottom_layers.end_layer, last)
        ms = seconds_to_ms(cfg.bottom_layers.time_s)
        for i in range(0, end + 1):
            bottom[i] = ms
    trans: dict[int, int] = {}
    if cfg.transition.enabled:
        t = cfg.transition
        end = t.end_layer  # 式は設定どおりの範囲で計算し、存在する層だけに当てる
        for i in range(t.start_layer, min(end, last) + 1):
            trans[i] = transition_exposure_ms(t.from_s, t.to_s, t.start_layer, end, i)
    normal_ms = seconds_to_ms(cfg.normal.time_s) if cfg.normal.enabled else None
    first, second = (bottom, trans) if cfg.overlap_priority == "bottom" else (trans, bottom)
    first_layer_ms = seconds_to_ms(cfg.first_layer.time_s) if cfg.first_layer.enabled else None
    plan: dict[int, int] = {}
    for i in range(layer_count):
        if i == 0 and first_layer_ms is not None:
            plan[i] = first_layer_ms
        elif i in first:
            plan[i] = first[i]
        elif i in second:
            plan[i] = second[i]
        elif normal_ms is not None:
            plan[i] = normal_ms
    return plan


def set_exposure(layer: Layer, ms: int) -> None:
    idx = find_exposure_lines(layer.lines)
    if len(idx) != 1:
        raise GCodeFormatError(f"層 {layer.index}: 露光行 (M1400 S>0 P..) が {len(idx)} 行ある（1 行を前提。分割済みの gcode は入力にできない）")
    m = RE_M1400.match(layer.lines[idx[0]].strip())
    assert m is not None
    layer.lines[idx[0]] = f"M1400 S{int(m.group(1))} P{ms};Exposure for {fmt_seconds(ms)}s"


# ----------------------------------------------------------------------------- 待機
def range_waits_ms(rng: LiftRangeCfg) -> dict[str, int]:
    """範囲に書いてある待機（ラベル → ms）。書いていない項目は入らない（その待機は gcode の値のまま）。"""
    out: dict[str, int] = {}
    for label, s in ((WAIT_AFTER_LIFT, rng.wait_after_lift_s), (WAIT_BEFORE_CURE, rng.wait_before_cure_s),
                     (WAIT_AFTER_CURE, rng.wait_after_cure_s)):
        if s is not None:
            out[label] = seconds_to_ms(s)
    return out


def set_waits(layer: Layer, rng: LiftRangeCfg, warnings: list[str]) -> bool:
    """範囲に書いてある待機を層に入れる。戻り値は 1 つでも書いたか。"""
    waits = range_waits_ms(rng)
    for label, ms in waits.items():
        set_wait(layer, label, ms, warnings)
    return bool(waits)


def set_wait(layer: Layer, label: str, ms: int, warnings: list[str]) -> None:
    """G4 P<ms>;<label> を置換・挿入・削除する。値 0 は行ごと消す（UVtools は 0 の待機行を書かない）。
    挿入位置は UVtools GCodeBuilder の出力順に合わせる:
      Wait after lift  = 最後の "Z Lift" 行の直後（リフト行が無ければ UVtools も書かないので挿入しない）
      Wait before cure = 露光行の直前
      Wait after cure  = 最後の露光行の直後
    """
    lines = layer.lines
    pos = find_wait_line(lines, label)
    if pos is not None:
        if ms > 0:
            lines[pos] = f"G4 P{ms};{label}"
        else:
            del lines[pos]
        return
    if ms <= 0:
        return
    new_line = f"G4 P{ms};{label}"
    exposures = find_exposure_lines(lines)
    if label == WAIT_AFTER_LIFT:
        lift_idx = [i for i, l in enumerate(lines) if ";Z Lift (" in l]
        if not lift_idx:
            warnings.append(f"層 {layer.index}: リフト行 (;Z Lift) が無いので '{label}' を挿入しなかった")
            return
        lines.insert(lift_idx[-1] + 1, new_line)
        return
    if not exposures:
        warnings.append(f"層 {layer.index}: 露光行が無いので '{label}' を挿入しなかった")
        return
    if label == WAIT_BEFORE_CURE:
        lines.insert(exposures[0], new_line)
    elif label == WAIT_AFTER_CURE:
        lines.insert(exposures[-1] + 1, new_line)
    else:
        raise ValueError(label)


# ----------------------------------------------------------------------------- リフト
def fmt_mm(value: Decimal) -> str:
    """Z / F の書式。UVtools（C# float の既定書式）と同じく末尾の 0 と小数点を落とす（8.10 → "8.1"、9.00 → "9"）。"""
    return format(value.normalize(), "f")


def plan_lifts(cfg: LiftCfg, layer_count: int, warnings: list[str]) -> dict[int, LiftRangeCfg]:
    """層 → 適用する範囲。どの範囲にも入らない層は dict に入らず（gcode の値を保つ）、まとめて警告を出す。
    範囲の重なりは config.validate_lift_ranges で既にエラーにしている。"""
    last = layer_count - 1
    plan: dict[int, LiftRangeCfg] = {}
    for r in cfg.ranges:
        end = last if r.end_layer == -1 else min(r.end_layer, last)
        for i in range(r.start_layer, end + 1):
            plan[i] = r
    missing = [i for i in range(layer_count) if i not in plan]
    if missing:
        spans: list[tuple[int, int]] = []
        for i in missing:
            if spans and spans[-1][1] == i - 1:
                spans[-1] = (spans[-1][0], i)
            else:
                spans.append((i, i))
        text = ", ".join(f"{a}" if a == b else f"{a}〜{b}" for a, b in spans)
        warnings.append(f"層 {text} はどの lift.ranges にも含まれないので、リフトと待機は UVtools が書いた値（printer.ini 由来）のまま")
    return plan


@dataclass(frozen=True)
class LiftLines:
    z_index: int
    position_z: Decimal
    lift_index: int
    lift_z: Decimal
    lift_f: Decimal
    retract_index: int
    retract_z: Decimal
    retract_f: Decimal
    retract_z_text: str  # 元の表記（Retract の Z は書き換えないのでそのまま戻す）


def find_lift_lines(layer: Layer) -> LiftLines:
    """層の ;PositionZ / Z Lift (1) / Retract (1) を探す。無い・複数ある・2 段目がある場合は GCodeFormatError。"""
    z_idx = lift_idx = retract_idx = None
    position_z = lift = retract = None
    for i, line in enumerate(layer.lines):
        m = RE_POSITION_Z.match(line)
        if m:
            if z_idx is not None:
                raise GCodeFormatError(f"層 {layer.index}: ;PositionZ が複数ある")
            z_idx, position_z = i, Decimal(m.group(1))
            continue
        m = RE_LIFT.match(line)
        if m:
            if int(m.group(3)) != 1 or lift_idx is not None:
                raise GCodeFormatError(f"層 {layer.index}: 2 段目のリフト（Z Lift ({m.group(3)})）がある。[lift] は 1 段リフトの入力だけを扱う")
            lift_idx, lift = i, m
            continue
        m = RE_RETRACT.match(line)
        if m:
            if int(m.group(3)) != 1 or retract_idx is not None:
                raise GCodeFormatError(f"層 {layer.index}: 2 段目の下降（Retract ({m.group(3)})）がある。[lift] は 1 段リフトの入力だけを扱う")
            retract_idx, retract = i, m
    if z_idx is None or position_z is None:
        raise GCodeFormatError(f"層 {layer.index}: ;PositionZ:<z>mm が無い")
    if lift_idx is None or lift is None:
        raise GCodeFormatError(f"層 {layer.index}: リフト行 (G1 Z.. F..;Z Lift (1)) が無い")
    if retract_idx is None or retract is None:
        raise GCodeFormatError(f"層 {layer.index}: 下降行 (G1 Z.. F..;Retract (1)) が無い")
    if retract_idx < lift_idx:
        raise GCodeFormatError(f"層 {layer.index}: Retract (1) が Z Lift (1) より前にある")
    return LiftLines(z_idx, position_z, lift_idx, Decimal(lift.group(1)), Decimal(lift.group(2)),
                     retract_idx, Decimal(retract.group(1)), Decimal(retract.group(2)), retract.group(1))


def lift_motor_ms(height_mm: Decimal, lift_f: Decimal, retract_f: Decimal) -> Decimal:
    """上昇＋下降のモーター時間 [ms]。UVtools の見積り（高さ / 速度[mm/min] × 60）と同じ
    （参考 gcode で R(n) − R(n+1) = 露光 + 待機 + 15/10×60×2 = 180 s（層 0）、8/10×60×2 = 96 s（層 1 以降）を確認）。"""
    return (height_mm / lift_f + height_mm / retract_f) * 60 * 1000


def set_lift(layer: Layer, rng: LiftRangeCfg, warnings: list[str]) -> int:
    """Z Lift (1) を「層の Z + height_mm」と lift_speed に、Retract (1) の F を retract_speed に書き換える
    （Retract の Z は触らない）。戻り値はモーター時間の増減 [ms]（新 − 旧。M73 / PrintTime に足す）。"""
    ll = find_lift_lines(layer)
    if ll.retract_z != ll.position_z:
        warnings.append(f"層 {layer.index}: Retract の Z {fmt_mm(ll.retract_z)} が ;PositionZ {fmt_mm(ll.position_z)} と違う（Retract の Z は触らない）")
    old_height = ll.lift_z - ll.position_z
    new_height = Decimal(str(rng.height_mm))
    new_lift_f = Decimal(str(rng.lift_speed))
    new_retract_f = Decimal(str(rng.retract_speed))
    old_ms = lift_motor_ms(old_height, ll.lift_f, ll.retract_f) if old_height > 0 else Decimal(0)
    new_ms = lift_motor_ms(new_height, new_lift_f, new_retract_f)
    layer.lines[ll.lift_index] = f"G1 Z{fmt_mm(ll.position_z + new_height)} F{fmt_mm(new_lift_f)};Z Lift (1)"
    layer.lines[ll.retract_index] = f"G1 Z{ll.retract_z_text} F{fmt_mm(new_retract_f)};Retract (1)"
    return int((new_ms - old_ms).to_integral_value(rounding=ROUND_HALF_UP))


def set_lift_accelerations(doc: GCodeDoc, plan: dict[int, LiftRangeCfg]) -> int:
    """範囲の lift_acceleration / retract_acceleration を M204 S で入れる（UVtools と同じく Z Lift (1) / Retract (1) の直前に、
    直前に出した値と違うときだけ。最初のリフトの前には必ず入る）。Klipper は M204 の値を再起動まで持ち越すので、前の印刷の値に
    依存しないよう明示する。加速度を指定する層では元の M204 行を消して入れ直す。範囲外の層と加速度 0 の層は元の M204 をそのまま残し、
    その値を「直前に出した値」として引き継ぐ。戻り値は入れた M204 の行数。"""
    current: Decimal | None = None
    inserted = 0
    for layer in doc.layers:
        rng = plan.get(layer.index)
        if rng is None or (rng.lift_acceleration <= 0 and rng.retract_acceleration <= 0):
            for line in layer.lines:
                m = RE_M204.match(line)
                if m:
                    current = Decimal(m.group(1))
            continue
        layer.lines = [l for l in layer.lines if not RE_M204.match(l)]
        ll = find_lift_lines(layer)
        inserts: list[tuple[int, str]] = []
        for idx, accel in ((ll.lift_index, rng.lift_acceleration), (ll.retract_index, rng.retract_acceleration)):
            if accel <= 0:
                continue
            a = Decimal(str(accel))
            if a != current:
                inserts.append((idx, f"M204 S{fmt_mm(a)};Set acceleration"))
                current = a
        for idx, line in reversed(inserts):
            layer.lines.insert(idx, line)
        inserted += len(inserts)
    return inserted


@dataclass(frozen=True)
class LiftValues:
    height_mm: Decimal
    lift_f: Decimal
    retract_f: Decimal


def lift_values(layer: Layer) -> LiftValues:
    """層の実際のリフト（Z Lift (1) の Z − ;PositionZ、上昇 F、下降 F）。検証用。"""
    ll = find_lift_lines(layer)
    return LiftValues(ll.lift_z - ll.position_z, ll.lift_f, ll.retract_f)


# ----------------------------------------------------------------------------- M1400 分割（gcode_thermal_slicer.py と同一）
def split_exposure_time(total_ms: int, max_segment_ms: int) -> list[int]:
    """露光時間を均等に分割する（segments = ceil、余りを先頭から 1 ms ずつ）。"""
    if total_ms <= max_segment_ms:
        return [total_ms]
    segments = math.ceil(total_ms / max_segment_ms)
    segment_time = total_ms // segments
    remainder = total_ms % segments
    times = [segment_time] * segments
    for i in range(remainder):
        times[i] += 1
    return times


def process_m1400_line(line: str, max_exposure_ms: int, cooling_ms: int) -> list[str]:
    """M1400 行を必要に応じて分割する。行の書式は元実装 gcode_thermal_slicer.py とそれで分割した参考 gcode と同一。"""
    match = RE_M1400.match(line.strip())
    if not match:
        return [line]
    s_value = int(match.group(1))
    p_value = int(match.group(2))
    comment = match.group(3)
    if p_value <= max_exposure_ms:
        return [line]
    split_times = split_exposure_time(p_value, max_exposure_ms)
    total_segments = len(split_times)
    result: list[str] = []
    for i, segment_time in enumerate(split_times):
        result.append(
            f"M1400 S{s_value} P{segment_time};Segment {i + 1}/{total_segments} ({segment_time / 1000:.1f}s){comment}"
        )
        if i < total_segments - 1:
            result.append(f"{LED_OFF_COMMAND};LED off for cooling")
            result.append(f"G4 P{cooling_ms};Wait {cooling_ms / 1000:.1f}s for cooling")
    return result


def split_lines(lines: Iterable[str], max_exposure_ms: int, cooling_ms: int) -> tuple[list[str], int]:
    out: list[str] = []
    n_split = 0
    for line in lines:
        processed = process_m1400_line(line, max_exposure_ms, cooling_ms)
        if len(processed) > 1:
            n_split += 1
        out.extend(processed)
    return out, n_split


# ----------------------------------------------------------------------------- 引き抜き（印刷終了時）
DRAIN_START = ";DRAIN_START"
DRAIN_END = ";DRAIN_END"
DRAIN_BEFORE = "PRINT_END"  # この命令の直前に入れる（PRINT_END はヒーターを切り、10 mm/s で上げる）
RE_MOVE_Z = re.compile(r"^G[01]\b[^;]*?\bZ(-?[\d.]+)")


def last_commanded_z(layer: Layer) -> Decimal:
    """層で最後に指令した Z（G0 / G1 の Z。通常は Retract (1) = 層の Z）。移動が無ければ ;PositionZ。"""
    z = pos = None
    for line in layer.lines:
        m = RE_MOVE_Z.match(line)
        if m:
            z = Decimal(m.group(1))
            continue
        m = RE_POSITION_Z.match(line)
        if m:
            pos = Decimal(m.group(1))
    if z is None:
        z = pos
    if z is None:
        raise GCodeFormatError(f"層 {layer.index}: Z の移動も ;PositionZ も無いので引き抜きの開始位置が分からない")
    return z


def _find_command(lines: list[str], command: str) -> int | None:
    for i, line in enumerate(lines):
        words = line.split(";", 1)[0].split()
        if words and words[0].upper() == command:
            return i
    return None


def _ms(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_HALF_UP))


def build_drain(cfg: DrainCfg, start_z: Decimal, m73_p: str | None) -> tuple[list[str], dict]:
    """引き抜きの行（;DRAIN_START〜;DRAIN_END）と内訳。Z は絶対座標（最終層の Z に足した値）。
    step_mm ずつ F speed で上げ、1 回ごとに移動時間 × pause_ratio 止める（distance_mm が step_mm で割り切れなければ最後の 1 回が短い）。
    1 mm を越えるたびに M117（画面の表示）と、m73_p があれば M73 R（残り時間）を出す。M117 の行にはコメントを付けない
    （Klipper は M117 の行をコメントごと表示する）。"""
    dist = Decimal(str(cfg.resin_level_mm)) + Decimal(str(cfg.resin_level_tol_mm)) + Decimal(str(cfg.clear_margin_mm))
    step = Decimal(str(cfg.step_mm))
    speed = Decimal(str(cfg.speed))
    ratio = Decimal(str(cfg.pause_ratio))
    n_full = int(dist // step)
    steps = [step] * n_full
    if dist - step * n_full > 0:
        steps.append(dist - step * n_full)
    moves_ms = [_ms(s / speed * 60000) for s in steps]
    pauses_ms = [_ms(m * ratio) for m in moves_ms]
    drip_total_ms = _ms(Decimal(str(cfg.drip_s)) * 1000)
    chunk_ms = _ms(Decimal(str(cfg.drip_chunk_s)) * 1000)
    drips_ms = [chunk_ms] * (drip_total_ms // chunk_ms)
    if drip_total_ms % chunk_ms:
        drips_ms.append(drip_total_ms % chunk_ms)
    total_ms = sum(moves_ms) + sum(pauses_ms) + drip_total_ms
    end_z = start_z + dist
    d = fmt_mm(dist)

    def progress(remaining_ms: int) -> list[str]:
        if m73_p is None:
            return []
        return [f"{m73_p} R{fmt_float(Decimal(remaining_ms) / 60000, 2)};Set print progress"]

    lines = [
        DRAIN_START,
        f";Drain: Z{fmt_mm(start_z)} -> Z{fmt_mm(end_z)} ({d}mm, {len(steps)} x {fmt_mm(step)}mm at F{fmt_mm(speed)}"
        f" + pause x{fmt_mm(ratio)}), drip {fmt_seconds(drip_total_ms)}s, total {fmt_time_string(total_ms / 1000)}",
        "M1401;UV LED off",
        "G90;Absolute positioning",
    ]
    if cfg.acceleration > 0:
        lines.append(f"M204 S{fmt_mm(Decimal(str(cfg.acceleration)))};Set acceleration")
    lines += [f"M117 Drain 0/{d}mm", *progress(total_ms)]
    elapsed = 0
    done = Decimal(0)
    for s, mv, pz in zip(steps, moves_ms, pauses_ms):
        before = done
        done += s
        elapsed += mv
        lines.append(f"G1 Z{fmt_mm(start_z + done)} F{fmt_mm(speed)};Drain lift +{fmt_mm(done)}mm")
        if int(done) > int(before):
            lines += [f"M117 Drain {fmt_mm(done)}/{d}mm", *progress(total_ms - elapsed)]
        if pz > 0:
            lines.append(f"G4 P{pz};Drain pause")
        elapsed += pz
    lines.append("M117 Drain drip")
    dripped = 0
    for ms in drips_ms:
        dripped += ms
        lines.append(f"G4 P{ms};Drain drip {fmt_seconds(dripped)}/{fmt_seconds(drip_total_ms)}s")
    lines.append(DRAIN_END)
    info = {
        "before": DRAIN_BEFORE,
        "start_z_mm": float(start_z),
        "end_z_mm": float(end_z),
        "distance_mm": float(dist),
        "resin_level_mm": cfg.resin_level_mm,
        "resin_level_tol_mm": cfg.resin_level_tol_mm,
        "clear_margin_mm": cfg.clear_margin_mm,
        "steps": len(steps),
        "step_mm": float(step),
        "last_step_mm": float(steps[-1]) if steps else 0.0,
        "speed": float(speed),
        "move_ms": moves_ms[0] if moves_ms else 0,
        "pause_ms": pauses_ms[0] if pauses_ms else 0,
        "drip_s": drip_total_ms / 1000,
        "total_ms": total_ms,
        "lines": len(lines),
    }
    return lines, info


def insert_drain(doc: GCodeDoc, cfg: DrainCfg, with_m73: bool, warnings: list[str]) -> dict:
    """引き抜きの行を gcode 末尾の PRINT_END の直前に入れる。開始位置は最終層で最後に指令した Z。戻り値は build_drain の内訳。
    PRINT_END が無い（ヒーターを切る前に入れられない）、既に入っている、上げ切った Z が ;MachineZ: を超えるときは GCodeFormatError。"""
    if any(line.strip() == DRAIN_START for line in doc.all_lines()):
        raise GCodeFormatError(f"引き抜き（{DRAIN_START}）が既に入っている")
    at = _find_command(doc.tail, DRAIN_BEFORE)
    if at is None:
        raise GCodeFormatError(f"末尾に {DRAIN_BEFORE} が無いので引き抜きを入れる場所が分からない")
    last = doc.layers[-1]
    start_z = last_commanded_z(last)
    m73_p = None
    if with_m73:
        for line in last.lines:
            m = RE_M73.match(line)
            if m:
                m73_p = m.group(1)
    lines, info = build_drain(cfg, start_z, m73_p)
    machine_z = _header_value(doc.head, "MachineZ")
    if machine_z is None:
        warnings.append(f"ヘッダに ;MachineZ: が無いので、引き抜きの終わり Z{fmt_mm(start_z)} + {info['distance_mm']:g} mm が機械の高さに収まるか確かめていない")
    else:
        try:
            limit = Decimal(machine_z)
        except ArithmeticError:
            limit = None
        if limit is not None and Decimal(str(info["end_z_mm"])) > limit:
            raise GCodeFormatError(f"引き抜きの終わり Z{info['end_z_mm']:g}（最終層 Z{fmt_mm(start_z)} + {info['distance_mm']:g} mm）が ;MachineZ:{machine_z} を超える")
    doc.tail[at:at] = lines
    return info


# ----------------------------------------------------------------------------- M73 / ヘッダ
def update_m73(doc: GCodeDoc, deltas_ms: list[int], tail_ms: int = 0) -> int:
    """各層の M73 R（残り時間 [min]）に、その層以降の露光・待機の増減と、全層の後に足した時間（引き抜き）tail_ms を足す。
    戻り値は書き換えた行数。"""
    remaining = tail_ms
    suffix = [0] * len(deltas_ms)
    for i in range(len(deltas_ms) - 1, -1, -1):
        remaining += deltas_ms[i]
        suffix[i] = remaining
    changed = 0
    for layer in doc.layers:
        for i, line in enumerate(layer.lines):
            m = RE_M73.match(line)
            if not m:
                continue
            r_old = Decimal(m.group(2))
            r_new = r_old + Decimal(suffix[layer.index]) / Decimal(60000)
            if r_new < 0:
                r_new = Decimal(0)
            layer.lines[i] = f"{m.group(1)} R{fmt_float(r_new, 2)}{m.group(3)}"
            changed += 1
    return changed


def _replace_header_value(lines: list[str], key: str, value: str) -> bool:
    prefix = f";{key}:"
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines[i] = prefix + value
            return True
    return False


def _replace_trailer_value(lines: list[str], key: str, value: str) -> bool:
    prefix = f"; {key} = "
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines[i] = prefix + value
            return True
    return False


def _header_value(lines: list[str], key: str) -> str | None:
    prefix = f";{key}:"
    for line in lines:
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return None


def update_header(doc: GCodeDoc, values: list[LayerValues], total_delta_ms: int, first_layer_delta_ms: int) -> dict[str, str]:
    """ヘッダのコメント値を書き直す。規則は UVtools が読み込み時に層から全体値を再計算する
    FileFormat.UpdateGlobalPropertiesFromLayers() と同じ:
      BottomLayerCount   = 露光が層 0 と 0.01 s 超 違う最初の層番号（無ければ 0）
      <Normal 値>        = 通常層（index >= BottomLayerCount）のうち値 > 0 の最後の層の値（無ければ 0）
      Bottom<値>         = 全層のうち値 > 0 の最初の層の値（BottomLayerCount = 0 なら Normal と同じ）
    PrintTime と末尾の estimated printing time は増減分を足す。TransitionLayerCount は触らない（README 参照）。
    戻り値は書き換えた項目。"""
    changed: dict[str, str] = {}
    head = doc.head
    n = len(values)
    bottom_count = 0
    for i in range(1, n):
        if abs(values[i].exposure_ms - values[0].exposure_ms) > 10:
            bottom_count = i
            break

    def last_normal(attr: str) -> int | None:
        for i in range(n - 1, bottom_count - 1, -1):
            v = getattr(values[i], attr)
            if v > 0:
                return v
        return None

    def first_any(attr: str) -> int | None:
        for i in range(n):
            v = getattr(values[i], attr)
            if v > 0:
                return v
        return None

    def put(key: str, ms: int | None, fallback_zero: bool) -> None:
        if ms is None:
            if not fallback_zero:
                return
            ms = 0
        text = fmt_seconds(ms)
        if _replace_header_value(head, key, text):
            changed[key] = text

    if _replace_header_value(head, "BottomLayerCount", str(bottom_count)):
        changed["BottomLayerCount"] = str(bottom_count)
    normal_exp = last_normal("exposure_ms")
    normal_before = last_normal("before_cure_ms")
    normal_after = last_normal("after_cure_ms")
    normal_lift = last_normal("after_lift_ms")
    put("ExposureTime", normal_exp, False)
    put("WaitTimeBeforeCure", normal_before, True)
    put("WaitTimeAfterCure", normal_after, True)
    put("WaitTimeAfterLift", normal_lift, True)
    if bottom_count == 0:
        put("BottomExposureTime", normal_exp, False)
        put("BottomWaitTimeBeforeCure", normal_before, True)
        put("BottomWaitTimeAfterCure", normal_after, True)
        put("BottomWaitTimeAfterLift", normal_lift, True)
    else:
        put("BottomExposureTime", first_any("exposure_ms"), False)
        put("BottomWaitTimeBeforeCure", first_any("before_cure_ms"), True)
        put("BottomWaitTimeAfterCure", first_any("after_cure_ms"), True)
        put("BottomWaitTimeAfterLift", first_any("after_lift_ms"), True)

    pt = _header_value(head, "PrintTime")
    if pt is not None:
        try:
            new_pt = Decimal(pt) + Decimal(total_delta_ms) / 1000
        except ArithmeticError:
            new_pt = None
        if new_pt is not None:
            text = fmt_float(new_pt, 2)
            _replace_header_value(head, "PrintTime", text)
            changed["PrintTime"] = text
            text2 = fmt_time_string(float(new_pt))
            if _replace_trailer_value(doc.tail, "estimated printing time", text2):
                changed["estimated printing time"] = text2
    for line in doc.tail:
        prefix = "; estimated first layer printing time = "
        if line.startswith(prefix):
            old = parse_time_string(line[len(prefix):])
            if old is not None:
                text3 = fmt_time_string(old + first_layer_delta_ms / 1000)
                _replace_trailer_value(doc.tail, "estimated first layer printing time", text3)
                changed["estimated first layer printing time"] = text3
            break
    return changed


# ----------------------------------------------------------------------------- まとめて実行
@dataclass
class GCodeResult:
    data: bytes
    layer_count: int
    newline: str
    exposure_layers_set: int = 0
    wait_layers_set: int = 0
    lift_layers_set: int = 0
    split_lines: int = 0
    layer0_segments: int = 1
    m73_updated: int = 0
    header_changed: dict[str, str] = field(default_factory=dict)
    total_delta_ms: int = 0  # 露光・待機・冷却・リフト・引き抜きの増減の合計（M73 / PrintTime に足した量）
    lift_delta_ms: int = 0   # うちリフト（上昇＋下降のモーター時間）の増減
    accel_lines: int = 0     # 入れた M204（加速度）の行数
    drain: dict | None = None  # 引き抜きの内訳（build_drain）。無効なら None。時間 drain["total_ms"] は total_delta_ms に含む
    warnings: list[str] = field(default_factory=list)
    exposures_ms: list[int] = field(default_factory=list)


def process_gcode(data: bytes, cfg: PostprocessConfig) -> GCodeResult:
    doc = parse_gcode(data)
    res = GCodeResult(data=b"", layer_count=doc.layer_count, newline=doc.newline)
    old_times = [layer_time_ms(l.lines) for l in doc.layers]

    if cfg.exposure.enabled:
        plan = plan_exposures(cfg.exposure, doc.layer_count)
        for i, ms in plan.items():
            set_exposure(doc.layers[i], ms)
        res.exposure_layers_set = len(plan)

    lift_deltas = [0] * doc.layer_count
    if cfg.lift.enabled:
        # 範囲ごとのリフトと待機（待機は範囲に書いた項目だけ）
        lplan = plan_lifts(cfg.lift, doc.layer_count, res.warnings)
        for i, rng in lplan.items():
            res.wait_layers_set += set_waits(doc.layers[i], rng, res.warnings)
            lift_deltas[i] = set_lift(doc.layers[i], rng, res.warnings)
        res.lift_layers_set = len(lplan)
        res.lift_delta_ms = sum(lift_deltas)
        res.accel_lines = set_lift_accelerations(doc, lplan)

    if cfg.thermal.enabled:
        max_ms = int(cfg.thermal.max_exposure_s * 1000)
        cool_ms = int(cfg.thermal.cooling_s * 1000)
        doc.head, n = split_lines(doc.head, max_ms, cool_ms)
        res.split_lines += n
        for layer in doc.layers:
            layer.lines, n = split_lines(layer.lines, max_ms, cool_ms)
            res.split_lines += n
        doc.tail, n = split_lines(doc.tail, max_ms, cool_ms)
        res.split_lines += n
    res.layer0_segments = len(find_exposure_lines(doc.layers[0].lines))

    drain_ms = 0
    if cfg.drain.enabled:
        res.drain = insert_drain(doc, cfg.drain, cfg.gcode.update_m73, res.warnings)
        drain_ms = res.drain["total_ms"]

    new_times = [layer_time_ms(l.lines) for l in doc.layers]
    # 層ごとの増減 = 露光・待機・冷却（G4 / M1400 の差）＋ リフトのモーター時間の差。M73 R と PrintTime に同じ値を足す
    # 引き抜きは全層の後なので、全層の M73 R と PrintTime に足す
    deltas = [n - o + lift for n, o, lift in zip(new_times, old_times, lift_deltas)]
    res.total_delta_ms = sum(deltas) + drain_ms
    if cfg.gcode.update_m73:
        res.m73_updated = update_m73(doc, deltas, drain_ms)
    values = [layer_values(l.lines) for l in doc.layers]
    res.exposures_ms = [v.exposure_ms for v in values]
    if cfg.gcode.update_header:
        res.header_changed = update_header(doc, values, res.total_delta_ms, deltas[0])
    res.data = doc.to_bytes()
    return res
