"""postprocess.toml の読み込みと検証。

設定は TOML（Python 3.11+ の tomllib）。各ステップは enabled = false で止められる。
層番号はすべて 0 始まり（層 0 = 1.png）。end_layer に -1 を書くと最終層を指す。
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    pass


def _get(table: Mapping[str, Any], key: str, default: Any, typ: type | tuple[type, ...], where: str) -> Any:
    v = table.get(key, default)
    if typ is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"{where}.{key} は数値で指定する: {v!r}")
        return float(v)
    if typ is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f"{where}.{key} は整数で指定する: {v!r}")
        return int(v)
    if typ is bool:
        if not isinstance(v, bool):
            raise ConfigError(f"{where}.{key} は true / false で指定する: {v!r}")
        return v
    if typ is str:
        if not isinstance(v, str):
            raise ConfigError(f"{where}.{key} は文字列で指定する: {v!r}")
        return v
    return v


@dataclass(frozen=True)
class ErodeCfg:
    enabled: bool = True
    start_layer: int = 3
    end_layer: int = -1
    iterations: int = 1


@dataclass(frozen=True)
class MaskCfg:
    enabled: bool = True
    path: Path | None = None
    start_layer: int = 3
    end_layer: int = -1


@dataclass(frozen=True)
class DilateCfg:
    enabled: bool = True
    start_layer: int = 3
    end_layer: int = 19


@dataclass(frozen=True)
class ImageCfg:
    enabled: bool = True
    erode: ErodeCfg = field(default_factory=ErodeCfg)
    mask: MaskCfg = field(default_factory=MaskCfg)
    dilate: DilateCfg = field(default_factory=DilateCfg)
    png_compression: int = 6


@dataclass(frozen=True)
class FirstLayerExposureCfg:
    """層 0（1.png）だけの露光。bottom_layers / transition / normal より優先する。
    節が無ければ無効（従来どおり層 0 も bottom_layers などで決まる）。"""
    enabled: bool = False
    time_s: float = 120.0


@dataclass(frozen=True)
class BottomExposureCfg:
    enabled: bool = True
    end_layer: int = 2
    time_s: float = 120.0


@dataclass(frozen=True)
class TransitionCfg:
    enabled: bool = True
    start_layer: int = 1
    end_layer: int = 10
    from_s: float = 120.0
    to_s: float = 16.0


@dataclass(frozen=True)
class NormalExposureCfg:
    enabled: bool = True
    time_s: float = 16.0


@dataclass(frozen=True)
class ExposureCfg:
    enabled: bool = True
    overlap_priority: str = "bottom"  # "bottom" | "transition"
    first_layer: FirstLayerExposureCfg = field(default_factory=FirstLayerExposureCfg)
    bottom_layers: BottomExposureCfg = field(default_factory=BottomExposureCfg)
    transition: TransitionCfg = field(default_factory=TransitionCfg)
    normal: NormalExposureCfg = field(default_factory=NormalExposureCfg)


@dataclass(frozen=True)
class ThermalCfg:
    enabled: bool = True
    max_exposure_s: float = 16.0
    cooling_s: float = 16.0


@dataclass(frozen=True)
class LiftRangeCfg:
    """層 start_layer〜end_layer（-1 = 最終層）のリフトと待機。height_mm は層の Z からの上昇量、速度は G1 の F 値（mm/min）。
    加速度は M204 S の値（mm/s²。上昇 / 下降の G1 の直前に、直前に出した値と違うときだけ入れる。0 = 入れない）。
    待機は G4 P<ms>;Wait after lift / before cure / after cure の秒数（None = 触らない、0 = 待たない（行を消す））。"""
    start_layer: int
    end_layer: int
    height_mm: float
    lift_speed: float
    retract_speed: float
    lift_acceleration: float = 0.0
    retract_acceleration: float = 0.0
    wait_after_lift_s: float | None = None    # 上がりきった所（Z Lift の後）
    wait_before_cure_s: float | None = None   # 下降の後、露光の前
    wait_after_cure_s: float | None = None    # 露光の後


# 既定: 層 0 = 15 mm、層 1〜19 = 12 mm、層 20〜最終 = 8 mm、上昇・下降とも F10
# 加速度: 全層 上昇・下降とも M204 S1
# 待機（元の後処理の値）: 層 0〜19 = 5 / 30 / 10 s（現行 ScriptCustomProcessing.cs）、
# 層 20〜最終 = 0.5 / 12 / 0.5 s（Chitubox の .goo ヘッダ）。並びは 上で待つ / 露光前 / 露光後
DEFAULT_LIFT_RANGES: tuple[LiftRangeCfg, ...] = (
    LiftRangeCfg(0, 0, 15.0, 10.0, 10.0, 1.0, 1.0, wait_after_lift_s=5.0, wait_before_cure_s=30.0, wait_after_cure_s=10.0),
    LiftRangeCfg(1, 19, 12.0, 10.0, 10.0, 1.0, 1.0, wait_after_lift_s=5.0, wait_before_cure_s=30.0, wait_after_cure_s=10.0),
    LiftRangeCfg(20, -1, 8.0, 10.0, 10.0, 1.0, 1.0, wait_after_lift_s=0.5, wait_before_cure_s=12.0, wait_after_cure_s=0.5),
)

LIFT_WAIT_KEYS = ("wait_after_lift_s", "wait_before_cure_s", "wait_after_cure_s")


@dataclass(frozen=True)
class LiftCfg:
    enabled: bool = True
    ranges: tuple[LiftRangeCfg, ...] = DEFAULT_LIFT_RANGES


@dataclass(frozen=True)
class FirstLayerFillCfg:
    """ラフト（1 層目のベタ塗りを数層に拡張）: 全層の論理和の外接矩形を margin_mm 広げた矩形を層 layer〜layer+N−1 に OR で重ね、
    表示中央に幅 cut_width_mm の切れ目（cut_axis 方向に走る帯）を全ラフト層に入れる。
    N は thickness_mm / 層厚（gcode の ;LayerHeight:、四捨五入、最低 1）か layers のどちらか一方で指定。
    画素寸法は gcode の MSLA_DISPLAY_VALIDATE PIXEL= から取る。"""
    enabled: bool = True
    layer: int = 0                      # ラフトの最初の層（0 始まり）
    thickness_mm: float | None = 0.5    # ラフトの厚さ [mm] → 層数 = round(thickness_mm / 層厚)
    layers: int | None = None           # ラフトの層数（thickness_mm の代わりに直接指定。両方書くとエラー）
    margin_mm: float = 5.0
    cut_width_mm: float = 0.5
    cut_axis: str = "x"   # "x": 帯は X 方向（画像の長辺方向）に走り、幅は Y 方向。"y": その逆
    cut_position: str = "display_center"  # "display_center": 表示領域の中央（Y 122.88/2 = 61.44 mm）に固定。"rect_center": ベタ塗り矩形の中央
    cut_through_existing: bool = True     # true: ラフト層では帯（矩形の X 範囲）の全画素を 0 にする（サポートの足も消す）。false: ラフト部分だけ切る
    shape: str = "bbox"   # 今は "bbox"（外接矩形）のみ


@dataclass(frozen=True)
class DrainCfg:
    """印刷終了時の引き抜き: 最終層の後、gcode 末尾の PRINT_END の直前で、加温したレジンから部品を
    ゆっくり引き上げて液を落とす（PRINT_END はヒーターを切って 10 mm/s で上げるので、その前に済ませる）。
    最終層の Z から distance_mm = resin_level_mm + resin_level_tol_mm + clear_margin_mm だけ、step_mm ずつ F speed で上げ、
    1 回ごとに移動と pause_ratio 倍の時間止める。上げ切ったら drip_s 止めて液を槽へ落とす（drip_chunk_s ごとに分ける）。
    節が無ければ無効。有効にするなら液面の深さ（resin_level_mm / resin_level_tol_mm）は設定ファイルに必ず書く。"""
    enabled: bool = False
    resin_level_mm: float = 30.0       # FEP から液面まで [mm]（30 ± 5）
    resin_level_tol_mm: float = 5.0
    clear_margin_mm: float = 5.0       # 液面の最大から部品の先端が離れる余裕 [mm]（仮）
    step_mm: float = 0.5               # 1 回の移動量 [mm]（仮。中止・一時停止は 1 回の移動と停止が終わってから効く）
    speed: float = 1.0                 # 引き抜きの G1 F [mm/min]
    pause_ratio: float = 1.0           # 1 回の停止 = 移動時間 × pause_ratio（1.0 = F1 の 2 倍の時間）
    drip_s: float = 300.0              # 上げ切った後の液切り [s]（仮）
    drip_chunk_s: float = 60.0         # 液切りの G4 を分ける長さ [s]
    acceleration: float = 1.0          # 引き抜きの前に入れる M204 S [mm/s²]（0 = 入れない）

    @property
    def distance_mm(self) -> float:
        return self.resin_level_mm + self.resin_level_tol_mm + self.clear_margin_mm


@dataclass(frozen=True)
class GCodeCfg:
    update_header: bool = True
    update_m73: bool = True


@dataclass(frozen=True)
class RunCfg:
    workers: int = 0  # 0 = CPU 数


@dataclass(frozen=True)
class PostprocessConfig:
    image: ImageCfg = field(default_factory=ImageCfg)
    exposure: ExposureCfg = field(default_factory=ExposureCfg)
    lift: LiftCfg = field(default_factory=LiftCfg)
    first_layer_fill: FirstLayerFillCfg = field(default_factory=FirstLayerFillCfg)
    thermal: ThermalCfg = field(default_factory=ThermalCfg)
    drain: DrainCfg = field(default_factory=DrainCfg)
    gcode: GCodeCfg = field(default_factory=GCodeCfg)
    run: RunCfg = field(default_factory=RunCfg)
    source: Path | None = None

    def validate(self) -> None:
        im = self.image
        if im.erode.iterations < 0:
            raise ConfigError("image.erode.iterations は 0 以上")
        if not 0 <= im.png_compression <= 9:
            raise ConfigError("image.png_compression は 0〜9")
        for name, (s, e) in {
            "image.erode": (im.erode.start_layer, im.erode.end_layer),
            "image.mask": (im.mask.start_layer, im.mask.end_layer),
            "image.dilate": (im.dilate.start_layer, im.dilate.end_layer),
            "exposure.transition": (self.exposure.transition.start_layer, self.exposure.transition.end_layer),
        }.items():
            if s < 0:
                raise ConfigError(f"{name}.start_layer は 0 以上")
            if e != -1 and e < s:
                raise ConfigError(f"{name}.end_layer ({e}) は start_layer ({s}) 以上か -1")
        if im.enabled and im.mask.enabled:
            if im.mask.path is None:
                raise ConfigError("image.mask.path が未指定（mask を使わないなら image.mask.enabled = false）")
            if not im.mask.path.is_file():
                raise ConfigError(f"マスク画像が見つからない: {im.mask.path}")
        ex = self.exposure
        if ex.overlap_priority not in ("bottom", "transition"):
            raise ConfigError('exposure.overlap_priority は "bottom" か "transition"')
        if ex.first_layer.enabled and ex.first_layer.time_s <= 0:
            raise ConfigError("exposure.first_layer.time_s は 0 より大きい値")
        if ex.bottom_layers.end_layer < -1:
            raise ConfigError("exposure.bottom_layers.end_layer は 0 以上か -1")
        for name, v in {
            "exposure.bottom_layers.time_s": ex.bottom_layers.time_s,
            "exposure.transition.from_s": ex.transition.from_s,
            "exposure.transition.to_s": ex.transition.to_s,
            "exposure.normal.time_s": ex.normal.time_s,
            "thermal.max_exposure_s": self.thermal.max_exposure_s,
        }.items():
            if v <= 0:
                raise ConfigError(f"{name} は 0 より大きい値")
        if self.thermal.cooling_s < 0:
            raise ConfigError("thermal.cooling_s は 0 以上")
        if self.run.workers < 0:
            raise ConfigError("run.workers は 0 以上（0 = CPU 数）")
        validate_lift_ranges(self.lift.ranges)
        ff = self.first_layer_fill
        if ff.layer < 0:
            raise ConfigError("first_layer_fill.layer は 0 以上")
        if ff.thickness_mm is not None and ff.layers is not None:
            raise ConfigError("first_layer_fill.thickness_mm と layers はどちらか一方だけ指定する")
        if ff.thickness_mm is None and ff.layers is None:
            raise ConfigError("first_layer_fill.thickness_mm か layers のどちらかを指定する")
        if ff.thickness_mm is not None and ff.thickness_mm <= 0:
            raise ConfigError("first_layer_fill.thickness_mm は 0 より大きい値")
        if ff.layers is not None and ff.layers < 1:
            raise ConfigError("first_layer_fill.layers は 1 以上")
        if ff.margin_mm < 0:
            raise ConfigError("first_layer_fill.margin_mm は 0 以上")
        if ff.cut_width_mm < 0:
            raise ConfigError("first_layer_fill.cut_width_mm は 0 以上（0 なら切れ目なし）")
        if ff.cut_axis not in ("x", "y"):
            raise ConfigError('first_layer_fill.cut_axis は "x" か "y"')
        if ff.cut_position not in ("display_center", "rect_center"):
            raise ConfigError('first_layer_fill.cut_position は "display_center" か "rect_center"')
        if ff.shape != "bbox":
            raise ConfigError('first_layer_fill.shape は "bbox" のみ対応')
        dr = self.drain
        if dr.enabled:
            for name, v in {"drain.resin_level_mm": dr.resin_level_mm, "drain.step_mm": dr.step_mm,
                            "drain.speed": dr.speed, "drain.drip_chunk_s": dr.drip_chunk_s}.items():
                if v <= 0:
                    raise ConfigError(f"{name} は 0 より大きい値")
            for name, v in {"drain.resin_level_tol_mm": dr.resin_level_tol_mm, "drain.clear_margin_mm": dr.clear_margin_mm,
                            "drain.pause_ratio": dr.pause_ratio, "drain.drip_s": dr.drip_s,
                            "drain.acceleration": dr.acceleration}.items():
                if v < 0:
                    raise ConfigError(f"{name} は 0 以上")

    @property
    def workers(self) -> int:
        return self.run.workers or (os.cpu_count() or 1)


def validate_lift_ranges(ranges: tuple[LiftRangeCfg, ...]) -> None:
    """各範囲の値と、範囲どうしの重なりを検査する（重なりはエラー。隙間は実行時に警告）。"""
    for k, r in enumerate(ranges):
        where = f"lift.ranges[{k}]"
        if r.start_layer < 0:
            raise ConfigError(f"{where}.start_layer は 0 以上")
        if r.end_layer != -1 and r.end_layer < r.start_layer:
            raise ConfigError(f"{where}.end_layer ({r.end_layer}) は start_layer ({r.start_layer}) 以上か -1")
        if r.height_mm <= 0:
            raise ConfigError(f"{where}.height_mm は 0 より大きい値")
        if r.lift_speed <= 0 or r.retract_speed <= 0:
            raise ConfigError(f"{where}.lift_speed / retract_speed は 0 より大きい値")
        if r.lift_acceleration < 0 or r.retract_acceleration < 0:
            raise ConfigError(f"{where}.lift_acceleration / retract_acceleration は 0 以上（0 = M204 を入れない）")
        for key in LIFT_WAIT_KEYS:
            v = getattr(r, key)
            if v is not None and v < 0:
                raise ConfigError(f"{where}.{key} は 0 以上（0 = 待たない。書かなければ触らない）")
    order = sorted(range(len(ranges)), key=lambda k: ranges[k].start_layer)
    for a, b in zip(order, order[1:]):
        ra, rb = ranges[a], ranges[b]
        if ra.end_layer == -1 or ra.end_layer >= rb.start_layer:
            ea = "最終層" if ra.end_layer == -1 else str(ra.end_layer)
            eb = "最終層" if rb.end_layer == -1 else str(rb.end_layer)
            raise ConfigError(
                f"lift.ranges が重なっている: [{a}] 層 {ra.start_layer}〜{ea} と [{b}] 層 {rb.start_layer}〜{eb}"
            )


def _lift_ranges_from(lf: Mapping[str, Any]) -> tuple[LiftRangeCfg, ...]:
    if "ranges" not in lf:
        return DEFAULT_LIFT_RANGES
    raw = lf["ranges"]
    if not isinstance(raw, list) or not all(isinstance(x, Mapping) for x in raw):
        raise ConfigError("lift.ranges は [[lift.ranges]] の配列で書く")
    out: list[LiftRangeCfg] = []
    for k, r in enumerate(raw):
        where = f"lift.ranges[{k}]"
        for key in ("start_layer", "height_mm", "lift_speed", "retract_speed"):
            if key not in r:
                raise ConfigError(f"{where}.{key} が無い（start_layer / height_mm / lift_speed / retract_speed は必須）")
        out.append(LiftRangeCfg(
            start_layer=_get(r, "start_layer", 0, int, where),
            end_layer=_get(r, "end_layer", -1, int, where),
            height_mm=_get(r, "height_mm", 0.0, float, where),
            lift_speed=_get(r, "lift_speed", 0.0, float, where),
            retract_speed=_get(r, "retract_speed", 0.0, float, where),
            lift_acceleration=_get(r, "lift_acceleration", 0.0, float, where),
            retract_acceleration=_get(r, "retract_acceleration", 0.0, float, where),
            **{key: _get(r, key, 0.0, float, where) if key in r else None for key in LIFT_WAIT_KEYS},
        ))
    return tuple(out)


def _resolve(path_str: str, base: Path | None) -> Path:
    p = Path(path_str).expanduser()
    if not p.is_absolute() and base is not None:
        p = base / p
    return p.resolve()


def from_dict(d: Mapping[str, Any], base_dir: Path | None = None, source: Path | None = None) -> PostprocessConfig:
    """TOML を dict にしたものから設定を組み立てる。相対パスは base_dir（通常は toml のあるディレクトリ）基準。"""
    im = d.get("image", {})
    er = im.get("erode", {})
    mk = im.get("mask", {})
    dl = im.get("dilate", {})
    mask_path = mk.get("path")
    image = ImageCfg(
        enabled=_get(im, "enabled", True, bool, "image"),
        png_compression=_get(im, "png_compression", 6, int, "image"),
        erode=ErodeCfg(
            enabled=_get(er, "enabled", True, bool, "image.erode"),
            start_layer=_get(er, "start_layer", 3, int, "image.erode"),
            end_layer=_get(er, "end_layer", -1, int, "image.erode"),
            iterations=_get(er, "iterations", 1, int, "image.erode"),
        ),
        mask=MaskCfg(
            enabled=_get(mk, "enabled", True, bool, "image.mask"),
            path=_resolve(_get(mk, "path", "", str, "image.mask"), base_dir) if mask_path else None,
            start_layer=_get(mk, "start_layer", 3, int, "image.mask"),
            end_layer=_get(mk, "end_layer", -1, int, "image.mask"),
        ),
        dilate=DilateCfg(
            enabled=_get(dl, "enabled", True, bool, "image.dilate"),
            start_layer=_get(dl, "start_layer", 3, int, "image.dilate"),
            end_layer=_get(dl, "end_layer", 19, int, "image.dilate"),
        ),
    )
    ex = d.get("exposure", {})
    fl = ex.get("first_layer")
    if fl is not None and not isinstance(fl, Mapping):
        raise ConfigError("exposure.first_layer は [exposure.first_layer] の節で書く（enabled / time_s）")
    bl = ex.get("bottom_layers", {})
    tr = ex.get("transition", {})
    nm = ex.get("normal", {})
    exposure = ExposureCfg(
        enabled=_get(ex, "enabled", True, bool, "exposure"),
        overlap_priority=_get(ex, "overlap_priority", "bottom", str, "exposure"),
        # 層 0 だけの露光: 節が無ければ無効、節があれば enabled の既定は true（[drain] と同じ流儀）
        first_layer=FirstLayerExposureCfg(enabled=False) if fl is None else FirstLayerExposureCfg(
            enabled=_get(fl, "enabled", True, bool, "exposure.first_layer"),
            time_s=_get(fl, "time_s", 120.0, float, "exposure.first_layer"),
        ),
        bottom_layers=BottomExposureCfg(
            enabled=_get(bl, "enabled", True, bool, "exposure.bottom_layers"),
            end_layer=_get(bl, "end_layer", 2, int, "exposure.bottom_layers"),
            time_s=_get(bl, "time_s", 120.0, float, "exposure.bottom_layers"),
        ),
        transition=TransitionCfg(
            enabled=_get(tr, "enabled", True, bool, "exposure.transition"),
            start_layer=_get(tr, "start_layer", 1, int, "exposure.transition"),
            end_layer=_get(tr, "end_layer", 10, int, "exposure.transition"),
            from_s=_get(tr, "from_s", 120.0, float, "exposure.transition"),
            to_s=_get(tr, "to_s", 16.0, float, "exposure.transition"),
        ),
        normal=NormalExposureCfg(
            enabled=_get(nm, "enabled", True, bool, "exposure.normal"),
            time_s=_get(nm, "time_s", 16.0, float, "exposure.normal"),
        ),
    )
    if "wait" in d:
        # 待機は層の範囲ごとにリフトと一緒に書く（[wait] の end_layer と lift.ranges の境界を手で揃えなくてよいように）
        raise ConfigError("[wait] / [wait.rest] は廃止した。待機は [[lift.ranges]] の各範囲に wait_after_lift_s / wait_before_cure_s / "
                          "wait_after_cure_s で書く（[wait] の before_cure_s → wait_before_cure_s など。書かない項目は gcode の値のまま）")
    lf = d.get("lift", {})
    lift = LiftCfg(enabled=_get(lf, "enabled", True, bool, "lift"), ranges=_lift_ranges_from(lf))
    ff = d.get("first_layer_fill", {})
    # thickness_mm と layers: 両方無ければ thickness_mm = 0.5。layers だけ書けば thickness_mm は無しになる
    if "layers" in ff and "thickness_mm" not in ff:
        thickness = None
    else:
        thickness = _get(ff, "thickness_mm", 0.5, float, "first_layer_fill")
    first_layer_fill = FirstLayerFillCfg(
        enabled=_get(ff, "enabled", True, bool, "first_layer_fill"),
        layer=_get(ff, "layer", 0, int, "first_layer_fill"),
        thickness_mm=thickness,
        layers=_get(ff, "layers", None, int, "first_layer_fill") if "layers" in ff else None,
        margin_mm=_get(ff, "margin_mm", 5.0, float, "first_layer_fill"),
        cut_width_mm=_get(ff, "cut_width_mm", 0.5, float, "first_layer_fill"),
        cut_axis=_get(ff, "cut_axis", "x", str, "first_layer_fill"),
        cut_position=_get(ff, "cut_position", "display_center", str, "first_layer_fill"),
        cut_through_existing=_get(ff, "cut_through_existing", True, bool, "first_layer_fill"),
        shape=_get(ff, "shape", "bbox", str, "first_layer_fill"),
    )
    th = d.get("thermal", {})
    thermal = ThermalCfg(
        enabled=_get(th, "enabled", True, bool, "thermal"),
        max_exposure_s=_get(th, "max_exposure_s", 16.0, float, "thermal"),
        cooling_s=_get(th, "cooling_s", 16.0, float, "thermal"),
    )
    dr = d.get("drain")
    if dr is None:
        drain = DrainCfg(enabled=False)
    else:
        enabled = _get(dr, "enabled", True, bool, "drain")
        if enabled:
            for key in ("resin_level_mm", "resin_level_tol_mm"):
                if key not in dr:
                    raise ConfigError(f"drain.{key} が無い（液面の深さは設定ファイルに必ず書く。使わないなら drain.enabled = false）")
        drain = DrainCfg(
            enabled=enabled,
            resin_level_mm=_get(dr, "resin_level_mm", 30.0, float, "drain"),
            resin_level_tol_mm=_get(dr, "resin_level_tol_mm", 5.0, float, "drain"),
            clear_margin_mm=_get(dr, "clear_margin_mm", 5.0, float, "drain"),
            step_mm=_get(dr, "step_mm", 0.5, float, "drain"),
            speed=_get(dr, "speed", 1.0, float, "drain"),
            pause_ratio=_get(dr, "pause_ratio", 1.0, float, "drain"),
            drip_s=_get(dr, "drip_s", 300.0, float, "drain"),
            drip_chunk_s=_get(dr, "drip_chunk_s", 60.0, float, "drain"),
            acceleration=_get(dr, "acceleration", 1.0, float, "drain"),
        )
    gc = d.get("gcode", {})
    gcode = GCodeCfg(
        update_header=_get(gc, "update_header", True, bool, "gcode"),
        update_m73=_get(gc, "update_m73", True, bool, "gcode"),
    )
    rn = d.get("run", {})
    run = RunCfg(workers=_get(rn, "workers", 0, int, "run"))
    cfg = PostprocessConfig(image=image, exposure=exposure, lift=lift, first_layer_fill=first_layer_fill,
                            thermal=thermal, drain=drain, gcode=gcode, run=run, source=source)
    cfg.validate()
    return cfg


def with_erode(cfg: PostprocessConfig, iterations: int) -> PostprocessConfig:
    """Erode の回数 [px] だけ差し替えた設定（--erode）。0 なら Erode しない。層の範囲は設定ファイルのまま。"""
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ConfigError(f"Erode は 0 以上の整数: {iterations!r}")
    er = replace(cfg.image.erode, enabled=iterations > 0, iterations=iterations)
    return replace(cfg, image=replace(cfg.image, erode=er))


def effective_erode(cfg: PostprocessConfig) -> int:
    """実際に掛かる Erode の回数 [px]（画像処理か Erode が無効なら 0）。"""
    im = cfg.image
    return im.erode.iterations if (im.enabled and im.erode.enabled) else 0


def load_config(path: str | os.PathLike[str]) -> PostprocessConfig:
    p = Path(path).resolve()
    with open(p, "rb") as f:
        d = tomllib.load(f)
    return from_dict(d, base_dir=p.parent, source=p)
