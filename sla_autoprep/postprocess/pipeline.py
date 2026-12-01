"""Klipper (Mono) zip の読み書きと並列実行のまとめ。"""
from __future__ import annotations

import json
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import gcode as gc
from .config import PostprocessConfig, effective_erode
from .images import (FillPlan, LayerOps, apply_fill, decode_png, encode_png, fill_mask, plan_fill, plan_layer_ops, raft_layer_count,
                     union_bbox, worker_init, worker_layer_bbox, worker_process_layer)

RE_LAYER_PNG = re.compile(r"^(\d+)\.png$")
RE_VALIDATE = re.compile(r"MSLA_DISPLAY_VALIDATE RESOLUTION=(\d+),(\d+)")
RE_PIXEL = re.compile(r"MSLA_DISPLAY_VALIDATE [^\r\n]*PIXEL=([\d.]+),([\d.]+)")
RE_LAYER_HEIGHT = re.compile(r"^;LayerHeight:([\d.]+)\s*$", re.M)


class ZipFormatError(ValueError):
    pass


@dataclass
class ZipLayout:
    gcode_name: str
    layer_names: list[str]  # 1.png .. N.png の順
    other_names: list[str]  # .klipper, preview*.png など（元の順）
    order: list[str]        # 元の zip の全 entry 順


def inspect_zip(zf: zipfile.ZipFile) -> ZipLayout:
    names = zf.namelist()
    gcodes = [n for n in names if n.endswith(".gcode")]
    if len(gcodes) != 1:
        raise ZipFormatError(f".gcode が {len(gcodes)} 個ある（1 個を前提）: {gcodes}")
    if not any(n.endswith(".klipper") for n in names):
        raise ZipFormatError(".klipper マーカーが無い（UVtools の Klipper zip ではない）")
    layers: dict[int, str] = {}
    for n in names:
        m = RE_LAYER_PNG.match(n)
        if m:
            layers[int(m.group(1))] = n
    if not layers:
        raise ZipFormatError("層 PNG (1.png ..) が無い")
    count = max(layers)
    missing = [i for i in range(1, count + 1) if i not in layers]
    if missing or 0 in layers:
        raise ZipFormatError(f"層 PNG が 1..N の連番でない（欠け: {missing[:5]}{'...' if len(missing) > 5 else ''}, 0.png: {0 in layers}）")
    layer_names = [layers[i] for i in range(1, count + 1)]
    layer_set = set(layer_names)
    others = [n for n in names if n not in layer_set and n != gcodes[0]]
    return ZipLayout(gcode_name=gcodes[0], layer_names=layer_names, other_names=others, order=names)


@dataclass
class Summary:
    input: str
    output: str
    config: str | None
    layer_count: int
    resolution: tuple[int, int]  # (width, height)
    newline: str
    image_layers_processed: int
    exposure_layers_set: int
    wait_layers_set: int
    lift_layers_set: int
    split_lines: int
    layer0_segments: int
    m73_updated: int
    header_changed: dict[str, str]
    total_delta_s: float  # 露光・待機・冷却・リフト・引き抜きの増減の合計（M73 R / PrintTime に足した量）
    lift_delta_s: float   # うちリフト（モーター時間）の増減
    accel_lines: int      # 入れた M204（加速度）の行数
    workers: int
    seconds_images: float
    seconds_total: float
    warnings: list[str] = field(default_factory=list)
    exposures_ms_first_layers: list[int] = field(default_factory=list)
    first_layer_fill: dict | None = None  # ラフト（ベタ塗り）の層範囲、矩形（mm / px）、切れ目、画素数（fill_summary）。無効なら None
    seconds_fill: float = 0.0             # ラフトの増分（全層の bbox 収集 ＋ ラフト層の書き直し）
    drain: dict | None = None             # 印刷終了時の引き抜き（開始・終わりの Z、回数、時間など。gcode.build_drain）。無効なら None
    erode: dict | None = None             # 掛けた Erode（px、層の範囲）。画像処理か Erode が無効なら None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def fill_summary(plan: FillPlan, layer: int, n_layers: int, layer_height_mm: float, fill_pixels: int,
                 added_per_layer: list[int], removed_per_layer: list[int], cut_through: bool, seconds: float) -> dict:
    x0, y0, x1, y1 = plan.rect_mm()
    w, h = plan.size_mm()
    c0, c1 = plan.cut_mm()
    return {
        "layer": layer,
        "layers": n_layers,
        "layer_range": [layer, layer + n_layers - 1],
        "layer_height_mm": layer_height_mm,
        "thickness_mm": round(n_layers * layer_height_mm, 4),
        "pixel_mm": list(plan.pixel_mm),
        "bbox_px": list(plan.bbox_px),
        "margin_px": list(plan.margin_px),
        "rect_px": list(plan.rect_px),
        "rect_mm": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
        "size_mm": [round(w, 3), round(h, 3)],
        "cut": {"axis": plan.cut_axis, "position": plan.cut_position, "applied": plan.cut_applied,
                "width_px": plan.cut_width_px, "start_px": plan.cut_start_px, "end_px": plan.cut_end_px,
                "width_mm": round(c1 - c0, 4), "start_mm": round(c0, 3), "end_mm": round(c1, 3), "center_mm": round((c0 + c1) / 2, 3),
                "through_existing": cut_through,
                "removed_pixels": sum(removed_per_layer),          # 切れ目で消した元画素（サポートの足）の合計
                "removed_pixels_per_layer": list(removed_per_layer)},
        "fill_pixels": fill_pixels,                 # 1 層あたりの塗り領域（全ラフト層で同じ矩形）
        "added_pixels": sum(added_per_layer),       # 全ラフト層で追加された画素の合計（= 出力の非 0 − 入力の非 0 + 消した元画素）
        "added_pixels_per_layer": list(added_per_layer),
        "seconds": round(seconds, 2),
    }


def fill_text(s: dict) -> str:
    r = s["rect_mm"]
    p = s["rect_px"]
    c = s["cut"]
    where = "表示" if c["position"] == "display_center" else "矩形"
    axis = f"X 方向（{where}の Y 中央）" if c["axis"] == "x" else f"Y 方向（{where}の X 中央）"
    band = f"{c['start_px']}〜{c['end_px'] - 1} px ({c['start_mm']:.2f}〜{c['end_mm']:.2f} mm, 中心 {c['center_mm']:.2f} mm)"
    if c["width_px"] <= 0:
        cut = "切れ目なし (cut_width_mm = 0)"
    elif c["applied"]:
        cut = f"切れ目 {axis} 幅 {c['width_px']} px ({c['width_mm']:.3f} mm) {band}"
        cut += f", 切れ目で消した元画素 {c['removed_pixels']} px（足）" if c["through_existing"] else "（ラフト部分だけ切る。元画素は残す）"
    else:
        cut = f"切れ目なし（帯 {band} が矩形と交わらない）"
    lr = s["layer_range"]
    return (f"ラフト 層 {lr[0]}〜{lr[1]} ({s['layers']} 層 = {s['thickness_mm']:.2f} mm): 矩形 X {r[0]:.2f}〜{r[2]:.2f} mm × Y {r[1]:.2f}〜{r[3]:.2f} mm "
            f"({s['size_mm'][0]:.2f}×{s['size_mm'][1]:.2f} mm, px {p[0]}〜{p[2]} × {p[1]}〜{p[3]}), {cut}, "
            f"塗り {s['fill_pixels']} px/層 (追加 合計 {s['added_pixels']} px), {s['seconds']}s")


def drain_text(d: dict) -> str:
    return (f"引き抜き（{d['before']} の前）: Z{d['start_z_mm']:g} → Z{d['end_z_mm']:g}（{d['distance_mm']:g} mm = {d['steps']} 回 × {d['step_mm']:g} mm を F{d['speed']:g}、"
            f"1 回ごとに {d['pause_ms'] / 1000:g} s 停止）、液切り {d['drip_s']:g} s、計 {d['total_ms'] / 60000:.1f} 分")


def run(
    input_zip: str | Path,
    output_zip: str | Path,
    cfg: PostprocessConfig,
    workers: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Summary:
    t0 = time.perf_counter()
    input_zip = Path(input_zip)
    output_zip = Path(output_zip)
    if input_zip.resolve() == output_zip.resolve():
        raise ValueError("入力と出力に同じファイルは指定できない")
    say = log or (lambda s: None)
    nworkers = workers or cfg.workers

    with zipfile.ZipFile(input_zip, "r") as zin:
        layout = inspect_zip(zin)
        layer_count = len(layout.layer_names)
        say(f"入力: {input_zip}  層数 {layer_count}  gcode {layout.gcode_name}")

        # --- gcode
        gres = gc.process_gcode(zin.read(layout.gcode_name), cfg)
        if gres.layer_count != layer_count:
            raise ZipFormatError(f"gcode の層数 {gres.layer_count} と PNG の枚数 {layer_count} が違う")
        for w in gres.warnings:
            say(f"警告: {w}")

        # --- 解像度（層 1 と MSLA_DISPLAY_VALIDATE）
        first = decode_png(zin.read(layout.layer_names[0]))
        height, width = int(first.shape[0]), int(first.shape[1])
        m = RE_VALIDATE.search(gres.data.decode("utf-8", "replace"))
        if m and (int(m.group(1)), int(m.group(2))) != (width, height):
            gres.warnings.append(f"MSLA_DISPLAY_VALIDATE の解像度 {m.group(1)}x{m.group(2)} と層 PNG {width}x{height} が違う")
            say(f"警告: {gres.warnings[-1]}")

        # --- ラフト（1 層目のベタ塗りを数層に拡張）: 1 パス目で全層（入力画像）の非 0 画素の外接矩形を集める
        fill_plan: FillPlan | None = None
        fill_names: dict[str, int] = {}   # ラフト層の entry 名 → 層番号
        fill_layers = 0
        layer_height_mm = 0.0
        seconds_fill = 0.0
        ff = cfg.first_layer_fill
        if ff.enabled:
            t_fill = time.perf_counter()
            if ff.layer >= layer_count:
                raise ZipFormatError(f"first_layer_fill.layer = {ff.layer} が層数 {layer_count} 以上")
            gtext = gres.data.decode("utf-8", "replace")
            mp = RE_PIXEL.search(gtext)
            if not mp:
                raise ZipFormatError("gcode に MSLA_DISPLAY_VALIDATE ... PIXEL=x,y が無いので画素寸法が分からない（first_layer_fill に必要）")
            pixel_mm = (float(mp.group(1)), float(mp.group(2)))
            mh = RE_LAYER_HEIGHT.search(gtext)
            if ff.thickness_mm is not None and not mh:
                raise ZipFormatError("gcode に ;LayerHeight: が無いので first_layer_fill.thickness_mm から層数を決められない（layers で指定する）")
            layer_height_mm = float(mh.group(1)) if mh else 0.0
            fill_layers = raft_layer_count(ff.thickness_mm, ff.layers, layer_height_mm)
            if ff.layer + fill_layers > layer_count:
                gres.warnings.append(f"ラフト {fill_layers} 層（層 {ff.layer}〜{ff.layer + fill_layers - 1}）が層数 {layer_count} を超えるので最終層まで")
                say(f"警告: {gres.warnings[-1]}")
                fill_layers = layer_count - ff.layer
            with ProcessPoolExecutor(max_workers=max(1, min(nworkers, layer_count)), initializer=worker_init,
                                     initargs=(str(input_zip), None, cfg.image.png_compression)) as ex:
                boxes = []
                for name, box, shape in ex.map(worker_layer_bbox, layout.layer_names, chunksize=4):
                    if shape != (height, width):
                        raise ZipFormatError(f"{name} の解像度 {shape[1]}x{shape[0]} が層 1 と違う")
                    boxes.append(box)
            union = union_bbox(boxes)
            if union is None:
                gres.warnings.append("全層が空（非 0 画素なし）なのでラフトを塗らない")
                say(f"警告: {gres.warnings[-1]}")
            else:
                fill_plan = plan_fill(union, (height, width), pixel_mm, ff.margin_mm, ff.cut_width_mm, ff.cut_axis, ff.cut_position)
                fill_names = {layout.layer_names[i]: i for i in range(ff.layer, ff.layer + fill_layers)}
                if ff.cut_width_mm > 0 and not fill_plan.cut_applied:
                    c0, c1 = fill_plan.cut_mm()
                    r = fill_plan.rect_mm()
                    rr = (r[1], r[3]) if ff.cut_axis == "x" else (r[0], r[2])
                    gres.warnings.append(
                        f"ラフト（層 {ff.layer}〜{ff.layer + fill_layers - 1}）の矩形（{'Y' if ff.cut_axis == 'x' else 'X'} {rr[0]:.2f}〜{rr[1]:.2f} mm）が切れ目の帯"
                        f"（{c0:.2f}〜{c1:.2f} mm、{fill_plan.cut_start_px}〜{fill_plan.cut_end_px - 1} px）と交わらないので切れ目を入れない")
                    say(f"警告: {gres.warnings[-1]}")
            seconds_fill += time.perf_counter() - t_fill

        # --- 層画像
        ops = plan_layer_ops(cfg.image, layer_count)
        todo = [(layout.layer_names[i], ops[i]) for i in range(layer_count) if not ops[i].is_noop]
        say(f"画像処理する層: {len(todo)} / {layer_count}  並列 {nworkers}")
        t_img = time.perf_counter()
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_zip.with_name(output_zip.name + ".part")
        mask_path = str(cfg.image.mask.path) if (cfg.image.enabled and cfg.image.mask.enabled and cfg.image.mask.path) else None
        fill_result: dict | None = None
        fill_mask_img = fill_mask(fill_plan, (height, width)) if fill_plan is not None else None
        fill_pixels = int((fill_mask_img > 0).sum()) if fill_mask_img is not None else 0
        added_per_layer: dict[int, int] = {}
        removed_per_layer: dict[int, int] = {}

        def write_layer(zout: zipfile.ZipFile, name: str, png: bytes) -> None:
            """層 PNG を書く。ラフト層は（Erode などの加工済みでも無加工でも）**画像処理の後に**ここで OR して書き直す
            （矩形の縁は縮まず、切れ目の幅も保たれる）。cut_through_existing なら OR の後に帯の全画素を 0 にする（足も消す）。"""
            nonlocal seconds_fill
            if fill_plan is not None and name in fill_names:
                t = time.perf_counter()
                img, _, n_added, n_removed = apply_fill(decode_png(png), fill_plan, fill_mask_img, ff.cut_through_existing)
                png = encode_png(img, cfg.image.png_compression)
                seconds_fill += time.perf_counter() - t
                added_per_layer[fill_names[name]] = n_added
                removed_per_layer[fill_names[name]] = n_removed
            zout.writestr(name, png)

        try:
            with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                # 元の順序を保つ: 層 PNG 以外 → 層 PNG（UVtools は .klipper, gcode, preview, 1.png.. の順で書く）
                for name in layout.order:
                    if name == layout.gcode_name:
                        zout.writestr(name, gres.data)
                    elif name in layout.other_names:
                        zout.writestr(name, zin.read(name))
                results: dict[str, bytes] = {}
                if todo:
                    with ProcessPoolExecutor(
                        max_workers=max(1, min(nworkers, len(todo))),
                        initializer=worker_init,
                        initargs=(str(input_zip), mask_path, cfg.image.png_compression),
                    ) as ex:
                        # map は投入順に結果を返すので、層の順に書きながら加工対象だけ結果を取り出す
                        pending = iter(ex.map(worker_process_layer, todo, chunksize=2))
                        todo_names = {name for name, _ in todo}
                        done = 0
                        for name in layout.layer_names:
                            if name in todo_names:
                                rname, png, shape = next(pending)
                                assert rname == name
                                if shape != (height, width):
                                    raise ZipFormatError(f"{name} の解像度 {shape[1]}x{shape[0]} が層 1 と違う")
                                write_layer(zout, name, png)
                                done += 1
                            else:
                                write_layer(zout, name, zin.read(name))
                        assert done == len(todo)
                else:
                    for name in layout.layer_names:
                        write_layer(zout, name, zin.read(name))
            tmp_out.replace(output_zip)
        except BaseException:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
        t_img_end = time.perf_counter()
        if fill_plan is not None:
            assert len(added_per_layer) == fill_layers
            order = sorted(added_per_layer)
            fill_result = fill_summary(fill_plan, ff.layer, fill_layers, layer_height_mm, fill_pixels,
                                       [added_per_layer[i] for i in order], [removed_per_layer[i] for i in order],
                                       ff.cut_through_existing, seconds_fill)

    summary = Summary(
        input=str(input_zip),
        output=str(output_zip),
        config=str(cfg.source) if cfg.source else None,
        layer_count=layer_count,
        resolution=(width, height),
        newline="CRLF" if gres.newline == "\r\n" else "LF",
        image_layers_processed=len(todo),
        exposure_layers_set=gres.exposure_layers_set,
        wait_layers_set=gres.wait_layers_set,
        lift_layers_set=gres.lift_layers_set,
        split_lines=gres.split_lines,
        layer0_segments=gres.layer0_segments,
        m73_updated=gres.m73_updated,
        header_changed=gres.header_changed,
        total_delta_s=gres.total_delta_ms / 1000,
        lift_delta_s=gres.lift_delta_ms / 1000,
        accel_lines=gres.accel_lines,
        workers=nworkers,
        seconds_images=round(t_img_end - t_img, 2),
        seconds_total=round(time.perf_counter() - t0, 2),
        warnings=list(gres.warnings),
        exposures_ms_first_layers=gres.exposures_ms[:24],
        first_layer_fill=fill_result,
        seconds_fill=round(seconds_fill, 2),
        drain=gres.drain,
        erode=(dict(px=cfg.image.erode.iterations, start_layer=cfg.image.erode.start_layer, end_layer=cfg.image.erode.end_layer)
               if effective_erode(cfg) > 0 else None),
    )
    if fill_result is not None:
        say(fill_text(fill_result))
    if gres.drain is not None:
        say(drain_text(gres.drain))
    say(
        f"完了: {output_zip}  画像 {summary.seconds_images}s / 合計 {summary.seconds_total}s  "
        f"露光 {summary.exposure_layers_set} 層, 待機 {summary.wait_layers_set} 層, リフト {summary.lift_layers_set} 層 (時間 {summary.lift_delta_s:+.1f}s, M204 {summary.accel_lines} 行), "
        f"分割 {summary.split_lines} 行 (層 0: {summary.layer0_segments} 分割), "
        f"M73 {summary.m73_updated} 行, 時間増減 {summary.total_delta_s:+.1f}s"
        + (f", ラフト {fill_result['layers']} 層 ({summary.seconds_fill}s)" if fill_result is not None else "")
    )
    return summary
