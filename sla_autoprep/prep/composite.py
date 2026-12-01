"""部品 1 個の層画像（型）を配置位置へコピーしてプレートの SL1 を組み立てる。

- 型: 部品 1 個をベッド中央（bed_w/2, bed_h/2）に置いた 3MF を PrusaSlicer でスライスした SL1（サポートあり／なし）。
  本数の検査と置き直しはこの 1 個に対して行い、合格した SL1 を使う。
- 各層の PNG は型の中で非 0 画素の外接矩形（全層の論理和）で切り出し、配置位置へ**画素単位で平行移動**して OR で重ねる。
  画素は X 19 µm、Y 24 µm（縦横別）。位置は画素格子に丸め、丸めた後の mm 座標を返す。
  verify と同じ規約: display_mirror_x = 1 なら列は右から（col = W − x/px_x）、display_mirror_y = 0 なら行は下から（row = H − y/px_y）。
- プレートの SL1 は自前で書く: config.ini / config.json / prusaslicer.ini / サムネイルは型から取り、層数に依存する項目
  （numFast、printTime、usedMaterial、jobDir、fileCreationTimestamp）を更新する。層ファイル名は型と同じ連番規則 <jobDir><NNNNN>.png。
  種類が複数で層数が違うときは最大層数に合わせ、足りない層は空画像。
- メモリ: プレート 1 層は 11520×5120 = 59 MB なので全層を同時に持てない（500 層 ≈ 30 GB）。
  型の読み込みは層ごとに「PNG を展開 → その層の非 0 画素の外接矩形で切り出す → 全層画像を捨てる」を流し、全層の外接矩形が
  決まってから切り出し画像を共通の大きさに広げる。合成は層ごとに「切り出し画像を OR で貼る → PNG に圧縮 → zip に書く」を終えたら
  その層の画像を捨てる。同時に持つ全層画像はワーカー数（`[composite] workers`）に収まる。
"""
from __future__ import annotations

import json
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

from .config import Display


@dataclass
class Template:
    """型（部品 1 個の SL1）。層ごとに切り出した 2 値画像（packbits）を持つ。"""
    key: str
    path: str
    n_layers: int
    center_mm: tuple[float, float]          # 型をスライスしたときの物体の位置（ベッド座標）
    crop: tuple[int, int, int, int]         # (row0, col0, row1, col1) 全層の非 0 画素の外接矩形
    layers: list[np.ndarray | None]         # 層ごとの切り出し画像（bool、crop の大きさ）。None は空の層
    config_ini: str
    config_json: str | None
    prusaslicer_ini: str
    extra: dict[str, bytes] = field(default_factory=dict)   # サムネイルなど
    name_width: int = 5
    seconds: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        return self.crop[2] - self.crop[0], self.crop[3] - self.crop[1]


def _parse_ini(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _bounded_map(fn, items, workers: int):
    """ex.map と違い、同時に投入する仕事を workers × 2 に抑えて順に結果を返す（全層の結果を抱えない）。"""
    items = list(items)
    window = max(1, workers) * 2
    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs, pos = [], 0
        while pos < len(items) or futs:
            while pos < len(items) and len(futs) < window:
                futs.append(ex.submit(fn, items[pos]))
                pos += 1
            yield futs.pop(0).result()


def _decode_crop(z: zipfile.ZipFile, name: str, lock) -> tuple[tuple[int, int], tuple[int, int, int, int] | None, np.ndarray | None]:
    """層 1 枚を展開し、非 0 画素の外接矩形 (r0, c0, r1, c1) とその切り出し（bool）を返す。全層画像はここで捨てる。"""
    with lock:
        data = z.read(name)
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    rows = np.nonzero(im.max(axis=1) > 127)[0]
    if len(rows) == 0:
        return (H, W), None, None
    cols = np.nonzero(im.max(axis=0) > 127)[0]
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1] + 1), int(cols[0]), int(cols[-1] + 1)
    return (H, W), (r0, c0, r1, c1), im[r0:r1, c0:c1] > 127


def read_template(path: str, key: str, center_mm: tuple[float, float], threads: int = 4) -> Template:
    """型の SL1 を読み、全層の非 0 画素の外接矩形で切り出して持つ。層ごとに展開 → 切り出し → 捨てる（全層画像は同時に持たない）。"""
    t0 = time.time()
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if n.lower().endswith(".png") and "thumbnail" not in n.lower())
    cfg = _parse_ini(z.read("config.ini").decode("utf8", "ignore"))
    job = cfg.get("jobDir", "")
    m = re.match(re.escape(job) + r"(\d+)\.png$", names[0]) if names else None
    width = len(m.group(1)) if m else 5
    lock = threading.Lock()
    shape = None
    boxes: list[tuple[int, int, int, int] | None] = []
    crops: list[np.ndarray | None] = []
    r0 = c0 = 10 ** 9
    r1 = c1 = 0
    for sh, box, crop in _bounded_map(lambda n: _decode_crop(z, n, lock), names, threads):
        shape = sh
        boxes.append(box)
        crops.append(crop)
        if box is not None:
            r0, c0, r1, c1 = min(r0, box[0]), min(c0, box[1]), max(r1, box[2]), max(c1, box[3])
    if r1 <= r0 or shape is None:
        raise ValueError(f"{path}: 全層が空")
    layers: list[np.ndarray | None] = []
    for box, crop in zip(boxes, crops):
        if box is None:
            layers.append(None)
            continue
        full = np.zeros((r1 - r0, c1 - c0), bool)
        full[box[0] - r0:box[2] - r0, box[1] - c0:box[3] - c0] = crop
        layers.append(full)
    del crops
    extra = {n: z.read(n) for n in z.namelist() if n not in names and n not in ("config.ini", "config.json", "prusaslicer.ini")}
    cj = z.read("config.json").decode("utf8", "ignore") if "config.json" in z.namelist() else None
    return Template(key=key, path=path, n_layers=len(names), center_mm=center_mm, crop=(int(r0), int(c0), int(r1), int(c1)), layers=layers,
                    config_ini=z.read("config.ini").decode("utf8", "ignore"), config_json=cj,
                    prusaslicer_ini=z.read("prusaslicer.ini").decode("utf8", "ignore"), extra=extra, name_width=width,
                    seconds=time.time() - t0)


def _pixel_to_bed_mm(display: Display, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """画素の中心のベッド座標 [mm]（pixel_shift / verify と同じミラー規約）。"""
    px, py = display.px_x_mm, display.px_y_mm
    x = (display.pixels_x - col - 0.5) * px if display.mirror_x else (col + 0.5) * px
    y = (display.pixels_y - row - 0.5) * py if not display.mirror_y else (row + 0.5) * py
    return x, y


def template_projection(tpl: Template, from_layer: int = 0) -> np.ndarray:
    """型の層 from_layer 以降の論理和（crop の大きさの bool）。"""
    proj = np.zeros(tpl.shape, bool)
    for l in tpl.layers[max(0, from_layer):]:
        if l is not None:
            proj |= l
    return proj


def template_outline(tpl: Template, display: Display, from_layer: int = 0, simplify_mm: float = 0.02):
    """型の層 from_layer 以降の投影の外形を、物体の原点（型の中心 center_mm）基準の mm のポリゴンで返す（画素が無ければ None）。
    配置で「サポートと他の本体の間隔」を見る外形。画素の縁まで（半画素）広げ、simplify_mm で間引く。"""
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union
    proj = template_projection(tpl, from_layer)
    if not proj.any():
        return None
    cs, _ = cv2.findContours(proj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cx, cy = tpl.center_mm
    polys = []
    for c in cs:
        pts = c.reshape(-1, 2).astype(float)
        x, y = _pixel_to_bed_mm(display, pts[:, 0] + tpl.crop[1], pts[:, 1] + tpl.crop[0])
        if len(pts) < 3:
            polys.append(Polygon([(xx - cx, yy - cy) for xx, yy in zip(x, y)]).buffer(1e-6) if len(pts) > 1 else
                         Polygon([(x[0] - cx, y[0] - cy)] * 3).buffer(1e-6))
            continue
        polys.append(Polygon(zip(x - cx, y - cy)).buffer(0))
    u = unary_union(polys).buffer(max(display.px_x_mm, display.px_y_mm) / 2, join_style=2)
    if simplify_mm:
        u = u.simplify(simplify_mm, preserve_topology=True)
    if isinstance(u, MultiPolygon):
        u = MultiPolygon([g for g in u.geoms if g.area > 0])
    return u


def check_copy_clearance(with_sup: dict[str, Template], bodies: dict[str, Template], items: list[dict], display: Display,
                         gap_mm: float, from_layer: dict[str, int]) -> dict:
    """コピー同士の干渉を型の画素で確かめる（配置とは独立の実測）。各コピーのサポート込みの投影（with_sup の層 from_layer[key] 以降）の輪郭と、
    他のコピーの本体の投影（bodies の全層）の輪郭の最小距離 [mm]（縦横別画素）。gap_mm − 1 画素 未満の組を violations に入れる。
    items = [dict(name, key, drow, dcol)]（compose_plate の placements と同じ画素のずれ）。"""
    from scipy.spatial import cKDTree
    px, py = display.px_x_mm, display.px_y_mm
    tol = max(px, py)
    t0 = time.time()

    def contours(mask, r0, c0):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return np.zeros((0, 2))
        pts = np.concatenate([c.reshape(-1, 2) for c in cs]).astype(float)
        return np.stack([(pts[:, 0] + c0) * px, (pts[:, 1] + r0) * py], axis=1)

    sup_c, body_c = {}, {}
    for key in with_sup:
        ts, tb = with_sup[key], bodies[key]
        sup_c[key] = contours(template_projection(ts, from_layer.get(key, 0)), ts.crop[0], ts.crop[1])
        body_c[key] = contours(template_projection(tb), tb.crop[0], tb.crop[1])
    copies = []
    for it in items:
        d = np.array([it["dcol"] * px, it["drow"] * py])
        s, b = sup_c[it["key"]] + d, body_c[it["key"]] + d
        copies.append(dict(name=it["name"], sup=s, body=b, tree=cKDTree(b) if len(b) else None,
                           sb=(s[:, 0].min(), s[:, 1].min(), s[:, 0].max(), s[:, 1].max()) if len(s) else None,
                           bb=(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()) if len(b) else None))
    best, viol, checked = None, [], 0
    reach = gap_mm + 1.0
    for a in copies:
        if a["sb"] is None:
            continue
        for b in copies:
            if a is b or b["bb"] is None:
                continue
            sa, bb = a["sb"], b["bb"]
            if sa[0] > bb[2] + reach or bb[0] > sa[2] + reach or sa[1] > bb[3] + reach or bb[1] > sa[3] + reach:
                continue
            checked += 1
            dd, _ = b["tree"].query(a["sup"], k=1)
            d = float(dd.min())
            if best is None or d < best[0]:
                best = (d, a["name"], b["name"])
            if d < gap_mm - tol:
                viol.append(dict(a=a["name"], b=b["name"], distance_mm=round(d, 3)))
    viol.sort(key=lambda v: v["distance_mm"])
    return dict(gap_mm=gap_mm, tolerance_mm=tol, pairs_checked=checked, min_mm=None if best is None else round(best[0], 3),
                nearest=None if best is None else [best[1], best[2]], violations=viol, seconds=time.time() - t0)


def pixel_shift(display: Display, from_mm: tuple[float, float], to_mm: tuple[float, float]) -> tuple[int, int, tuple[float, float]]:
    """from_mm（型の位置）から to_mm へ動かす画素のずれ (drow, dcol) と、画素格子に丸めた後の実際の位置 (x, y) [mm]。"""
    dx, dy = to_mm[0] - from_mm[0], to_mm[1] - from_mm[1]
    nx, ny = int(round(dx / display.px_x_mm)), int(round(dy / display.px_y_mm))
    dcol = -nx if display.mirror_x else nx
    drow = ny if display.mirror_y else -ny
    return drow, dcol, (from_mm[0] + nx * display.px_x_mm, from_mm[1] + ny * display.px_y_mm)


def _paste(canvas: np.ndarray, img: np.ndarray, r0: int, c0: int) -> None:
    """img（bool）を canvas（bool か uint8）の (r0, c0) に OR で貼る（はみ出しは切る）。uint8 の canvas には 255 を書く。"""
    H, W = canvas.shape
    h, w = img.shape
    rs, cs = max(r0, 0), max(c0, 0)
    re_, ce = min(r0 + h, H), min(c0 + w, W)
    if re_ <= rs or ce <= cs:
        return
    sub = img[rs - r0:re_ - r0, cs - c0:ce - c0]
    if canvas.dtype == np.bool_:
        canvas[rs:re_, cs:ce] |= sub
    else:
        canvas[rs:re_, cs:ce][sub] = 255


def _config_ini_for(tpl: Template, job: str, n_layers: int, copies: int) -> tuple[str, str | None]:
    """型の config.ini / config.json を、プレートの層数・ジョブ名に合わせて書き換える。"""
    cfg = _parse_ini(tpl.config_ini)
    n_slow = int(cfg.get("numSlow", "0") or 0)
    scale = copies
    repl = {"jobDir": job, "numFast": str(max(n_layers - n_slow, 0)),
            "fileCreationTimestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d at %H:%M:%S UTC")}
    try:
        repl["printTime"] = f"{float(cfg.get('printTime', 0)) * n_layers / max(tpl.n_layers, 1):.6f}"
        repl["usedMaterial"] = f"{float(cfg.get('usedMaterial', 0)) * scale:.6f}"
    except ValueError:
        pass
    lines = []
    for line in tpl.config_ini.splitlines():
        k = line.split("=", 1)[0].strip() if "=" in line else None
        lines.append(f"{k} = {repl[k]}" if k in repl else line)
    ini = "\n".join(lines) + "\n"
    cj = None
    if tpl.config_json:
        try:
            d = json.loads(tpl.config_json)
            d["jobDir"] = job
            d["numFast"] = int(repl["numFast"])
            d["fileCreationTimestamp"] = repl["fileCreationTimestamp"]
            if "printTime" in repl:
                d["printTime"] = float(repl["printTime"])
                d["usedMaterial"] = float(repl["usedMaterial"])
            cj = json.dumps(d, indent=4)
        except ValueError:
            cj = None
    return ini, cj


@dataclass
class CompositeResult:
    output: str
    n_layers: int
    placements: list[dict]       # name, key, x_mm, y_mm（丸め後）, drow, dcol
    seconds: float


def compose_plate(output: str, display: Display, templates: dict[str, Template], items: list[dict], job: str,
                  threads: int = 4) -> CompositeResult:
    """items = [dict(name, key, x, y), ...]（x, y は物体原点のベッド座標 mm）。型を配置位置へ平行移動して OR し、SL1 を書く。
    層はストリーム処理: 貼る → PNG に圧縮 → zip に書く を終えた層は捨てる。同時に持つ全層画像は threads（ワーカー数）枚まで。"""
    t0 = time.time()
    H, W = display.pixels_y, display.pixels_x
    # 層数は、このプレートに載っている型だけで決める（載っていない背の高い型に合わせると上に空の層ができる）。
    # config.ini / prusaslicer.ini は載っている型のうち templates の順で最初のもの（検査はこの型に渡した浮かせ高さと照合する）
    keys_used = {it["key"] for it in items}
    used = [t for k, t in templates.items() if k in keys_used] or list(templates.values())
    tpl0 = used[0]
    n_layers = max(t.n_layers for t in used)
    placements = []
    for it in items:
        tpl = templates[it["key"]]
        drow, dcol, (xr, yr) = pixel_shift(display, tpl.center_mm, (it["x"], it["y"]))
        placements.append(dict(name=it["name"], key=it["key"], x_mm=xr, y_mm=yr, drow=drow, dcol=dcol,
                               row0=tpl.crop[0] + drow, col0=tpl.crop[1] + dcol))
    cfg_ini, cfg_json = _config_ini_for(tpl0, job, n_layers, len(items))
    width = tpl0.name_width

    def render(i: int) -> tuple[str, bytes]:
        canvas = np.zeros((H, W), np.uint8)          # 1 層 59 MB。uint8 で作って 255 を書き、そのまま PNG にする（bool → uint8 の複製を作らない）
        for pl in placements:
            tpl = templates[pl["key"]]
            if i < tpl.n_layers and tpl.layers[i] is not None:
                _paste(canvas, tpl.layers[i], pl["row0"], pl["col0"])
        ok, buf = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        del canvas
        if not ok:
            raise RuntimeError("PNG の書き出しに失敗")
        return f"{job}{i:0{width}d}.png", buf.tobytes()

    with zipfile.ZipFile(output, "w", zipfile.ZIP_STORED) as z:
        z.writestr("config.ini", cfg_ini)
        if cfg_json:
            z.writestr("config.json", cfg_json)
        z.writestr("prusaslicer.ini", tpl0.prusaslicer_ini)
        for n, data in tpl0.extra.items():
            z.writestr(n, data)
        for name, data in _bounded_map(render, range(n_layers), threads):
            z.writestr(name, data)
    return CompositeResult(output=output, n_layers=n_layers, placements=placements, seconds=time.time() - t0)
