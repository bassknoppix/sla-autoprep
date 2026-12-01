"""層画像（8 bit グレー PNG）の加工: Erode → マスク乗算 → 段階 Dilate。

ScriptCustomProcessing.cs と同じ演算:
  Erode  : CvInvoke.Erode(mat, mat, 3x3 Rectangle, AnchorCenter, iterations, BorderType.Reflect101)
  Mask   : CvInvoke.Multiply(mat, mask, mat, 1/255)      → 画素 = saturate(round(src * mask / 255))
  Dilate : CvInvoke.Dilate(mat, mat, 3x3 Rectangle, AnchorCenter, iterations, BorderType.Reflect101)
層ごとに独立なので、1 層につき erode → mask → dilate を 1 回の読み書きで済ませる（スクリプトは Erode+Mask を全層、
その後 Dilate を層 3〜19 に掛けるが、層ごとに見れば同じ順・同じ結果）。
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import ImageCfg

KERNEL_3x3 = np.ones((3, 3), dtype=np.uint8)  # ElementShape.Rectangle, Size(3,3)
BYTE_SCALE = 1.0 / 255.0  # EmguExtensions.ByteScale


@dataclass(frozen=True)
class LayerOps:
    """1 層に掛ける処理（回数 0 / mask False は何もしない）。"""
    erode_iterations: int = 0
    apply_mask: bool = False
    dilate_iterations: int = 0

    @property
    def is_noop(self) -> bool:
        return self.erode_iterations == 0 and not self.apply_mask and self.dilate_iterations == 0


def plan_layer_ops(cfg: ImageCfg, layer_count: int) -> list[LayerOps]:
    """各層に掛ける処理を決める。層番号は 0 始まり。end_layer = -1 は最終層。"""
    last = layer_count - 1
    ops = [LayerOps() for _ in range(layer_count)]
    if not cfg.enabled:
        return ops

    def rng(start: int, end: int) -> range:
        e = last if end == -1 else min(end, last)
        return range(start, e + 1)

    erode = [0] * layer_count
    mask = [False] * layer_count
    dilate = [0] * layer_count
    if cfg.erode.enabled and cfg.erode.iterations > 0:
        for i in rng(cfg.erode.start_layer, cfg.erode.end_layer):
            erode[i] = cfg.erode.iterations
    if cfg.mask.enabled:
        for i in rng(cfg.mask.start_layer, cfg.mask.end_layer):
            mask[i] = True
    if cfg.dilate.enabled:
        # スクリプトと同じく、回数は設定の end_layer（最終層で切り詰める前）から数える: end で 1 回、start で end-start+1 回
        for i in rng(cfg.dilate.start_layer, cfg.dilate.end_layer):
            dilate[i] = cfg.dilate.end_layer - i + 1
    for i in range(layer_count):
        ops[i] = LayerOps(erode[i], mask[i], dilate[i])
    return ops


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # ImreadModes.Grayscale
    if mask is None or mask.size == 0:
        raise RuntimeError(f"マスク画像を読めない: {path}")
    return mask


def fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """層と解像度が違えば CvInvoke.Resize（既定 INTER_LINEAR）相当でリサイズ。"""
    if mask.shape[:2] == shape:
        return mask
    h, w = shape
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_ops(img: np.ndarray, ops: LayerOps, mask: np.ndarray | None) -> np.ndarray:
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError(f"層画像は 8 bit グレーを前提: shape={img.shape} dtype={img.dtype}")
    if ops.erode_iterations > 0:
        img = cv2.erode(img, KERNEL_3x3, iterations=ops.erode_iterations, borderType=cv2.BORDER_REFLECT_101)
    if ops.apply_mask:
        if mask is None:
            raise RuntimeError("マスクが読み込まれていない")
        img = cv2.multiply(img, fit_mask(mask, img.shape[:2]), scale=BYTE_SCALE)
    if ops.dilate_iterations > 0:
        img = cv2.dilate(img, KERNEL_3x3, iterations=ops.dilate_iterations, borderType=cv2.BORDER_REFLECT_101)
    return img


def decode_png(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("PNG をデコードできない")
    if img.ndim != 2:
        raise ValueError(f"層 PNG がグレースケールでない (channels={img.shape[2] if img.ndim == 3 else '?'})。Klipper (Mono) を前提")
    if img.dtype != np.uint8:
        raise ValueError(f"層 PNG が 8 bit でない: {img.dtype}")
    return img


def encode_png(img: np.ndarray, compression: int) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok:
        raise RuntimeError("PNG のエンコードに失敗")
    return buf.tobytes()


# ----------------------------------------------------------------------------- 1 層目のベタ塗り
def nonzero_bbox(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """非 0 画素の外接矩形 (x0, y0, x1, y1)（両端を含む px）。非 0 が無ければ None。"""
    rows = np.flatnonzero(img.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(img.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def union_bbox(boxes) -> tuple[int, int, int, int] | None:
    out = None
    for b in boxes:
        if b is None:
            continue
        out = b if out is None else (min(out[0], b[0]), min(out[1], b[1]), max(out[2], b[2]), max(out[3], b[3]))
    return out


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


@dataclass(frozen=True)
class FillPlan:
    """ベタ塗りの矩形と切れ目（px。矩形は両端を含む、切れ目の end は含まない）。"""
    bbox_px: tuple[int, int, int, int]      # 全層の論理和の外接矩形
    rect_px: tuple[int, int, int, int]      # margin を足してクリップした矩形 (x0, y0, x1, y1)
    margin_px: tuple[int, int]              # (x, y)
    cut_axis: str
    cut_position: str                       # "display_center" | "rect_center"
    cut_width_px: int
    cut_start_px: int                       # cut_axis = "x" なら Y の開始行、"y" なら X の開始列（帯 [start, end) の位置。表示座標）
    cut_end_px: int
    cut_applied: bool                       # 帯が矩形と交わる（切れ目が入る）か
    pixel_mm: tuple[float, float]

    def rect_mm(self) -> tuple[float, float, float, float]:
        px, py = self.pixel_mm
        x0, y0, x1, y1 = self.rect_px
        return (x0 * px, y0 * py, (x1 + 1) * px, (y1 + 1) * py)

    def size_mm(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.rect_mm()
        return (x1 - x0, y1 - y0)

    def cut_mm(self) -> tuple[float, float]:
        p = self.pixel_mm[1] if self.cut_axis == "x" else self.pixel_mm[0]
        return (self.cut_start_px * p, self.cut_end_px * p)


def plan_fill(bbox: tuple[int, int, int, int], shape: tuple[int, int], pixel_mm: tuple[float, float],
              margin_mm: float, cut_width_mm: float, cut_axis: str, cut_position: str = "display_center") -> FillPlan:
    """矩形 = bbox を各辺 margin_mm（縦横別に px 換算、四捨五入）広げて画面 (h, w) にクリップ。
    切れ目 = 幅 cut_width_mm（px 換算、四捨五入、最低 1 px。0 なら無し）の帯。位置は
      cut_position = "display_center": 表示領域の中央（cut_axis = "x" なら Y = h/2 px、"y" なら X = w/2 px。連続座標）
      cut_position = "rect_center"   : 矩形の中央（(y0 + y1 + 1) / 2 または (x0 + x1 + 1) / 2）
    帯の開始 = 中央 − 幅/2 を四捨五入（floor(x + 0.5)）。帯が矩形と交わらなければ cut_applied = False（切れ目なし）。"""
    h, w = shape
    px, py = pixel_mm
    mx, my = _round_half_up(margin_mm / px), _round_half_up(margin_mm / py)
    x0, y0, x1, y1 = bbox
    rect = (max(0, x0 - mx), max(0, y0 - my), min(w - 1, x1 + mx), min(h - 1, y1 + my))
    if cut_axis == "x":
        cw = max(1, _round_half_up(cut_width_mm / py))
        center = h / 2 if cut_position == "display_center" else (rect[1] + rect[3] + 1) / 2
        lo, hi = rect[1], rect[3]
    else:
        cw = max(1, _round_half_up(cut_width_mm / px))
        center = w / 2 if cut_position == "display_center" else (rect[0] + rect[2] + 1) / 2
        lo, hi = rect[0], rect[2]
    if cut_width_mm <= 0:
        cw, cs = 0, 0
    else:
        cs = _round_half_up(center - cw / 2)
    applied = cw > 0 and cs <= hi and cs + cw - 1 >= lo
    return FillPlan(bbox_px=bbox, rect_px=rect, margin_px=(mx, my), cut_axis=cut_axis, cut_position=cut_position,
                    cut_width_px=cw, cut_start_px=cs, cut_end_px=cs + cw, cut_applied=applied, pixel_mm=pixel_mm)


def fill_mask(plan: FillPlan, shape: tuple[int, int]) -> np.ndarray:
    """ベタ塗り領域（255）。矩形を塗ってから切れ目（矩形と交わる部分だけ）を 0 にする。"""
    m = np.zeros(shape, np.uint8)
    x0, y0, x1, y1 = plan.rect_px
    m[y0:y1 + 1, x0:x1 + 1] = 255
    if plan.cut_applied:
        if plan.cut_axis == "x":
            m[max(0, plan.cut_start_px):plan.cut_end_px, x0:x1 + 1] = 0
        else:
            m[y0:y1 + 1, max(0, plan.cut_start_px):plan.cut_end_px] = 0
    return m


def cut_band_slices(plan: FillPlan) -> tuple[slice, slice] | None:
    """切れ目の帯（矩形の X / Y 範囲に限る）の (行 slice, 列 slice)。切れ目が入らないなら None。"""
    if not plan.cut_applied:
        return None
    x0, y0, x1, y1 = plan.rect_px
    if plan.cut_axis == "x":
        return slice(max(0, plan.cut_start_px), plan.cut_end_px), slice(x0, x1 + 1)
    return slice(y0, y1 + 1), slice(max(0, plan.cut_start_px), plan.cut_end_px)


def apply_fill(img: np.ndarray, plan: FillPlan, mask: np.ndarray | None = None, cut_through: bool = False) -> tuple[np.ndarray, int, int, int]:
    """層画像にベタ塗り（ラフト）を OR で重ねる。cut_through なら OR の後に切れ目の帯（矩形の X 範囲）の全画素を 0 にする
    （元画像のサポートの足も消える）。(結果, 塗り領域の画素数, 追加された画素数, 切れ目で消した元画素数) を返す。
    mask は fill_mask(plan, shape) を使い回すためのもの（無ければ作る）。"""
    m = fill_mask(plan, img.shape[:2]) if mask is None else mask
    before = int(np.count_nonzero(img))
    out = cv2.bitwise_or(img, m)
    removed = 0
    band = cut_band_slices(plan) if cut_through else None
    if band is not None:
        removed = int(np.count_nonzero(img[band]))
        out[band] = 0
    return out, int(np.count_nonzero(m)), int(np.count_nonzero(out)) - (before - removed), removed


def raft_layer_count(thickness_mm: float | None, layers: int | None, layer_height_mm: float) -> int:
    """ラフトの層数。layers があればそれ、無ければ round(thickness_mm / 層厚)（四捨五入、最低 1）。"""
    if layers is not None:
        return max(1, int(layers))
    assert thickness_mm is not None
    return max(1, _round_half_up(thickness_mm / layer_height_mm))


# ----------------------------------------------------------------------------- ProcessPool 用のワーカー
_W_ZIP: zipfile.ZipFile | None = None
_W_ZIP_PATH: Path | None = None
_W_MASK: np.ndarray | None = None
_W_COMPRESSION = 1


def worker_init(zip_path: str, mask_path: str | None, compression: int) -> None:
    global _W_ZIP, _W_ZIP_PATH, _W_MASK, _W_COMPRESSION
    _W_ZIP_PATH = Path(zip_path)
    _W_ZIP = None
    _W_MASK = load_mask(Path(mask_path)) if mask_path else None
    _W_COMPRESSION = compression


def _zip() -> zipfile.ZipFile:
    global _W_ZIP
    if _W_ZIP is None:
        assert _W_ZIP_PATH is not None
        _W_ZIP = zipfile.ZipFile(_W_ZIP_PATH, "r")
    return _W_ZIP


def worker_layer_bbox(name: str) -> tuple[str, tuple[int, int, int, int] | None, tuple[int, int]]:
    """1 層を zip から読み、非 0 画素の外接矩形を返す（ベタ塗りの 1 パス目）。(entry 名, bbox, (h, w))。"""
    img = decode_png(_zip().read(name))
    return name, nonzero_bbox(img), (int(img.shape[0]), int(img.shape[1]))


def worker_process_layer(task: tuple[str, LayerOps]) -> tuple[str, bytes, tuple[int, int]]:
    """1 層を zip から読み、加工し、PNG に戻す。(entry 名, PNG bytes, (h, w)) を返す。"""
    name, ops = task
    data = _zip().read(name)
    img = decode_png(data)
    shape = (int(img.shape[0]), int(img.shape[1]))
    out = apply_ops(img, ops, _W_MASK)
    return name, encode_png(out, _W_COMPRESSION), shape
