"""STL の読み込みと、層ごとの断面（shapely ポリゴン）の取得。

- 部品は PrusaSlicer の 3MF の座標系に合わせ、外接箱の中心を原点に寄せる（単一ボリュームの物体はこの座標で読まれる）。
- 断面は trimesh の section_multiplane で各層の中央高さ（z0 + (i + 0.5) * layer_height）を切る。
  PrusaSlicer も層の中央で切るので層番号が一致する。PrusaSlicer の PNG（11520×5120、500 層）を
  使わないのは、配置前の部品単体の解析であり、ベクトルの断面なら面積が厳密で非正方画素の補正も要らないため。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union


def load_part(path: str) -> trimesh.Trimesh:
    """STL を読み、外接箱の中心を原点に寄せて返す（回転はしない）。"""
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"{path}: メッシュが読めない")
    m.apply_translation(-m.bounds.mean(axis=0))
    return m


def footprint(mesh: trimesh.Trimesh) -> Polygon | MultiPolygon:
    """真上から見た外形（サポート・ラフトを含まない本体の XY 投影）。

    全三角形の XY 投影の和集合（閉じたメッシュなら影と一致する）。trimesh の projected は、薄い部品で
    面積を大きく取りこぼすことがあり、配置が実物より狭い外形で詰めて本体どうしが重なった。"""
    tri = np.asarray(mesh.triangles)[:, :, :2]
    d1, d2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    tri = tri[0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) > 1e-12]   # 真横を向いた面（投影の面積 0）は除く
    if len(tri) == 0:
        raise ValueError("投影が空")
    p = unary_union(shapely.polygons(tri))
    if not p.is_valid:
        p = p.buffer(0)
    # 三角形の継ぎ目に残る数値誤差の穴（1e-30 mm² 程度）を除く。実在の穴（ring の内側など）は残す
    polys = [Polygon(g.exterior, [h for h in g.interiors if Polygon(h).area > 1e-6]) for g in getattr(p, "geoms", [p])]
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def _clean(polys: list[Polygon]) -> list[Polygon]:
    out: list[Polygon] = []
    for p in polys:
        if p.is_empty or p.area <= 0:
            continue
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            continue
        if isinstance(p, MultiPolygon):
            out.extend(q for q in p.geoms if q.area > 0)
        elif isinstance(p, Polygon):
            out.append(p)
    return out


def _components(polys: list[Polygon]) -> list[Polygon]:
    """重なる・接するポリゴンを合体して、XY で連結な成分（島）ごとのポリゴンにする。"""
    if not polys:
        return []
    u = unary_union(polys)
    if isinstance(u, Polygon):
        return [u] if u.area > 0 else []
    if isinstance(u, MultiPolygon):
        return [g for g in u.geoms if g.area > 0]
    return []


@dataclass
class LayerStack:
    """部品単体の層ごとの断面。layers[i] は層 i（下端 z0 + i*lh）の連結成分（島）のポリゴン。"""
    z0: float
    layer_height: float
    layers: list[list[Polygon]]

    def __len__(self) -> int:
        return len(self.layers)

    def z_bottom(self, i: int) -> float:
        return self.z0 + i * self.layer_height


def slice_layers(mesh: trimesh.Trimesh, layer_height: float) -> LayerStack:
    """各層の中央高さで断面を取り、島ごとのポリゴンにする。"""
    z0, z1 = float(mesh.bounds[0, 2]), float(mesh.bounds[1, 2])
    n = max(1, int(np.ceil((z1 - z0) / layer_height - 1e-9)))
    heights = z0 + (np.arange(n) + 0.5) * layer_height
    secs = mesh.section_multiplane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], heights)
    layers: list[list[Polygon]] = []
    for s in secs:
        if s is None:
            layers.append([])
            continue
        layers.append(_components(_clean(list(s.polygons_full))))
    return LayerStack(z0=z0, layer_height=layer_height, layers=layers)


def stack_from_polygons(polys_per_layer: list[list[Polygon]], layer_height: float = 0.05, z0: float = 0.0) -> LayerStack:
    """テスト用: ポリゴンの並びから LayerStack を作る。"""
    return LayerStack(z0=z0, layer_height=layer_height, layers=[_components(_clean(list(p))) for p in polys_per_layer])


def stack_from_images(images: list[np.ndarray], pixel_mm: float = 1.0, layer_height: float = 0.05) -> LayerStack:
    """テスト用: 小さな 2 値画像（行 = y、列 = x）の並びから LayerStack を作る。画素 1 つを pixel_mm 角の正方形にする。"""
    from shapely.geometry import box

    layers = []
    for img in images:
        a = np.asarray(img).astype(bool)
        ys, xs = np.nonzero(a)
        cells = [box(x * pixel_mm, y * pixel_mm, (x + 1) * pixel_mm, (y + 1) * pixel_mm) for y, x in zip(ys, xs)]
        layers.append(_components(cells))
    return LayerStack(z0=0.0, layer_height=layer_height, layers=layers)
