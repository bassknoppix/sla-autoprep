"""サポート先端の球。

Chitubox の先端は「直径 0.6 mm の接触球（部品に 0.3 mm 食い込む）の後ろが 0.33 mm にくびれ、そこから広がる」形で、
くびれが外すときの折れ点になる。PrusaSlicer 2.9.6 の先端（SupportTreeMesher.cpp `pinhead()`）は小球（半径 front/2）と
大球（半径 pillar/2）を両方に接する円錐でつなぐだけで首を作れない。そこで

  * 各サポート点に直径 `tip_ball_diameter_mm`（0.6）の球を**部品の形状として**付け足す（manifold3d で和集合）。
    球の中心 = 計画点 + n·(r − depth)（n は外向き法線、depth = `tip_ball_depth_mm` の食い込み。0.3 = r なら中心が部品表面）。
  * PrusaSlicer に渡すサポート点は球の表面に置き直し、先端径 `head_front_diameter_mm`（0.35）で生やす。付け位置は `tip_attach`:
      "normal"（既定）: 元の面の外向き法線の延長上の点（中心 + n·r）。球面のその点の法線は元の面の法線と同じなので、
                PrusaSlicer の先端（点の法線方向に伸びる）は球を付ける前と同じ向きに出る。平らな下面では bottom と同じ。
      "bottom": 球の最下点（中心 − r·ẑ）。法線が真下を向く点なので先端が球の中心の真下に真っ直ぐ出る（斜面でも向きは面に依らない）。
  * 3MF の座標系: 物体は外接箱の中心が原点。球で外接箱が広がると原点がずれるので、和集合メッシュを
    その外接箱の中心に寄せ直し、点も同じだけずらす。build item の平行移動は部品がベッド上で同じ位置に留まるように補正する。
  * 浮かせ高さ: PrusaSlicer は物体の最下点を浮かせ高さに置くので、球が部品より下に `protrusion_mm` 突き出す分だけ
    `support_object_elevation`（と branchingsupport_）を減らして渡し、部品の最下面を従来どおり elevation_mm に保つ。
  * サポートなしスライス（検査用）・島の計算・配置は元の部品（球なし）で行う。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import trimesh

from .config import SupportCfg

# 層の境界から外すための持ち上げ [mm]。PrusaSlicer は頂点を float32 で持つので、物体の上端が層の境界にちょうど乗る（knob: 4.7 + 18.3 = 23.0）と
# 1 層少なくスライスされ、層数から求める実測の浮かせ高さが 4.95 になった。浮かせ高さに足して境界から外す（部品の最下面は 5.0005 mm）。
# PrusaSlicer の SLA は物体の下端（− 浮かせ高さ）から層の格子を作るので、部品を切る高さは浮かせ高さの端数ぶん（0.0005 + 突き出しの端数）だけ
# サポートなしスライス（物体はベッド直置き）とずれる。斜面の縁の 1 画素の差分はこのずれと float の誤差で出るもので、検査側（verify の木の判定）で除く。
LAYER_EPS_MM = 0.0005


@dataclass
class TipBalls:
    mesh: trimesh.Trimesh           # 部品 ∪ 全球。外接箱の中心が原点
    shift: np.ndarray               # 和集合の外接箱の中心（元の部品座標）。部品座標 p → 和集合メッシュ座標 p − shift
    centers: np.ndarray             # (N, 3) 球の中心（元の部品座標）
    normals: np.ndarray             # (N, 3) 計画点の外向き法線
    bottoms: np.ndarray             # (N, 3) 球の最下点（元の部品座標）。tip_attach = "bottom" で PrusaSlicer に渡す点
    normal_points: np.ndarray       # (N, 3) 球面上で元の面の法線の延長上の点（中心 + n·r、元の部品座標）。tip_attach = "normal" で渡す点
    radius_mm: float
    protrusion_mm: float            # 部品の最下面から和集合の最下点までの突き出し（≥ 0）。浮かせ高さの補正量
    faces: int                      # 和集合の面数
    attach: str = "normal"          # "normal" / "bottom"

    @property
    def attach_points(self) -> np.ndarray:
        """PrusaSlicer に渡す点（元の部品座標）。"""
        return self.normal_points if self.attach == "normal" else self.bottoms

    @property
    def points_for_slicer(self) -> np.ndarray:
        """和集合メッシュ座標（3MF に書く座標）の付け位置の点。"""
        return self.attach_points - self.shift

    def item_offset(self, rot_deg: float) -> tuple[float, float]:
        """build item の平行移動に足す量。部品座標の原点が和集合座標では +shift にあるので、回転 rot の後に shift を足す。"""
        c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
        return float(self.shift[0] * c - self.shift[1] * s), float(self.shift[0] * s + self.shift[1] * c)

    def elevation_for_slicer(self, elevation_mm: float) -> float:
        """PrusaSlicer に渡す浮かせ高さ: 突き出し分を引き、0.001 mm に丸め（SL1 の設定は 6 桁）、LAYER_EPS_MM 足す。"""
        return round(elevation_mm - self.protrusion_mm, 3) + LAYER_EPS_MM


def outward_normals(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """各点に最も近い面の法線（外向き）。面法線が内向きなら（少し動かした点がメッシュの内側に入るなら）反転する。"""
    import trimesh.proximity as prox
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 3))
    _, _, tid = prox.closest_point(mesh, pts)
    n = np.asarray(mesh.face_normals[tid], float).copy()
    if mesh.is_watertight:
        try:
            inside = mesh.contains(pts + n * 0.05)
            n[inside] *= -1
        except Exception:
            pass
    return n


def ball_centers(points: np.ndarray, normals: np.ndarray, radius_mm: float, depth_mm: float) -> np.ndarray:
    """中心 = 点 + n·(r − depth)（n は外向き法線）。depth = r なら中心が表面、depth < r なら中心は表面より外側で、球は表面から
    depth だけ食い込む（n は外向き法線）。"""
    return np.asarray(points, float) + np.asarray(normals, float) * (radius_mm - depth_mm)


def ball_bottoms(centers: np.ndarray, radius_mm: float) -> np.ndarray:
    out = np.asarray(centers, float).copy()
    out[:, 2] -= radius_mm
    return out


def ball_normal_points(centers: np.ndarray, normals: np.ndarray, radius_mm: float) -> np.ndarray:
    """球面上で元の面の外向き法線の延長上の点（中心 + n·r）。この点での球面の法線は n に一致する。"""
    n = np.asarray(normals, float)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return np.asarray(centers, float) + n * radius_mm


def _sphere(center, radius: float, segments: int) -> trimesh.Trimesh:
    s = trimesh.creation.uv_sphere(radius=radius, count=[max(4, segments // 2), max(8, segments)])
    s.apply_translation(center)
    return s


def add_tip_balls(mesh: trimesh.Trimesh, points: np.ndarray, cfg: SupportCfg, normals: np.ndarray | None = None) -> TipBalls:
    """部品 mesh（外接箱の中心が原点）と計画点 points（部品座標）から、部品 ∪ 球 のメッシュと置き直した点を作る。"""
    r = cfg.tip_ball_diameter_mm / 2.0
    pts = np.asarray(points, float).reshape(-1, 3)
    if normals is None:
        normals = outward_normals(mesh, pts)
    centers = ball_centers(pts, normals, r, cfg.tip_ball_depth_mm)
    bottoms = ball_bottoms(centers, r)
    normal_points = ball_normal_points(centers, normals, r) if len(pts) else np.zeros((0, 3))
    if len(pts):
        balls = [_sphere(c, r, cfg.tip_ball_segments) for c in centers]
        union = trimesh.boolean.union([mesh] + balls, engine="manifold")
        if not isinstance(union, trimesh.Trimesh) or len(union.faces) == 0:
            raise ValueError("部品と先端の球の和集合が空")
    else:
        union = mesh.copy()
    shift = union.bounds.mean(axis=0)
    union = union.copy()
    union.apply_translation(-shift)
    protrusion = float(mesh.bounds[0, 2] - (union.bounds[0, 2] + shift[2]))
    return TipBalls(mesh=union, shift=np.asarray(shift, float), centers=centers, normals=np.asarray(normals, float), bottoms=bottoms,
                    normal_points=normal_points, radius_mm=r, protrusion_mm=max(0.0, protrusion), faces=len(union.faces), attach=cfg.tip_attach)
