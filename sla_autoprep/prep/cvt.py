"""均等分散配置（重心ボロノイ分割 = Lloyd 法）と配置の評価値。

方式（sla_autoprep/prep/README.md 1 節「均等分散（cvt）」）:
  - 領域: 配置できる領域 = 表示領域から余白を引き、中央帯（± half_keepout）を除いた矩形（帯が X 方向なら上下 2 つ）。
    部品の中心がとれる範囲は、その部品の外形が領域に収まる範囲（領域を外形の外接箱の半幅で縮めたもの。種類ごとに違う）。
    中央帯の側はさらに gap_mm、全辺に safety_mm（画素格子への丸めの余裕。仮）だけ縮める。
  - 上下の割り振り: 最大断面（露光面積）の大きい順（同じなら名前順）に、合計の軽い領域へ（同じなら下／左。入らない領域は除く）。
  - 初期位置: 領域ごとに格子（列 = round(√(n × 幅/高さ))。ただし 1 行に並ぶ最大個数を超えない。行 = ⌈n/列⌉、行ごとの個数はできるだけ均等）。
    升目へは最大断面の大きい順に、領域の中心まわりの露光の偏りが最小になる升目へ入れる。乱数は使わない。
  - 反復: (1) 領域を point_spacing_mm 間隔の点群で表し、各点を距離が最小の部品に割り当てる。距離は metric = "box"（既定）なら
    外形の外接箱までの距離（箱の中は 0、同点は中心までの距離で分ける）、"radius" なら「中心からの距離 − 外形の等価半径 √(面積/π)」
    （加法重み付きボロノイ）。どちらも大きい部品ほど広い領域を取る（仮）。(2) 各部品を割り当てられた点の重心へ移し、中心がとれる範囲にクリップ。
    (3) 外形どうしの距離が gap_mm + safety_mm 未満の組を押し戻す（離れていれば最近点の方向へ不足分、重なっていれば
    中心を結ぶ方向・X・Y のうち分離に要る移動量が最小の向きへ、それぞれ半分ずつ。数回繰り返す）。
    (4) 1 回の反復での移動量の最大が tol_mm 未満、または max_iter 回で終了。
  - 最後に位置を画素格子（型の位置 = ベッド中央からの整数画素）へ丸め（範囲外に出たら 1 画素内側へ）、
    全組の本体間隔 ≥ gap_mm、余白、中央帯からの距離 ≥ gap_mm を厳密に判定する。満たさなければ呼び出し側がフォールバックする。
  - 露光の釣り合い（cvt_balance_exposure、既定 true）: 位置が決まった後、位置（升目）は固定したまま部品を入れ替えて
    露光の重心のずれ（主）と 4 区画の比（従）を減らす（balance_exposure）。入れ替え後も厳密判定を通るものだけ採用。1 種類なら飛ばす。
  - 接触組（contact_spread、既定 true）: 造形後にプレートの上面側から力を受けるのは天面がいちばん高い部品
    （天面が最大 − contact_tol_mm 以上 = 接触組）だけなので、入れ替えの目的関数の先頭に接触の散らばり（配置できる領域の点から最寄りの
    接触部品の原点までの距離の最大 = 最大空白の半径）を置いて接触組をプレート全体に散らす。部品の高さは変えない。
  - 回転はしない。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import nearest_points

from .config import PlacementCfg


@dataclass
class CvtResult:
    ok: bool
    positions: list[tuple[float, float]]     # 部品ごとの物体の原点（= 外接箱の中心）[mm]。specs の順
    region_of: list[int]
    polys: list
    iterations: int
    final_move_mm: float
    converged: bool
    violations: list[str]
    info: dict


def _verts(fp) -> np.ndarray:
    geoms = fp.geoms if isinstance(fp, MultiPolygon) else [fp]
    return np.concatenate([np.asarray(g.exterior.coords) for g in geoms], axis=0)


# 距離の判定を速くする間引き（結果は変わらない、速さだけ）。外形は STL の投影で頂点が多く、外形どうしの距離（shapely）が
# cvt の時間の大半を占める。Douglas–Peucker で許容 SIMPLE_TOL_MM に間引いた外形は元の外形の境界から
# 許容以内（ハウスドルフ距離 ≤ 許容）なので、間引いた外形どうしの距離が need + 2·許容 以上なら元の外形どうしの距離も need 以上。
# そういう組は元の外形の距離を計算しない（間引いた外形は頂点が少なく、距離の計算が速い）。
SIMPLE_TOL_MM = 0.005
_simple_cache: dict[int, tuple] = {}


def simplified(g):
    """g を許容 SIMPLE_TOL_MM で間引いた外形（None は None）。同じオブジェクト（同じ種類の部品は外形を共有）は 1 度だけ作る。"""
    if g is None:
        return None
    hit = _simple_cache.get(id(g))
    if hit is None or hit[0] is not g:
        hit = (g, g.simplify(SIMPLE_TOL_MM, preserve_topology=True))
        _simple_cache[id(g)] = hit
    return hit[1]


def _dist(pa, pb, sa, sb, need: float) -> float:
    """pa と pb の距離。ただし間引いた外形（sa / sb。pa / pb と同じ位置、None なら使わない）から距離が need 以上と分かるときは
    計算せず inf を返す（呼び出し側の「need 未満か」の判定は元の距離で判定したのと同じになる）。"""
    if sa is not None and sb is not None and sa.distance(sb) >= need + 2 * SIMPLE_TOL_MM + 1e-9:
        return float("inf")
    return pa.distance(pb)


def _moved(g, pos):
    return affinity.translate(g, pos[0], pos[1]) if g is not None else None


def part_area(spec) -> float:
    """露光面積の重み = モデルの最大断面 [mm²]（無ければ外形の面積）。"""
    a = spec.data.get("area_per_layer_mm2") if spec.data else None
    if a:
        return float(max(a))
    return float(spec.footprint.area)


def _domains(specs, rects, cfg: PlacementCfg, keep_bounds, safety: float):
    """部品 i が領域 r にあるときの中心の範囲 (lox, loy, hix, hiy)。入らなければ None。"""
    out = []
    for s in specs:
        minx, miny, maxx, maxy = s.footprint.bounds
        row = []
        for (x0, y0, x1, y1) in rects:
            ins = []
            for side, coord in (("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1)):
                k = safety
                if keep_bounds is not None:
                    kb = keep_bounds
                    on_band = (side == "y1" and abs(coord - kb[1]) < 1e-9) or (side == "y0" and abs(coord - kb[3]) < 1e-9) or \
                              (side == "x1" and abs(coord - kb[0]) < 1e-9) or (side == "x0" and abs(coord - kb[2]) < 1e-9)
                    if on_band:
                        k += cfg.gap_mm
                ins.append(k)
            d = (x0 + ins[0] - minx, y0 + ins[1] - miny, x1 - ins[2] - maxx, y1 - ins[3] - maxy)
            row.append(d if d[0] <= d[2] + 1e-12 and d[1] <= d[3] + 1e-12 else None)
        out.append(row)
    return out


def assign_regions(specs, domains) -> list[int]:
    """最大断面の大きい順（同じなら名前順）に、合計の軽い領域へ。入らない領域は除く。同じ重さなら番号の小さい領域。"""
    n_reg = len(domains[0]) if domains else 0
    load = [0.0] * n_reg
    out = [-1] * len(specs)
    order = sorted(range(len(specs)), key=lambda i: (-part_area(specs[i]), specs[i].name))
    for i in order:
        ok = [r for r in range(n_reg) if domains[i][r] is not None]
        if not ok:
            raise RuntimeError(f"{specs[i].name} はどの領域にも入らない")
        r = min(ok, key=lambda r: (load[r], r))
        out[i] = r
        load[r] += part_area(specs[i])
    return out


def initial_grid(n: int, rect, part_w: float = 0.0, gap: float = 0.0) -> tuple[list[tuple[float, float]], tuple[int, int]]:
    """領域 rect に n 個を格子状に。列 = round(√(n × 幅/高さ))（1〜n。ただし 1 行に並ぶ最大個数 ⌊(幅 + gap)/(部品の平均幅 + gap)⌋ を超えない。仮）、
    行 = ⌈n/列⌉、行ごとの個数はできるだけ均等（下の行から多め）。"""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    if n <= 0:
        return [], (0, 0)
    cols = int(min(max(1, round(math.sqrt(n * w / h))), n)) if h > 0 else n
    if part_w > 0:
        cols = max(1, min(cols, int((w + gap) // (part_w + gap))))
    rows = int(math.ceil(n / cols))
    base, extra = divmod(n, rows)
    pts = []
    for j in range(rows):
        k = base + (1 if j < extra else 0)
        for i in range(k):
            pts.append((x0 + (i + 0.5) * w / k, y0 + (j + 0.5) * h / rows))
    return pts, (cols, rows)


def _clip(p, d):
    return (min(max(p[0], d[0]), d[2]), min(max(p[1], d[1]), d[3]))


def _sat_amount(vi, vj, u) -> float:
    """i を −u、j を +u へ動かして、u 方向の射影が need だけ離れるのに要る合計の移動量（need は呼び出し側で足す）。"""
    return float((vi @ u).max() - (vj @ u).min())


def _resolve(pos, verts, fps, doms, idx, need, passes, sups=None, sverts=None, need_s: float = 0.0):
    """idx の部品どうしで外形の距離が need 未満の組を押し戻す。sups（サポート込みの外形。物体原点基準、None 可）があれば
    「サポート込みの外形と相手の本体の距離が need_s 未満」の組も押し戻す（組ごとに不足が最大の条件で動かす）。pos を書き換える。戻り値: 残った違反の組の数。
    1 回の走査の中で、押し戻した部品はその場で動かす（後の組はその位置で判定する）ので、組の距離をまとめて先に並列に計算しても
    混んだプレートでは計算し直しが多く、速くならない。"""
    use_s = sups is not None and need_s > 0
    nmax = max(need, need_s if use_s else 0.0)
    bad = 0

    def _sp(i):
        return affinity.translate(sups[i], pos[i][0], pos[i][1]) if use_s and sups[i] is not None else None

    def _bb(i):
        b = polys[i].bounds
        s = spolys[i]
        if s is None:
            return b
        sb = s.bounds
        return (min(b[0], sb[0]), min(b[1], sb[1]), max(b[2], sb[2]), max(b[3], sb[3]))

    def _place(i):
        polys[i] = affinity.translate(fps[i], pos[i][0], pos[i][1])
        spolys[i] = _sp(i)
        polys_s[i] = _moved(simplified(fps[i]), pos[i])
        spolys_s[i] = _moved(simplified(sups[i]), pos[i]) if spolys[i] is not None else None
        bbs[i] = _bb(i)

    def _near(i, j):
        bi, bj = bbs[i], bbs[j]
        return not (bi[0] > bj[2] + nmax or bj[0] > bi[2] + nmax or bi[1] > bj[3] + nmax or bj[1] > bi[3] + nmax)

    def _eval(i, j):
        """組 (i, j) の判定（本体どうし、i のサポートと j の本体、j のサポートと i の本体）と、それぞれの距離（_dist）。"""
        checks = [(polys[i], polys[j], polys_s[i], polys_s[j], verts[i], verts[j], need)]
        if spolys[i] is not None:
            checks.append((spolys[i], polys[j], spolys_s[i], polys_s[j], sverts[i], verts[j], need_s))
        if spolys[j] is not None:
            checks.append((polys[i], spolys[j], polys_s[i], spolys_s[j], verts[i], sverts[j], need_s))
        return checks, [_dist(c[0], c[1], c[2], c[3], c[6]) for c in checks]

    polys, spolys, polys_s, spolys_s, bbs = {}, {}, {}, {}, {}
    for _ in range(passes):
        bad = 0
        for i in idx:
            _place(i)
        for a in range(len(idx)):
            i = idx[a]
            for b in range(a + 1, len(idx)):
                j = idx[b]
                if not _near(i, j):
                    continue
                checks, ds = _eval(i, j)
                worst = None
                for (pa, pb, sa, sb, va, vb, nd), d in zip(checks, ds):
                    if d < nd - 1e-9 and (worst is None or nd - d > worst[0]):
                        worst = (nd - d, pa, pb, va, vb, nd, d)
                if worst is None:
                    continue
                bad += 1
                _, pa, pb, va, vb, nd, d = worst
                if d > 1e-9:
                    qa, qb = nearest_points(pa, pb)
                    u = np.array([qb.x - qa.x, qb.y - qa.y]) / d
                    amt = nd - d + 1e-4
                else:
                    c = np.array([pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]])
                    cands = []
                    nc = float(np.hypot(*c))
                    dirs = []
                    if nc > 1e-9:
                        dirs.append(c / nc)
                    dirs += [np.array([1.0, 0.0]) * (1 if c[0] >= 0 else -1), np.array([0.0, 1.0]) * (1 if c[1] >= 0 else -1)]
                    vi = va + np.array(pos[i])
                    vj = vb + np.array(pos[j])
                    for u_ in dirs:
                        cands.append((_sat_amount(vi, vj, u_) + nd + 1e-4, len(cands), u_))
                    amt, _, u = min(cands, key=lambda t: (t[0], t[1]))
                pos[i] = _clip((pos[i][0] - u[0] * amt / 2, pos[i][1] - u[1] * amt / 2), doms[i])
                pos[j] = _clip((pos[j][0] + u[0] * amt / 2, pos[j][1] + u[1] * amt / 2), doms[j])
                _place(i)
                _place(j)
        if bad == 0:
            return 0
    return bad


def check_layout(polys, bed_w: float, bed_h: float, cfg: PlacementCfg, keepout, sups=None, polys_s=None, sups_s=None) -> list[str]:
    """全組の本体間隔 ≥ gap_mm、余白 ≥ margin_mm、中央帯から ≥ gap_mm を厳密に判定（1e-9 の丸めだけ許す）。
    sups（ベッド座標のサポート込みの外形。None 可）があれば、各部品のサポートと他の部品の本体の距離 ≥ support_body_gap_mm も見る。違反の説明のリスト。
    polys_s / sups_s は同じ位置の間引いた外形（判定を速くするだけ。結果は同じ。_dist）。"""
    out = []
    m = cfg.margin_mm
    g = cfg.gap_mm
    ps = polys_s if polys_s is not None else [None] * len(polys)
    for k, p in enumerate(polys):
        b = p.bounds
        if b[0] < m - 1e-9 or b[1] < m - 1e-9 or b[2] > bed_w - m + 1e-9 or b[3] > bed_h - m + 1e-9:
            out.append(f"#{k}: 余白 {m} mm を割る（{tuple(round(v, 3) for v in b)}）")
        if keepout is not None and p.distance(keepout) < g - 1e-9:
            out.append(f"#{k}: 中央帯まで {p.distance(keepout):.3f} mm < {g} mm")
    bbs = [p.bounds for p in polys]
    for i in range(len(polys)):
        bi = bbs[i]
        for j in range(i + 1, len(polys)):
            bj = bbs[j]
            if bi[0] > bj[2] + g or bj[0] > bi[2] + g or bi[1] > bj[3] + g or bj[1] > bi[3] + g:
                continue        # 外接箱が g より離れていれば外形も g より離れている
            d = _dist(polys[i], polys[j], ps[i], ps[j], g)
            if d < g - 1e-9:
                out.append(f"#{i}–#{j}: 本体間隔 {d:.3f} mm < {g} mm")
    g2 = cfg.support_body_gap_mm
    if sups is not None and g2 > 0:
        ss = sups_s if sups_s is not None else [None] * len(sups)
        for i, s in enumerate(sups):
            if s is None:
                continue
            sb = s.bounds
            for j, p in enumerate(polys):
                if i == j:
                    continue
                b = bbs[j]
                if sb[0] > b[2] + g2 or b[0] > sb[2] + g2 or sb[1] > b[3] + g2 or b[1] > sb[3] + g2:
                    continue
                d = _dist(s, p, ss[i], ps[j], g2)
                if d < g2 - 1e-9:
                    out.append(f"#{i} のサポート–#{j} の本体 {d:.3f} mm < {g2} mm")
    return out


def interleave_by_type(idx: list[int], specs) -> list[int]:
    """種類を交互に並べる（決定的なラウンドロビン。残りの割合が最も大きい種類を次に取り、同点なら大きい種類）。
    idx は種類ごとに（面積・名前で）整列済みとする。初期格子の升目は中央に近い順に埋まるので、これで種類が中央に固まらない。"""
    groups: dict[str, list[int]] = {}
    for i in idx:
        groups.setdefault(specs[i].key, []).append(i)
    keys = sorted(groups, key=lambda k: (-part_area(specs[groups[k][0]]), k))
    total = {k: len(groups[k]) for k in keys}
    placed = {k: 0 for k in keys}
    out = []
    for _ in idx:
        k = max(keys, key=lambda k: ((total[k] - placed[k]) / total[k], -keys.index(k)))
        out.append(groups[k][placed[k]])
        placed[k] += 1
    return out


def _cell_index(x: float, y: float, bed_w: float, bed_h: float, cells: tuple[int, int]) -> int:
    """種類の偏りを測る升目（列 × 行、左下から行優先）の番号。"""
    cols, rows = cells
    cx = min(max(int(x / bed_w * cols), 0), cols - 1)
    cy = min(max(int(y / bed_h * rows), 0), rows - 1)
    return cy * cols + cx


def _type_mix(counts: np.ndarray) -> dict:
    """counts[t, c] = 種類 t の升目 c の個数。升目ごとの「種類の割合 − 全体の割合」の RMS（升目の個数で重み付け。空の升目は除く）と最大。1 種類なら 0。"""
    n = float(counts.sum())
    if n <= 0:
        return dict(type_mix_rms=0.0, type_mix_max_dev=0.0)
    share = counts.sum(axis=1) / n
    nc = counts.sum(axis=0)
    occ = nc > 0
    dev = counts[:, occ] / nc[occ] - share[:, None]
    rms = float(np.sqrt(((dev ** 2).sum(axis=0) * nc[occ] / n).sum()))
    return dict(type_mix_rms=rms, type_mix_max_dev=float(np.abs(dev).max()) if dev.size else 0.0)


def mix_cells_for(n: int, cells: tuple[int, int], min_per_cell: int) -> tuple[int, int]:
    """n 個に対して升目あたり min_per_cell 個に満たなければ升目を粗くする（列・行の大きい方を半分に。最後は 1×1）。"""
    cols, rows = int(cells[0]), int(cells[1])
    while cols * rows > 1 and n < min_per_cell * cols * rows:
        if cols >= rows and cols > 1:
            cols = (cols + 1) // 2
        else:
            rows = (rows + 1) // 2
    return cols, rows


def _mix_values(counts: np.ndarray, Ct: np.ndarray, cx: float, cy: float) -> dict:
    """種類の偏り（_type_mix）に、種類ごとの重心（外形の重心の等重み平均。Ct = 種類ごとの重心の和）とプレート中心のずれの最大を足す。"""
    v = _type_mix(counts)
    nt = counts.sum(axis=1)
    off = Ct / np.maximum(nt, 1)[:, None] - np.array([cx, cy])
    d = np.hypot(off[:, 0], off[:, 1]) if len(nt) else np.zeros(0)
    v["type_offsets_mm"] = [float(x) for x in d]
    v["max_type_offset_mm"] = float(d.max()) if len(d) else 0.0
    return v


# ---------------------------------------------------------------- 接触組
def part_height(spec) -> float | None:
    """部品の高さ [mm]（メッシュの Z 範囲。浮かせ高さは全部品共通なので天面の高さの比較に使える）。無ければ None。"""
    h = spec.data.get("height_mm") if spec.data else None
    return None if h is None else float(h)


def contact_group(specs, tol: float) -> tuple[np.ndarray | None, dict]:
    """接触組（造形後にプレートの上面側から力を受ける部品）= 天面の高さが最大 − tol 以上の部品。
    戻り値 (部品ごとに接触組か の bool 配列。散らばりの項が効かないなら None, 説明)。説明は enabled / reason / tol_mm / height_max_mm / count /
    members（種類ごとの name・key・height_mm・count・contact）。全部品が接触組・部品が無い・高さ不明なら None（散らす意味が無い／比べられない）。"""
    n = len(specs)
    info = dict(enabled=False, tol_mm=float(tol), height_max_mm=None, count=0, members=[])
    if n == 0:
        return None, dict(info, reason="部品が無い")
    hs = [part_height(s) for s in specs]
    if any(h is None for h in hs):
        return None, dict(info, reason="部品の高さが不明（height_mm が無い）")
    h = np.array(hs, float)
    hmax = float(h.max())
    mask = h >= hmax - tol - 1e-9
    members = []
    for k in dict.fromkeys(s.key for s in specs):
        idx = [i for i in range(n) if specs[i].key == k]
        members.append(dict(key=k, name=specs[idx[0]].name.split("#")[0], height_mm=float(h[idx].max()), count=len(idx),
                            contact=bool(mask[idx].any())))
    info.update(height_max_mm=hmax, count=int(mask.sum()), members=members)
    if mask.all():
        return None, dict(info, reason=f"全部品が接触組（天面の差が {tol:g} mm 以内）なので散らす意味が無い")
    return mask, dict(info, enabled=True, reason=f"天面が最大 {hmax:.2f} mm − {tol:g} mm 以上の部品")


def contact_points(rects, spacing: float) -> np.ndarray:
    """接触の散らばりを測る点: 配置できる領域（rects）を spacing 間隔の点で表す（各矩形の端から spacing/2 内側から）。"""
    pts = []
    for (x0, y0, x1, y1) in rects:
        gx = np.arange(x0 + spacing / 2, x1, spacing)
        gy = np.arange(y0 + spacing / 2, y1, spacing)
        X, Y = np.meshgrid(gx, gy)
        pts.append(np.stack([X.ravel(), Y.ravel()], axis=1))
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 2))


def _pt_dist(P: np.ndarray, C: np.ndarray) -> np.ndarray:
    """点 P（m × 2）と位置 C（k × 2）の距離行列（m × k）。"""
    return np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1])


def contact_metrics(specs, pos, bed_w: float, bed_h: float, rects, tol: float, spacing: float,
                    cells: tuple[int, int] | None = None, objective: bool = True) -> dict:
    """接触組の評価値: 接触の散らばり = 最大空白の半径（配置できる領域の点から最寄りの接触部品の原点までの距離の最大）と最も遠い点、
    升目（cells）ごとの接触組の個数。objective は入れ替えの目的関数に入っているか（contact_spread かつ項が効くとき）。"""
    mask, info = contact_group(specs, tol)
    info = dict(info, objective=False, point_spacing_mm=float(spacing), points=0, spread_mm=None, spread_point_mm=None,
                cells=list(cells) if cells else None, cell_counts=None)
    if mask is None:
        return info
    if rects is None:
        return dict(info, enabled=False, reason="配置できる領域が無い（rects なし）")
    P = contact_points(rects, spacing)
    C = np.array([pos[i] for i in range(len(specs)) if mask[i]], float).reshape(-1, 2)
    info.update(objective=bool(objective), points=int(len(P)))
    if len(P):
        d = _pt_dist(P, C).min(axis=1)
        k = int(np.argmax(d))
        info.update(spread_mm=float(d[k]), spread_point_mm=[float(P[k, 0]), float(P[k, 1])])
    if cells:
        cc = np.zeros(cells[0] * cells[1], int)
        for x, y in C:
            cc[_cell_index(x, y, bed_w, bed_h, cells)] += 1
        info["cell_counts"] = cc.tolist()
    return info


def nearest_gaps(polys) -> list[float]:
    """各外形から最も近い他の外形までの距離 [mm]（厳密。1 個なら inf）。外接箱どうしの距離（外形の距離の下限）の近い順に調べ、
    下限が今の最小以上になったら打ち切る（全組を計算したのと同じ値）。"""
    n = len(polys)
    if n < 2:
        return [float("inf")] * n
    B = np.array([p.bounds for p in polys], float)
    out = []
    for i in range(n):
        dx = np.maximum(0.0, np.maximum(B[:, 0] - B[i, 2], B[i, 0] - B[:, 2]))
        dy = np.maximum(0.0, np.maximum(B[:, 1] - B[i, 3], B[i, 1] - B[:, 3]))
        lb = np.hypot(dx, dy)
        lb[i] = np.inf
        best = float("inf")
        for j in np.argsort(lb, kind="stable"):
            if j == i or lb[j] >= best:
                break
            best = min(best, polys[i].distance(polys[j]))
        out.append(best)
    return out


def min_support_body_gap(items) -> float | None:
    """各部品のサポート込みの外形（it.sup）と他の部品の本体（it.poly）の最小距離 [mm]。サポートの外形を持つ部品が無ければ None、相手が無ければ inf。"""
    sups = [(it, it.sup) for it in items if it.spec.support is not None]
    if not sups:
        return None
    d = float("inf")
    for it, s in sups:
        sb = s.bounds
        for jt in items:
            if jt is it:
                continue
            b = jt.poly.bounds
            if sb[0] - b[2] > d or b[0] - sb[2] > d or sb[1] - b[3] > d or b[1] - sb[3] > d:
                continue
            d = min(d, s.distance(jt.poly))
    return d


def cvt_layout(specs, bed_w: float, bed_h: float, cfg: PlacementCfg, rects, keepout,
               pixel_mm: tuple[float, float] | None = None) -> CvtResult:
    """specs を rects（配置できる領域）に重心ボロノイ分割で均等に散らす。決定的。"""
    sp, max_iter, tol, safety = cfg.cvt_point_spacing_mm, cfg.cvt_max_iterations, cfg.cvt_tolerance_mm, cfg.cvt_safety_mm
    n = len(specs)
    fps = [s.footprint for s in specs]
    verts = [_verts(f) for f in fps]
    # サポートと他の本体の間隔: サポート込みの外形（型の投影）を持つ部品があれば、押し戻し・厳密判定・入れ替えでも見る
    use_s = cfg.support_body_gap_mm > 0 and any(s.support is not None for s in specs)
    sups = [s.support for s in specs] if use_s else None
    sverts = [(_verts(s.support) if s.support is not None else None) for s in specs] if use_s else None
    need_s = cfg.support_body_gap_mm + safety if use_s else 0.0
    mix_cells = mix_cells_for(n, tuple(cfg.cvt_mix_cells), cfg.cvt_mix_min_per_cell) if cfg.cvt_mix_types else None

    def sup_polys(pos):
        return [(affinity.translate(sups[i], pos[i][0], pos[i][1]) if sups[i] is not None else None) for i in range(n)] if use_s else None

    def check(polys, pos):
        """厳密判定（check_layout）。間引いた外形も渡して速くする（結果は同じ）。"""
        return check_layout(polys, bed_w, bed_h, cfg, keepout, sup_polys(pos), polys_s=[_moved(simplified(fps[i]), pos[i]) for i in range(n)],
                            sups_s=[_moved(simplified(sups[i]), pos[i]) for i in range(n)] if use_s else None)
    radius = np.array([math.sqrt(max(f.area, 0.0) / math.pi) for f in fps])
    bnd = np.array([f.bounds for f in fps], float).reshape(n, 4)
    half = np.stack([(bnd[:, 2] - bnd[:, 0]) / 2, (bnd[:, 3] - bnd[:, 1]) / 2], axis=1)     # 外接箱の半幅
    bc = np.stack([(bnd[:, 2] + bnd[:, 0]) / 2, (bnd[:, 3] + bnd[:, 1]) / 2], axis=1)       # 外接箱の中心（原点からのずれ）
    metric = cfg.cvt_metric
    kb = keepout.bounds if keepout is not None else None
    doms_all = _domains(specs, rects, cfg, kb, safety)
    region_of = assign_regions(specs, doms_all)
    doms = [doms_all[i][region_of[i]] for i in range(n)]
    pos: list[tuple[float, float]] = [(0.0, 0.0)] * n
    init_info = []
    clouds = []
    members = []
    for r, rect in enumerate(rects):
        idx = sorted([i for i in range(n) if region_of[i] == r], key=lambda i: (-part_area(specs[i]), specs[i].name))
        if cfg.cvt_mix_types:
            idx = interleave_by_type(idx, specs)     # 升目は中央に近い順に埋まるので、種類を交互に入れて中央に 1 種類が固まらないようにする
        members.append(idx)
        pw = float(np.mean([2 * half[i][0] for i in idx])) if idx else 0.0
        pts, (c, rr) = initial_grid(len(idx), rect, pw, cfg.gap_mm)
        # 格子の升目への割り当て: 最大断面の大きい順に、領域の中心まわりの露光の偏り（重み × 中心からのずれ のベクトル和の大きさ）が
        # 最小になる空き升目へ（同じなら升目の番号順）。左右・上下の露光の偏りを初期位置で抑える（仮）
        rc = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)
        free = list(range(len(pts)))
        mom = np.zeros(2)
        for i in idx:
            wi = part_area(specs[i])
            best = min(free, key=lambda k: (round(float(np.hypot(*(mom + wi * (np.array(pts[k]) - rc)))), 9), k))
            free.remove(best)
            mom += wi * (np.array(pts[best]) - rc)
            pos[i] = _clip(pts[best], doms[i])
        x0, y0, x1, y1 = rect
        gx = np.arange(x0 + sp / 2, x1, sp)
        gy = np.arange(y0 + sp / 2, y1, sp)
        X, Y = np.meshgrid(gx, gy)
        clouds.append(np.stack([X.ravel(), Y.ravel()], axis=1))
        init_info.append(dict(region=r, count=len(idx), cols=c, rows=rr,
                              area_mm2=round(sum(part_area(specs[i]) for i in idx), 2), points=int(len(clouds[-1]))))
    need = cfg.gap_mm + safety
    for idx in members:
        _resolve(pos, verts, fps, doms, idx, need, cfg.cvt_push_passes, sups, sverts, need_s)
    def centroids(pos, members):
        """Lloyd の 1 歩: 領域ごとに点群を最寄りの部品へ割り当て、部品ごとの重心（範囲へのクリップ前）を返す。"""
        out = {}
        for r, idx in enumerate(members):
            if not idx:
                continue
            P = clouds[r]
            C = np.array([pos[i] for i in idx])
            if metric == "box":
                # 外形の外接箱までの距離（箱の中は 0）。同点は中心までの距離で分ける
                ddx = np.maximum(np.abs(P[:, None, 0] - (C[None, :, 0] + bc[idx][None, :, 0])) - half[idx][None, :, 0], 0.0)
                ddy = np.maximum(np.abs(P[:, None, 1] - (C[None, :, 1] + bc[idx][None, :, 1])) - half[idx][None, :, 1], 0.0)
                D = np.hypot(ddx, ddy) + 1e-3 * np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1])
            else:
                D = np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1]) - radius[idx][None, :]
            lab = np.argmin(D, axis=1)
            cnt = np.bincount(lab, minlength=len(idx))
            sx = np.bincount(lab, weights=P[:, 0], minlength=len(idx))
            sy = np.bincount(lab, weights=P[:, 1], minlength=len(idx))
            for k, i in enumerate(idx):
                if cnt[k] > 0:
                    out[i] = (sx[k] / cnt[k], sy[k] / cnt[k])
        return out

    def to_pixels(pos, doms):
        """画素格子へ丸める（型の位置 = ベッド中央から整数画素。範囲外なら 1 画素内側へ）。"""
        if pixel_mm is None:
            return pos
        pos = list(pos)
        ox, oy = bed_w / 2, bed_h / 2
        px, py = pixel_mm
        for i in range(n):
            d = doms[i]
            kx = round((pos[i][0] - ox) / px)
            ky = round((pos[i][1] - oy) / py)
            x, y = ox + kx * px, oy + ky * py
            if x < d[0] - 1e-12:
                x += px
            elif x > d[2] + 1e-12:
                x -= px
            if y < d[1] - 1e-12:
                y += py
            elif y > d[3] + 1e-12:
                y -= py
            pos[i] = (x, y)
        return pos

    def relax(pos, members, doms):
        """Lloyd 反復（members = 領域ごとの部品、doms = 部品ごとの中心の範囲）と画素格子への丸め。戻り値 (pos, 反復回数, 最終移動量)。"""
        pos = list(pos)
        it = 0
        move = float("inf")
        for it in range(1, max_iter + 1):
            old = list(pos)
            cen = centroids(pos, members)
            for r, idx in enumerate(members):
                for i in idx:
                    if i in cen:
                        pos[i] = _clip(cen[i], doms[i])
                _resolve(pos, verts, fps, doms, idx, need, cfg.cvt_push_passes, sups, sverts, need_s)
            move = max((math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pos, old)), default=0.0)
            if move < tol:
                break
        return to_pixels(pos, doms), it, move

    def settle(pos, members, doms):
        """収束せず厳密判定も通らないときの仕上げ（混んだプレートで Lloyd の引き寄せと押し戻しが周期 2 で振動し、
        1 組だけ間隔が足りないまま終わることがあった。反復を増やしても同じ状態に戻る）。Lloyd の歩幅を 1 → 0 へ線形に減らしながら
        cvt_settle_iterations 回反復して振動を止め、最後に引き寄せなしの押し戻しだけを cvt_settle_push_passes 回まで行う（仮）。
        戻り値 (pos, 残った違反の組の数（押し戻しの判定。丸め前）)。"""
        pos = list(pos)
        k = cfg.cvt_settle_iterations
        for s_ in range(k):
            a = 1.0 - (s_ + 1) / (k + 1)
            cen = centroids(pos, members)
            for r, idx in enumerate(members):
                for i in idx:
                    if i in cen:
                        pos[i] = _clip((pos[i][0] + a * (cen[i][0] - pos[i][0]), pos[i][1] + a * (cen[i][1] - pos[i][1])), doms[i])
                _resolve(pos, verts, fps, doms, idx, need, cfg.cvt_push_passes, sups, sverts, need_s)
        left = sum(_resolve(pos, verts, fps, doms, idx, need, cfg.cvt_settle_push_passes, sups, sverts, need_s) for idx in members if idx)
        return to_pixels(pos, doms), left

    def checked(pos, move, members, doms):
        """厳密判定。違反があり反復が収束していなければ settle を試し、通ればその位置を使う。戻り値 (pos, polys, 違反, settle の説明 or None)。"""
        polys = [affinity.translate(fps[i], pos[i][0], pos[i][1]) for i in range(n)]
        viol = check(polys, pos)
        if not viol or move < tol or cfg.cvt_settle_iterations <= 0:
            return pos, polys, viol, None
        t_s = time.time()
        pos_s, left = settle(pos, members, doms)
        polys_s = [affinity.translate(fps[i], pos_s[i][0], pos_s[i][1]) for i in range(n)]
        viol_s = check(polys_s, pos_s)
        st = dict(applied=not viol_s, iterations=cfg.cvt_settle_iterations, push_passes=cfg.cvt_settle_push_passes, push_left=left,
                  violations_before=viol[:20], violations=viol_s[:20], seconds=round(time.time() - t_s, 1))
        if viol_s:
            return pos, polys, viol, st
        return pos_s, polys_s, viol_s, st

    pos, it, move = relax(pos, members, doms)
    converged = move < tol
    pos, polys, viol, settle_info = checked(pos, move, members, doms)
    info = dict(method="cvt", regions=[list(r) for r in rects], init=init_info, iterations=it, final_move_mm=move, converged=converged,
                params=dict(point_spacing_mm=sp, max_iterations=max_iter, tolerance_mm=tol, safety_mm=safety, push_passes=cfg.cvt_push_passes,
                            metric=metric, support_body_gap_mm=cfg.support_body_gap_mm if use_s else None, mix_types=bool(cfg.cvt_mix_types),
                            mix_cells=list(mix_cells) if mix_cells else None,
                            settle_iterations=cfg.cvt_settle_iterations, settle_push_passes=cfg.cvt_settle_push_passes),
                pixel_rounded=pixel_mm is not None, violations=viol[:20])
    if settle_info is not None:
        info["settle"] = settle_info
    # 露光の釣り合い（部品の入れ替え）。位置（升目）は固定し、どの升目にどの部品を置くかだけを変える。
    # cvt_balance_relax なら、入れ替えた後に割り当て（どの部品がどの領域か）を固定した Lloyd 反復で整え（仮）、整えた位置でまた入れ替えを試す。
    # 入れ替えが無くなるか cvt_balance_rounds 回で終わる（仮）。整えた結果が厳密判定を通らなければ入れ替え直後の位置で終わる
    if not viol:
        bal = None
        rounds = []
        for rnd in range(1, cfg.cvt_balance_rounds + 1):
            pos, b1 = balance_exposure(specs, pos, bed_w, bed_h, cfg, keepout, rects=rects)
            if bal is None:
                bal = b1
            rd = dict(round=rnd, swaps=b1.get("swaps", 0), swap_log=b1.get("swap_log", []), after_swap=b1.get("after"), history=b1.get("history", []),
                      rejected_by_constraints=b1.get("rejected_by_constraints", 0))
            rounds.append(rd)
            if not b1.get("swaps"):
                break
            polys = [affinity.translate(fps[i], pos[i][0], pos[i][1]) for i in range(n)]
            viol = check(polys, pos)     # 入れ替えごとに判定済み。念のため全体をもう一度
            if viol or not cfg.cvt_balance_relax:
                break
            reg = [next((r for r, (x0, y0, x1, y1) in enumerate(rects) if x0 - 1e-6 <= pos[i][0] <= x1 + 1e-6 and y0 - 1e-6 <= pos[i][1] <= y1 + 1e-6), None)
                   for i in range(n)]
            if not all(r is not None and doms_all[i][r] is not None for i, r in enumerate(reg)):
                rd["relax"] = dict(applied=False, reason="中心の範囲が無い部品があるので整えない")
                break
            doms2 = [doms_all[i][reg[i]] for i in range(n)]
            members2 = [sorted([i for i in range(n) if reg[i] == r], key=lambda i: (-part_area(specs[i]), specs[i].name)) for r in range(len(rects))]
            pos2, it2, move2 = relax(pos, members2, doms2)
            pos2, polys2, viol2, st2 = checked(pos2, move2, members2, doms2)
            rd["relax"] = dict(applied=not viol2, iterations=it2, final_move_mm=move2, converged=move2 < tol, violations=viol2[:20],
                               after=exposure_balance_values(specs, pos2, bed_w, bed_h, mix_cells, rects, cfg))
            if st2 is not None:
                rd["relax"]["settle"] = st2
            if viol2:
                rd["relax"]["reason"] = "整えた結果が厳密判定を通らないので入れ替え直後の位置のまま"
                break
            pos, polys = pos2, polys2
        if bal is not None:
            bal = dict(bal)
            bal["swaps"] = sum(r["swaps"] for r in rounds)
            bal["rounds"] = rounds
            bal["swap_log"] = [sw for r in rounds for sw in r["swap_log"]]
            bal.pop("history", None)
            bal["rejected_by_constraints"] = sum(r["rejected_by_constraints"] for r in rounds)
            bal["relax_enabled"] = bool(cfg.cvt_balance_relax)
            if bal.get("applied"):
                bal["after"] = exposure_balance_values(specs, pos, bed_w, bed_h, mix_cells, rects, cfg)
                bal["reason"] = f"入れ替え {bal['swaps']} 回（{len(rounds)} 巡" + ("、各巡の後に割り当て固定の Lloyd 反復で整えた（仮）" if cfg.cvt_balance_relax and bal['swaps'] else "") + "）"
            info["balance"] = bal
        info["violations"] = viol[:20]
    return CvtResult(ok=not viol, positions=pos, region_of=region_of, polys=polys, iterations=it, final_move_mm=move,
                     converged=converged, violations=viol, info=info)


_QUADS = ("lower_left", "lower_right", "upper_left", "upper_right")


def _exposure_terms(fp, x: float, y: float, w: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """部品（外形 fp、位置 (x, y)、重み w = 最大断面）の、露光の重心の分子 w × 外形の重心 と、4 区画（左下・右下・左上・右上）への配分 w × 面積比。
    layout_metrics と同じ近似。"""
    poly = affinity.translate(fp, x, y)
    c = poly.centroid
    a = poly.area
    q = np.zeros(4)
    if a > 0:
        for k, qb in enumerate((box(-1e6, -1e6, cx, cy), box(cx, -1e6, 1e6, cy), box(-1e6, cy, cx, 1e6), box(cx, cy, 1e6, 1e6))):
            q[k] = w * poly.intersection(qb).area / a
    return np.array([w * c.x, w * c.y]), q


def _balance_values(C: np.ndarray, Q: np.ndarray, W: float, cx: float, cy: float, mix: dict | None = None,
                    contact: float | None = None) -> dict:
    off = C / W - np.array([cx, cy]) if W > 0 else np.zeros(2)
    ratio = float(Q.max() / Q.min()) if Q.min() > 1e-9 else None
    out = dict(centroid_offset_mm=[float(off[0]), float(off[1])], offset_mm=float(np.hypot(*off)), quadrant_ratio=ratio,
               quadrant_mm2={k: float(v) for k, v in zip(_QUADS, Q)})
    if contact is not None:
        out["contact_spread_mm"] = float(contact)      # 接触の散らばり（最大空白の半径）。目的関数に入っているときだけ
    if mix is not None:
        out.update(mix)
    return out


def _type_counts(keys: list[str], pos, bed_w: float, bed_h: float, cells: tuple[int, int]) -> tuple[list[str], np.ndarray]:
    """種類（最初に現れた順）× 升目 の個数。"""
    types = list(dict.fromkeys(keys))
    counts = np.zeros((len(types), cells[0] * cells[1]))
    for k, p in zip(keys, pos):
        counts[types.index(k), _cell_index(p[0], p[1], bed_w, bed_h, cells)] += 1
    return types, counts


def exposure_balance_values(specs, pos, bed_w: float, bed_h: float, mix_cells: tuple[int, int] | None = None,
                            rects=None, cfg: PlacementCfg | None = None) -> dict:
    """位置 pos での露光の重心のずれと 4 区画（_balance_values と同じ形）。mix_cells があれば種類の偏り（type_mix_rms / type_mix_max_dev）も。
    cfg があれば接触組の評価（contact。目的関数に入っているときは contact_spread_mm も）。"""
    cont = None
    if cfg is not None:
        cont = contact_metrics(specs, pos, bed_w, bed_h, rects, cfg.contact_tol_mm, cfg.contact_point_spacing_mm, mix_cells,
                               objective=cfg.contact_spread)
    out = _exposure_balance_values(specs, pos, bed_w, bed_h, mix_cells,
                                   cont["spread_mm"] if cont is not None and cont["objective"] else None)
    if cont is not None:
        out["contact"] = cont
    return out


def _exposure_balance_values(specs, pos, bed_w: float, bed_h: float, mix_cells, contact_spread_mm) -> dict:
    cx, cy = bed_w / 2, bed_h / 2
    C, Q, W = np.zeros(2), np.zeros(4), 0.0
    for s_, p in zip(specs, pos):
        wi = part_area(s_)
        c, q = _exposure_terms(s_.footprint, p[0], p[1], wi, cx, cy)
        C += c
        Q += q
        W += wi
    mix = None
    if mix_cells:
        keys = [s.key for s in specs]
        types, counts = _type_counts(keys, pos, bed_w, bed_h, mix_cells)
        Ct = np.zeros((len(types), 2))
        for s_, p in zip(specs, pos):
            c = s_.footprint.centroid
            Ct[types.index(s_.key)] += [c.x + p[0], c.y + p[1]]
        mix = _mix_values(counts, Ct, cx, cy)
    return _balance_values(C, Q, W, cx, cy, mix, contact_spread_mm)


def _balance_key(v: dict, step: float, mix_step: float | None = None, contact_step: float | None = None) -> tuple:
    """目的関数（辞書式）: （contact_step があれば 先頭 = 接触の散らばり（最大空白の半径）を contact_step 単位に丸めた値、）
    （mix_step があれば 種類の偏り RMS を mix_step 単位に丸めた値、種類ごとの重心のずれの最大を step 単位に丸めた値）
    全体の重心のずれ |(dx, dy)| を step（仮 0.1 mm）単位に丸めた値、最後 = 4 区画の比（最大 / 最小。空の区画があれば ∞）。"""
    r = v["quadrant_ratio"]
    key = (int(round(v["offset_mm"] / step)), float("inf") if r is None else r)
    if mix_step is not None:
        key = (int(round(v.get("type_mix_rms", 0.0) / mix_step)), int(round(v.get("max_type_offset_mm", 0.0) / step))) + key
    if contact_step is not None and v.get("contact_spread_mm") is not None:
        key = (int(round(v["contact_spread_mm"] / contact_step)),) + key
    return key


def _swap_ok(i: int, j: int, pos, fps, polys, bed_w: float, bed_h: float, cfg: PlacementCfg, keepout, sups=None, spolys=None) -> bool:
    """部品 i と j の位置を入れ替えたとき、全組の本体間隔 ≥ gap_mm、余白、中央帯を満たすか（check_layout と同じ判定を入れ替えた 2 個について）。
    sups（物体原点基準のサポート込みの外形）と spolys（他の部品のベッド座標のそれ）があれば、サポートと他の本体の距離 ≥ support_body_gap_mm も見る。
    距離は間引いた外形で先に見る（_dist。結果は同じ）。"""
    m, g = cfg.margin_mm, cfg.gap_mm
    pi = affinity.translate(fps[i], pos[j][0], pos[j][1])
    pj = affinity.translate(fps[j], pos[i][0], pos[i][1])
    pi_s, pj_s = _moved(simplified(fps[i]), pos[j]), _moved(simplified(fps[j]), pos[i])
    for p in (pi, pj):
        b = p.bounds
        if b[0] < m - 1e-9 or b[1] < m - 1e-9 or b[2] > bed_w - m + 1e-9 or b[3] > bed_h - m + 1e-9:
            return False
        if keepout is not None and p.distance(keepout) < g - 1e-9:
            return False
    if _dist(pi, pj, pi_s, pj_s, g) < g - 1e-9:
        return False
    g2 = cfg.support_body_gap_mm
    use_s = sups is not None and g2 > 0
    si = affinity.translate(sups[i], pos[j][0], pos[j][1]) if use_s and sups[i] is not None else None
    sj = affinity.translate(sups[j], pos[i][0], pos[i][1]) if use_s and sups[j] is not None else None
    si_s = _moved(simplified(sups[i]), pos[j]) if si is not None else None
    sj_s = _moved(simplified(sups[j]), pos[i]) if sj is not None else None
    if si is not None and _dist(si, pj, si_s, pj_s, g2) < g2 - 1e-9:
        return False
    if sj is not None and _dist(sj, pi, sj_s, pi_s, g2) < g2 - 1e-9:
        return False

    def _far(b, bk, d):
        return b[0] > bk[2] + d or bk[0] > b[2] + d or b[1] > bk[3] + d or bk[1] > b[3] + d

    for k, pk in enumerate(polys):
        if k in (i, j):
            continue
        bk = pk.bounds
        pk_s = None     # 他の部品の間引いた外形は要るときだけ作る
        for p, ps in ((pi, pi_s), (pj, pj_s)):
            b = p.bounds
            if not _far(b, bk, g):
                if pk_s is None:
                    pk_s = _moved(simplified(fps[k]), pos[k])
                if _dist(p, pk, ps, pk_s, g) < g - 1e-9:
                    return False
        if use_s:
            for s, ss in ((si, si_s), (sj, sj_s)):      # 入れ替えた部品のサポート vs 他の本体
                if s is not None and not _far(s.bounds, bk, g2):
                    if pk_s is None:
                        pk_s = _moved(simplified(fps[k]), pos[k])
                    if _dist(s, pk, ss, pk_s, g2) < g2 - 1e-9:
                        return False
            sk = spolys[k] if spolys is not None else None     # 他の部品のサポート vs 入れ替えた本体
            if sk is not None:
                sb = sk.bounds
                sk_s = None
                for p, ps in ((pi, pi_s), (pj, pj_s)):
                    if not _far(p.bounds, sb, g2):
                        if sk_s is None:
                            sk_s = _moved(simplified(sups[k]), pos[k])
                        if _dist(sk, p, sk_s, ps, g2) < g2 - 1e-9:
                            return False
    return True


def balance_exposure(specs, pos, bed_w: float, bed_h: float, cfg: PlacementCfg, keepout, rects=None) -> tuple[list, dict]:
    """露光の釣り合い: cvt で決まった位置（升目）を固定し、部品の入れ替えで露光の偏りを減らす（決定的な局所探索）。
    1 回ごとに、種類の違う全ペア (i, j) の入れ替えを試し、目的関数（_balance_key: 主 = 重心のずれ、従 = 4 区画の比。辞書式）が
    最も小さくなる入れ替えのうち、厳密判定（_swap_ok）を通るものを採用。改善が無くなるまで繰り返す。上下の領域をまたぐ入れ替えも可。
    1 種類（全部品が同じ）なら何もしない。戻り値: (新しい位置, 説明)。
    接触組（contact_spread）: 天面が最大 − contact_tol_mm 以上の部品（接触組）があり、全部品ではなく、rects（配置できる領域）が
    あれば、目的関数の先頭に接触の散らばり（領域を contact_point_spacing_mm 間隔の点で表し、各点から最寄りの接触部品の原点までの距離の最大 =
    最大空白の半径。contact_spread_step_mm 単位に丸める）を置く。点 × 升目の距離を前計算し、各点の最寄り・2 番目の接触升目の距離から
    「接触升目 a を外して b を足す」入れ替えを O(点数) で評価する。"""
    n = len(specs)
    cx, cy = bed_w / 2, bed_h / 2
    step = cfg.cvt_balance_offset_step_mm
    keys = [s.key for s in specs]
    mix_cells = mix_cells_for(n, tuple(cfg.cvt_mix_cells), cfg.cvt_mix_min_per_cell) if (cfg.cvt_mix_types and len(set(keys)) > 1) else None
    mix_step = cfg.cvt_mix_step if mix_cells else None
    # 接触組（項が効くのは contact_spread かつ接触組が全部でも空でもなく、領域があるとき）
    cmask, cinfo = contact_group(specs, cfg.contact_tol_mm)
    use_c = bool(cfg.contact_spread) and cmask is not None and rects is not None and len(set(keys)) > 1
    if not cfg.contact_spread:
        cinfo = dict(cinfo, reason="無効（contact_spread = false）。" + cinfo["reason"])
    elif cmask is not None and rects is None:
        cinfo = dict(cinfo, enabled=False, reason="配置できる領域が無い（rects なし）")
    c_step = cfg.contact_spread_step_mm if use_c else None
    cinfo = dict(cinfo, objective=use_c, step_mm=c_step, point_spacing_mm=cfg.contact_point_spacing_mm)
    obj = []
    if use_c:
        obj.append("接触の散らばり（最大空白の半径、%g mm 単位）" % c_step)
    if mix_cells:
        obj += ["種類の偏り（升目 %d × %d の RMS、%g 単位）" % (mix_cells[0], mix_cells[1], mix_step), "種類ごとの重心のずれの最大（%g mm 単位）" % step,
                "全体の重心のずれ", "4 区画の比"]
    else:
        obj += ["重心のずれ（%g mm 単位）" % step, "4 区画の比"]
    if use_c:
        objective = "辞書式: 主 = " + obj[0] + " → " + " → ".join(obj[1:])
    elif mix_cells:
        objective = "辞書式: 主 = %s、次 = %s → %s → %s" % tuple(obj)
    else:
        objective = "辞書式: 主 = %s、従 = %s" % tuple(obj)
    info = dict(enabled=bool(cfg.cvt_balance_exposure), applied=False, swaps=0, objective=objective, offset_step_mm=step,
                mix_cells=list(mix_cells) if mix_cells else None, mix_step=mix_step, contact=cinfo)
    pos = list(pos)
    fps = [s.footprint for s in specs]
    use_s = cfg.support_body_gap_mm > 0 and any(s.support is not None for s in specs)
    sups = [s.support for s in specs] if use_s else None
    w = np.array([part_area(s) for s in specs], float)
    W = float(w.sum())
    slots = list(pos)
    # 種類の偏り: 升目（位置は固定なので升目ごとの個数も固定）× 種類 の個数表。入れ替えで 4 つの要素が動く
    t_of, cell_of, counts, Ct = None, None, None, None
    if mix_cells:
        types, counts = _type_counts(keys, slots, bed_w, bed_h, mix_cells)
        t_of = [types.index(k) for k in keys]
        cell_of = [_cell_index(p[0], p[1], bed_w, bed_h, mix_cells) for p in slots]
        Ct = np.zeros((len(types), 2))       # 種類ごとの外形の重心の和（入れ替えで差し替える）
    # (種類, 升目) ごとの重心の分子と 4 区画の配分（同じ種類は同じ外形・重み）
    first = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    cache: dict = {}

    def term(i: int, slot: int):
        ck = (keys[i], slot)
        if ck not in cache:
            f = first[keys[i]]
            cache[ck] = _exposure_terms(fps[f], slots[slot][0], slots[slot][1], w[f], cx, cy)
        return cache[ck]

    slot_of = list(range(n))
    C = np.zeros(2)
    Q = np.zeros(4)
    for i in range(n):
        c, q = term(i, i)
        C += c
        Q += q
        if Ct is not None:
            Ct[t_of[i]] += c / w[first[keys[i]]]
    cur_mix = _mix_values(counts, Ct, cx, cy) if counts is not None else None
    # 接触の散らばり: 点 × 升目の距離 D と、今の接触升目に対する各点の最寄り（d1、升目 nn）・2 番目（d2）
    D = d1 = d2 = nn = None
    if use_c:
        D = _pt_dist(contact_points(rects, cfg.contact_point_spacing_mm), np.array(slots, float).reshape(-1, 2))
        cinfo["points"] = int(D.shape[0])

    def c_state():
        cs = np.array([slot_of[i] for i in range(n) if cmask[i]])
        sub = D[:, cs]
        if len(cs) >= 2:
            o = np.argpartition(sub, 1, axis=1)[:, :2]
            r = np.arange(len(sub))
            return sub[r, o[:, 0]], sub[r, o[:, 1]], cs[o[:, 0]]
        return sub[:, 0], np.full(len(sub), np.inf), np.full(len(sub), cs[0])

    cur_c = None
    if use_c:
        d1, d2, nn = c_state()
        cur_c = float(d1.max()) if len(d1) else None
    before = _balance_values(C, Q, W, cx, cy, cur_mix, cur_c)
    info["before"] = before
    if not cfg.cvt_balance_exposure:
        info["reason"] = "無効（cvt_balance_exposure = false）"
        info["after"] = before
        return pos, info
    if len(set(keys)) <= 1:
        info["reason"] = "1 種類なので入れ替えても変わらない（飛ばした）"
        info["after"] = before
        return pos, info
    t0 = time.time()
    cur = before
    cur_key = _balance_key(cur, step, mix_step, c_step)

    def _hist(v):
        return dict(offset_mm=v["offset_mm"], quadrant_ratio=v["quadrant_ratio"], type_mix_rms=v.get("type_mix_rms"),
                    max_type_offset_mm=v.get("max_type_offset_mm"), contact_spread_mm=v.get("contact_spread_mm"))

    history = [_hist(cur)]
    swaps_log = []
    rejected = 0
    max_swaps = max(1, n * n)
    while info["swaps"] < max_swaps:
        polys = [affinity.translate(fps[i], pos[i][0], pos[i][1]) for i in range(n)]
        spolys = [(affinity.translate(sups[i], pos[i][0], pos[i][1]) if sups[i] is not None else None) for i in range(n)] if use_s else None
        # 接触組と非接触の入れ替え (a = 接触の升目を外す, b = 非接触の升目を足す) の後の散らばり: max(min(各点の a を除いた最寄り, b までの距離))
        c_after = None
        if use_c:
            nc_slots = [slot_of[i] for i in range(n) if not cmask[i]]
            col = {s_: k for k, s_ in enumerate(nc_slots)}
            Dnc = D[:, nc_slots]
            c_after = {}
            for i in range(n):
                if cmask[i]:
                    a = slot_of[i]
                    base = np.where(nn == a, d2, d1)
                    c_after[a] = np.minimum(base[:, None], Dnc).max(axis=0)
        cands = []
        for i in range(n):
            for j in range(i + 1, n):
                if keys[i] == keys[j]:
                    continue
                si, sj = slot_of[i], slot_of[j]
                ci, qi = term(i, si)
                cj, qj = term(j, sj)
                ci2, qi2 = term(i, sj)
                cj2, qj2 = term(j, si)
                mixv = cur_mix
                if counts is not None:
                    c2 = counts
                    if cell_of[si] != cell_of[sj]:
                        c2 = counts.copy()
                        c2[t_of[i], cell_of[si]] -= 1
                        c2[t_of[i], cell_of[sj]] += 1
                        c2[t_of[j], cell_of[sj]] -= 1
                        c2[t_of[j], cell_of[si]] += 1
                    Ct2 = Ct.copy()
                    Ct2[t_of[i]] += (ci2 - ci) / w[first[keys[i]]]
                    Ct2[t_of[j]] += (cj2 - cj) / w[first[keys[j]]]
                    mixv = _mix_values(c2, Ct2, cx, cy)
                cv = cur_c
                if use_c and cmask[i] != cmask[j]:
                    a, b = (si, sj) if cmask[i] else (sj, si)
                    cv = float(c_after[a][col[b]])
                v = _balance_values(C - ci - cj + ci2 + cj2, Q - qi - qj + qi2 + qj2, W, cx, cy, mixv, cv)
                k2 = _balance_key(v, step, mix_step, c_step)
                if k2 < cur_key:
                    cands.append((k2, i, j, v))
        cands.sort(key=lambda t: (t[0], t[1], t[2]))
        chosen = None
        for k2, i, j, v in cands:
            if _swap_ok(i, j, pos, fps, polys, bed_w, bed_h, cfg, keepout, sups, spolys):
                chosen = (k2, i, j, v)
                break
            rejected += 1
        if chosen is None:
            break
        k2, i, j, v = chosen
        si, sj = slot_of[i], slot_of[j]
        for a, sa, sb in ((i, si, sj), (j, sj, si)):
            c, q = term(a, sa)
            C -= c
            Q -= q
            c, q = term(a, sb)
            C += c
            Q += q
        if counts is not None:
            counts[t_of[i], cell_of[si]] -= 1
            counts[t_of[i], cell_of[sj]] += 1
            counts[t_of[j], cell_of[sj]] -= 1
            counts[t_of[j], cell_of[si]] += 1
            Ct[t_of[i]] += (term(i, sj)[0] - term(i, si)[0]) / w[first[keys[i]]]
            Ct[t_of[j]] += (term(j, si)[0] - term(j, sj)[0]) / w[first[keys[j]]]
            cur_mix = _mix_values(counts, Ct, cx, cy)
        slot_of[i], slot_of[j] = sj, si
        pos[i], pos[j] = pos[j], pos[i]
        if use_c and cmask[i] != cmask[j]:
            d1, d2, nn = c_state()
            cur_c = float(d1.max())
        cur, cur_key = v, k2
        info["swaps"] += 1
        swaps_log.append(dict(a=specs[i].name, b=specs[j].name, **_hist(v)))
        history.append(_hist(v))
    info.update(applied=True, after=cur, history=history, swap_log=swaps_log, rejected_by_constraints=rejected, seconds=time.time() - t0,
                reason=f"入れ替え {info['swaps']} 回" + ("（改善なし）" if not info["swaps"] else ""))
    if rects is not None:
        reg = []
        for (x0, y0, x1, y1) in rects:
            idx = [i for i in range(n) if x0 - 1e-6 <= pos[i][0] <= x1 + 1e-6 and y0 - 1e-6 <= pos[i][1] <= y1 + 1e-6]
            reg.append(dict(count=len(idx), area_mm2=round(float(w[idx].sum()), 2) if idx else 0.0))
        info["regions_after"] = reg
    return pos, info


def layout_metrics(items, bed_w: float, bed_h: float, mix_cells: tuple[int, int] | None = (4, 2), mix_min_per_cell: int = 6,
                   rects=None, contact_tol_mm: float | None = None, contact_point_spacing_mm: float = 2.0,
                   contact_objective: bool = True) -> dict:
    """配置の評価値（items は Placed のリスト。poly はベッド座標）。
    - 最近接の部品間距離（本体間）: 各部品から最も近い他の部品までの距離の 最小・平均・最大
    - サポートと他の本体の最小距離（サポート込みの外形 it.sup があるとき）
    - 露光の重心: 各部品の外形の重心を最大断面（モデル）で重み付けした平均と、プレート中心（W/2, H/2）とのずれ
    - 4 区画（プレート中心で上下・左右に分けた区画）の露光面積: 各部品の最大断面を外形の面積比で区画に配分。比 = 最大 / 最小（最小が 0 なら None）
    - 種類ごと: 個数、外形の重心（等重み）とプレート中心のずれ、升目（mix_cells = 列 × 行、左下から行優先。物体の原点で数える）ごとの個数。
      種類の偏り = 升目ごとの「種類の割合 − 全体の割合」の RMS（升目の個数で重み付け）と最大
    - 接触組（contact。contact_tol_mm と rects（配置できる領域）があるとき）: 天面が最大 − tol 以内の部品、
      接触の散らばり（最大空白の半径）と最も遠い点、升目（種類の偏りと同じ）ごとの接触組の個数。contact_objective は入れ替えの目的関数に入れる設定か"""
    n = len(items)
    out = dict(count=n)
    if n >= 2:
        nn = nearest_gaps([it.poly for it in items])
        out["nearest_gap_mm"] = dict(min=float(min(nn)), mean=float(np.mean(nn)), max=float(max(nn)))
    else:
        out["nearest_gap_mm"] = None
    out["nearest_support_body_gap_mm"] = min_support_body_gap(items) if n >= 2 else None
    cx, cy = bed_w / 2, bed_h / 2
    types = list(dict.fromkeys(it.spec.key for it in items))
    if n:
        cells = mix_cells_for(n, tuple(mix_cells), mix_min_per_cell) if mix_cells else None
        counts = np.zeros((len(types), cells[0] * cells[1])) if cells else None
        bt = []
        for t, k in enumerate(types):
            sel = [it for it in items if it.spec.key == k]
            cs = np.array([[it.poly.centroid.x, it.poly.centroid.y] for it in sel]).mean(axis=0)
            if cells:
                for it in sel:
                    counts[t, _cell_index(it.x, it.y, bed_w, bed_h, cells)] += 1
            bt.append(dict(key=k, name=sel[0].spec.name.split("#")[0], count=len(sel), centroid_mm=[float(cs[0]), float(cs[1])],
                           centroid_offset_mm=[float(cs[0] - cx), float(cs[1] - cy)], offset_mm=float(np.hypot(cs[0] - cx, cs[1] - cy)),
                           cell_counts=counts[t].astype(int).tolist() if cells else None))
        out["by_type"] = bt
        out["max_type_offset_mm"] = max(b["offset_mm"] for b in bt)
        out["type_mix"] = dict(cells=list(cells), cell_totals=counts.sum(axis=0).astype(int).tolist(), **_type_mix(counts)) if cells else None
    else:
        out["by_type"], out["max_type_offset_mm"], out["type_mix"] = [], None, None
    out["contact"] = None
    if contact_tol_mm is not None:
        cells_c = mix_cells_for(n, tuple(mix_cells), mix_min_per_cell) if (n and mix_cells) else None
        out["contact"] = contact_metrics([it.spec for it in items], [(it.x, it.y) for it in items], bed_w, bed_h, rects,
                                         contact_tol_mm, contact_point_spacing_mm, cells_c, objective=contact_objective)
    w = np.array([part_area(it.spec) for it in items], float)
    if n and w.sum() > 0:
        cs = np.array([[it.poly.centroid.x, it.poly.centroid.y] for it in items])
        g = (cs * w[:, None]).sum(axis=0) / w.sum()
        out["exposure_centroid_mm"] = [float(g[0]), float(g[1])]
        out["centroid_offset_mm"] = [float(g[0] - cx), float(g[1] - cy)]
        quads = [box(-1e6, -1e6, cx, cy), box(cx, -1e6, 1e6, cy), box(-1e6, cy, cx, 1e6), box(cx, cy, 1e6, 1e6)]   # 左下・右下・左上・右上
        q = np.zeros(4)
        for it, wi in zip(items, w):
            a = it.poly.area
            if a <= 0:
                continue
            for k, qb in enumerate(quads):
                q[k] += wi * it.poly.intersection(qb).area / a
        out["quadrant_mm2"] = dict(lower_left=float(q[0]), lower_right=float(q[1]), upper_left=float(q[2]), upper_right=float(q[3]))
        out["quadrant_ratio"] = float(q.max() / q.min()) if q.min() > 1e-9 else None
    else:
        out["exposure_centroid_mm"] = out["centroid_offset_mm"] = out["quadrant_mm2"] = out["quadrant_ratio"] = None
    out["plate_center_mm"] = [cx, cy]
    return out
