"""配置（最密充填）。

方式: ボトムレフト充填＋候補点走査。
  - 部品は本体の XY 投影（shapely ポリゴン。サポート・ラフトは含まない）で扱う。
  - 面積の大きい順（同じなら名前順）に、「置ける位置のうち上端が最も低く、次に右端が最も左」の位置に置く。
  - 候補位置は grid_mm 刻みの格子に、既に置いた部品の外接箱の端＋gap にぴったり付く位置を足したもの。
  - 置けるかどうかは本物のポリゴンで判定する（既置部品を gap で膨らませた領域と交わらない、かつ
    プレートを margin で縮めた領域に収まる）。外接箱ではないので、L 字の切り欠きなどに別部品が入る。
  - 乱数は使わない。同じ入力なら同じ結果になる。
  - 入りきらない部品は次のプレートに回す（first-fit decreasing）。空のプレートにも入らなければエラー。
  - 回転は rotations_deg の候補だけ試す。既定は [0]（支給された向きのまま。仮の解釈）。
  - 中央帯（center_keepout。1 層目のベタ塗りの切れ目の上にモデル・サポートを置かない）: 印刷領域の中央を横切る
    幅 cut_width + 2×clearance の帯を既置部品と同じ障害物として扱う（gap_mm で膨らませた領域と交わらない）。
    充填は帯の上下（または左右）それぞれで行われる。
  - 露光面積上限（max_exposure_pct）。分母（exposure_area_basis）は既定で「配置できる面積」
    = (W − 2 margin)(H − 2 margin) − 中央帯（clearance 込み）の面積。"display" なら印刷領域全体。見積もりはモデルの断面のみ。
  - 部品 1 種類（place_grid）: 中央帯で分かれた領域ごとに完全な格子（列 × 行）だけを候補にし、合計個数 N の充填率
    （最大断面 × N ÷ 分母）が目標 ± exposure_tolerance_pct に入る中で目標に最も近い N（同点なら多い方）を選ぶ。無ければ目標以下で最大（警告）。
    配置は均等割り（部品どうしと領域の端の間隔を同じにする。等間隔が gap_mm 未満の格子は候補から外す）。
    ジョブの残りが N 未満ならその個数が入る格子（余りの出ない列 × 行で最も近いもの）。残りは次のプレート。
  - 複数種類: 面積の大きい順の左下詰め（固定 gap、露光上限で個数を切る。入りきらない分は次のプレート）で個数を決める。
  - レイアウト（layout）: "auto"（既定）は、1 種類でプレートの個数が格子の満杯（目標 ± 許容の N）なら格子、
    それ以外（個数が N 未満のプレート、複数種類）は均等分散（cvt.py の重心ボロノイ分割）。cvt が間隔・余白・中央帯を満たせなければ
    その個数の格子（1 種類）／左下詰め（複数種類）にフォールバックして警告。"grid" / "rows" は従来の方式（1 種類は格子、複数種類は
    左下詰めの後に行ごとの均等割り = equalize_rows。仮の方式）、"cvt" は満杯のプレートも cvt。
  - 接触組（contact_spread）: 部品の高さ（PartSpec.data["height_mm"]）から天面が最大 − contact_tol_mm 以内の部品を
    接触組とし、cvt の入れ替えで散らす（cvt.balance_exposure）。評価値（plate_metrics → layout_metrics の contact）は全レイアウトで出す。
"""
from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

from .config import PlacementCfg
from .cvt import cvt_layout, layout_metrics, min_support_body_gap, nearest_gaps


@dataclass
class PartSpec:
    """配置する 1 個の物体。key は部品（STL）を識別する文字列、name は物体名（例 block#1）。
    data: area_per_layer_mm2（層ごとの断面積）、height_mm（部品の高さ = メッシュの Z 範囲。接触組の判定に使う）。"""
    key: str
    name: str
    footprint: Polygon | MultiPolygon
    data: dict = field(default_factory=dict)
    support: Polygon | MultiPolygon | None = None   # サポート込みの外形（型の投影。物体原点基準）。None なら本体だけで配置する


@dataclass
class Placed:
    spec: PartSpec
    x: float
    y: float
    rot_deg: float
    poly: Polygon | MultiPolygon

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def sup(self) -> Polygon | MultiPolygon | None:
        """サポート込みの外形をベッド座標に（spec.support が無ければ None。回転は 0 のみ対応）。"""
        if self.spec.support is None:
            return None
        s = affinity.rotate(self.spec.support, self.rot_deg, origin=(0, 0)) if self.rot_deg else self.spec.support
        return affinity.translate(s, self.x, self.y)


def _candidates(lo: float, hi: float, grid: float, extra: list[float]) -> np.ndarray:
    if hi < lo - 1e-9:
        return np.zeros(0)
    vals = list(np.arange(lo, hi + 1e-9, grid))
    vals += [v for v in extra if lo - 1e-9 <= v <= hi + 1e-9]
    vals = sorted(set(round(v, 6) for v in vals))
    return np.array(vals)


class Plate:
    def __init__(self, bed_w: float, bed_h: float, cfg: PlacementCfg, gap: float | None = None):
        self.bed_w, self.bed_h, self.cfg = bed_w, bed_h, cfg
        self.gap = cfg.gap_mm if gap is None else float(gap)     # 部品どうしの間隔（露光面積上限で広げた値）
        self.exposure: dict | None = None                        # 露光面積の見積もり（place_all が入れる）
        self.layout: str | None = None                           # 採用したレイアウト（grid / cvt / fallback / rows / fixed）
        self.warnings: list[str] = []                            # 配置の警告（cvt のフォールバックなど）
        self.items: list[Placed] = []
        self.occupied = None
        self._inner = box(cfg.margin_mm, cfg.margin_mm, bed_w - cfg.margin_mm, bed_h - cfg.margin_mm)
        self._inner_p = prep(self._inner.buffer(1e-6))
        self._occ_p = None
        self._edges_x: list[float] = []
        self._edges_y: list[float] = []
        self._edge_gaps_x: list[float] = []     # 各端に足す間隔（帯は gap_mm、部品は self.gap）
        self._edge_gaps_y: list[float] = []
        # サポートと他の本体の間隔（support_body_gap_mm）: 置いたサポートの外形（候補の本体が避ける）と、
        # 置いた本体（候補のサポートが避ける）。候補位置には「置いたサポートの端 + 間隔」「置いた本体の端 + 間隔 − 候補のサポートの端」も足す
        self.occupied_sup = None
        self._occ_sup_p = None
        self._occ_sbg_p = None
        self._sup_edges_x: list[float] = []
        self._sup_edges_y: list[float] = []
        self._body_edges_x: list[float] = []
        self._body_edges_y: list[float] = []
        self.keepout = keepout_band(bed_w, bed_h, cfg)
        if self.keepout is not None:
            self._keep_p = prep(self.keepout.buffer(cfg.gap_mm - 1e-6))
            b = self.keepout.bounds
            if cfg.center_keepout.axis == "x":
                self._edges_y.append(b[3])      # 帯の上端＋gap_mm にぴったり付く候補
                self._edge_gaps_y.append(cfg.gap_mm)
            else:
                self._edges_x.append(b[2])
                self._edge_gaps_x.append(cfg.gap_mm)
        else:
            self._keep_p = None

    def _try(self, spec: PartSpec):
        cfg = self.cfg
        sbg = cfg.support_body_gap_mm
        best = None
        for rot in cfg.rotations_deg:
            fp = affinity.rotate(spec.footprint, rot, origin=(0, 0)) if rot else spec.footprint
            sp = None
            if spec.support is not None and sbg > 0:
                sp = affinity.rotate(spec.support, rot, origin=(0, 0)) if rot else spec.support
            minx, miny, maxx, maxy = fp.bounds
            ex = [e + g - minx for e, g in zip(self._edges_x, self._edge_gaps_x)] + [e + sbg - minx for e in self._sup_edges_x]
            ey = [e + g - miny for e, g in zip(self._edges_y, self._edge_gaps_y)] + [e + sbg - miny for e in self._sup_edges_y]
            if sp is not None:
                sb = sp.bounds
                ex += [e + sbg - sb[0] for e in self._body_edges_x]
                ey += [e + sbg - sb[1] for e in self._body_edges_y]
            xs = _candidates(cfg.margin_mm - minx, self.bed_w - cfg.margin_mm - maxx, cfg.grid_mm, ex)
            ys = _candidates(cfg.margin_mm - miny, self.bed_h - cfg.margin_mm - maxy, cfg.grid_mm, ey)
            found = None
            for y in ys:
                if best is not None and y + maxy > best[0][0] + 1e-9:
                    break
                for x in xs:
                    cand = affinity.translate(fp, float(x), float(y))
                    if not self._inner_p.contains(cand):
                        continue
                    if self._occ_p is not None and self._occ_p.intersects(cand):
                        continue
                    if self._keep_p is not None and self._keep_p.intersects(cand):
                        continue
                    if self._occ_sup_p is not None and self._occ_sup_p.intersects(cand):
                        continue
                    if sp is not None and self._occ_sbg_p is not None and self._occ_sbg_p.intersects(affinity.translate(sp, float(x), float(y))):
                        continue
                    found = (float(x), float(y), cand)
                    break
                if found:
                    break
            if found:
                x, y, cand = found
                key = (y + maxy, x + maxx)
                if best is None or key < best[0]:
                    best = (key, rot, x, y, cand)
        return best

    def add(self, spec: PartSpec) -> bool:
        best = self._try(spec)
        if best is None:
            return False
        _, rot, x, y, cand = best
        it = Placed(spec=spec, x=x, y=y, rot_deg=float(rot), poly=cand)
        self.items.append(it)
        self.occupied = cand if self.occupied is None else unary_union([self.occupied, cand])
        self._occ_p = prep(self.occupied.buffer(self.gap - 1e-6))
        b = cand.bounds
        self._edges_x.append(b[2])
        self._edges_y.append(b[3])
        self._edge_gaps_x.append(self.gap)
        self._edge_gaps_y.append(self.gap)
        sbg = self.cfg.support_body_gap_mm
        if sbg > 0:
            self._occ_sbg_p = prep(self.occupied.buffer(sbg - 1e-6))
            self._body_edges_x.append(b[2])
            self._body_edges_y.append(b[3])
            s = it.sup
            if s is not None:
                self.occupied_sup = s if self.occupied_sup is None else unary_union([self.occupied_sup, s])
                self._occ_sup_p = prep(self.occupied_sup.buffer(sbg - 1e-6))
                self._sup_edges_x.append(s.bounds[2])
                self._sup_edges_y.append(s.bounds[3])
        return True

    def min_support_body_gap(self) -> float | None:
        """置いた部品のサポート込みの外形と他の部品の本体の最小距離 [mm]（サポートの外形が無ければ None）。"""
        return min_support_body_gap(self.items)

    def min_gap(self) -> float:
        """置いた部品本体どうしの最小 XY 距離 [mm]（1 個以下なら inf）。"""
        return min(nearest_gaps([it.poly for it in self.items]), default=float("inf"))

    def min_margin(self) -> float:
        """部品本体とプレート端の最小距離 [mm]。"""
        if not self.items:
            return float("inf")
        b = self.occupied.bounds
        return float(min(b[0], b[1], self.bed_w - b[2], self.bed_h - b[3]))

    def min_keepout_distance(self) -> float | None:
        """部品本体と中央帯（切れ目 ± clearance）の最小距離 [mm]。帯が無効なら None、部品が無ければ inf。"""
        if self.keepout is None:
            return None
        if not self.items:
            return float("inf")
        return float(self.occupied.distance(self.keepout))


def keepout_band(bed_w: float, bed_h: float, cfg: PlacementCfg):
    """配置で避ける中央帯のポリゴン（ベッド座標 mm）。無効なら None。"""
    k = cfg.center_keepout
    if not k.enabled:
        return None
    c, h = k.center_mm(bed_w, bed_h), k.half_keepout_mm
    return box(0, c - h, bed_w, c + h) if k.axis == "x" else box(c - h, 0, c + h, bed_h)


def exposure_profile(specs: list[PartSpec]) -> np.ndarray:
    """部品群の層ごとの断面積の合計 [mm²]（部品は同じ高さ 0 から始まるので層番号で揃う）。"""
    n = max((len(s.data.get("area_per_layer_mm2") or []) for s in specs), default=0)
    out = np.zeros(n)
    for s in specs:
        a = np.asarray(s.data.get("area_per_layer_mm2") or [], float)
        out[:len(a)] += a
    return out


def max_count_by_exposure(order: list[PartSpec], limit_mm2: float) -> int:
    """order の先頭から順に足していき、層ごとの断面積の合計の最大値が limit_mm2 以下に収まる最大個数。
    1 個目は常に許す（1 個で超える部品はそのまま置いて検査で NG にする）。"""
    total = np.zeros(0)
    n = 0
    for s in order:
        a = np.asarray(s.data.get("area_per_layer_mm2") or [], float)
        if len(a) > len(total):
            total = np.concatenate([total, np.zeros(len(a) - len(total))])
        new = total.copy()
        new[:len(a)] += a
        if n >= 1 and new.max(initial=0.0) > limit_mm2 + 1e-9:
            break
        total = new
        n += 1
    return n


def _fill(specs: list[PartSpec], bed_w: float, bed_h: float, cfg: PlacementCfg, gap: float) -> tuple[Plate, list[PartSpec]]:
    plate = Plate(bed_w, bed_h, cfg, gap)
    left = [s for s in specs if not plate.add(s)]
    return plate, left


def regions(bed_w: float, bed_h: float, cfg: PlacementCfg) -> list[tuple[float, float, float, float]]:
    """配置できる領域 [(x0, y0, x1, y1), ...]（余白を除き、中央帯（clearance 込み）で分けたもの。下／左が先）。"""
    m = cfg.margin_mm
    inner = (m, m, bed_w - m, bed_h - m)
    k = cfg.center_keepout
    if not k.enabled:
        return [inner]
    c, h = k.center_mm(bed_w, bed_h), k.half_keepout_mm
    if k.axis == "x":
        return [(m, m, bed_w - m, c - h), (m, c + h, bed_w - m, bed_h - m)]
    return [(m, m, c - h, bed_h - m), (c + h, m, bed_w - m, bed_h - m)]


def equal_spacing(length: float, size: float, n: int) -> float:
    """長さ length に大きさ size の部品を n 個、部品どうしと両端を同じ間隔で並べたときの間隔（n + 1 箇所）。"""
    return (length - n * size) / (n + 1) if n > 0 else length


def effective_gaps(spec: PartSpec, cfg: PlacementCfg) -> tuple[float, float]:
    """格子（同じ部品を並べる）で隣との X / Y の間隔に要る値。本体間 gap_mm と、サポートの外接矩形が本体の外接矩形から出る分 + support_body_gap_mm の大きい方
    （外接矩形で見るので安全側。隣の行は Y で離れるので斜めの組は見なくてよい）。"""
    gx = gy = cfg.gap_mm
    if spec.support is not None and cfg.support_body_gap_mm > 0:
        minx, miny, maxx, maxy = spec.footprint.bounds
        sb = spec.support.bounds
        g = cfg.support_body_gap_mm
        gx = max(gx, sb[2] - maxx + g, minx - sb[0] + g)
        gy = max(gy, sb[3] - maxy + g, miny - sb[1] + g)
    return gx, gy


def pair_checker(spec: PartSpec, cfg: PlacementCfg):
    """同じ部品のコピーを (dx, dy) ずらして置いたときに間隔が足りるか（本物の外形。grid_nest）。
    本体どうし gap_mm、サポートの外形（spec.support）と他の本体 support_body_gap_mm を両方向に見る（(dx, dy) と (−dx, −dy) は同じ結果）。
    画素格子への丸めの余裕 cvt_safety_mm を足して判定する。"""
    s = cfg.cvt_safety_mm
    fp = spec.footprint
    body = prep(fp.buffer(cfg.gap_mm + s - 1e-6))
    sp = spec.support if (spec.support is not None and cfg.support_body_gap_mm > 0) else None
    if sp is not None:
        body_s = prep(fp.buffer(cfg.support_body_gap_mm + s - 1e-6))
        sup_s = prep(sp.buffer(cfg.support_body_gap_mm + s - 1e-6))

    def ok(dx: float, dy: float) -> bool:
        b = affinity.translate(fp, dx, dy)
        if body.intersects(b):
            return False
        if sp is not None and (body_s.intersects(affinity.translate(sp, dx, dy)) or sup_s.intersects(b)):
            return False
        return True
    return ok


def _axis_options(length: float, size: float, gap: float, edge_nest: float, pair_ok_axis) -> list[tuple[int, float, float, str]]:
    """1 軸の並べ方の候補 [(個数, 端の間隔, ピッチ, 方式)]。"equal" = 外接矩形の均等割り（部品どうしと端の間隔が同じ。間隔 ≥ gap）、
    "nest" = 外接矩形の均等割りでは入らない個数を、端を edge_nest にして余りをピッチに配り、本物の外形で判定して入れる（pair_ok_axis(ピッチの k 倍) が
    外接矩形が gap 以上離れる所まで全部 True。個数を 1 つずつ増やし、最初に入らなかった所で止める）。pair_ok_axis が None なら equal だけ。"""
    out = []
    if size <= 0:
        return out
    nmax = int((length + gap) // (size + gap))
    while nmax > 0 and equal_spacing(length, size, nmax) < gap - 1e-9:
        nmax -= 1
    for n in range(1, nmax + 1):
        sp = equal_spacing(length, size, n)
        out.append((n, sp, size + sp, "equal"))
    if pair_ok_axis is not None:
        n = max(nmax + 1, 2)
        while True:
            pitch = (length - size - 2 * edge_nest) / (n - 1)
            if pitch <= 1e-9:
                break
            ks = [k for k in range(1, n) if k * pitch < size + gap - 1e-9]
            if not all(pair_ok_axis(k * pitch) for k in ks):
                break
            out.append((n, edge_nest, pitch, "nest"))
            n += 1
    return out


def grid_candidates(bed_w: float, bed_h: float, cfg: PlacementCfg, w: float, h: float, area_max_mm2: float, basis_mm2: float,
                    full_width: bool = True, gaps: tuple[float, float] | None = None, pair_ok=None) -> list[dict]:
    """部品 1 種類（外接矩形 w × h、最大断面 area_max_mm2）の完全な格子の候補。領域ごとの (列, 行) の組み合わせと合計個数 N、充填率。
    等間隔（両端込み）が間隔（gaps = (X, Y)。省略時は gap_mm。サポート込みなら effective_gaps）未満になる格子は除く。
    pair_ok（pair_checker。grid_nest）を渡すと、等間隔では入らない列数・行数を本物の外形で判定して足す（入れ子。端は gap_mm + cvt_safety_mm、
    余りは部品の間隔に配る。両方の軸が入れ子なら斜めの組も判定する）。候補の spacing に領域ごとの端の間隔・ピッチ・方式を入れる。
    full_width=True なら列数は幅に入る最大（余りを列の間隔に回さない。仮）、False なら列数も 1 から最大まで（ジョブの残りをちょうど入れるとき）。"""
    gx, gy = gaps if gaps is not None else (cfg.gap_mm, cfg.gap_mm)
    edge_nest = cfg.gap_mm + cfg.cvt_safety_mm
    regs = regions(bed_w, bed_h, cfg)
    per_region = []
    for (x0, y0, x1, y1) in regs:
        rw, rh = x1 - x0, y1 - y0
        opts = [((0, 0), None)]
        xo = _axis_options(rw, w, gx, edge_nest, (lambda t: pair_ok(t, 0.0)) if pair_ok is not None else None)
        yo = _axis_options(rh, h, gy, edge_nest, (lambda t: pair_ok(0.0, t)) if pair_ok is not None else None)
        if full_width and xo:
            xo = [max(xo, key=lambda o: o[0])]
        for c, ex, px, mx in xo:
            for r, ey, py, my in yo:
                if mx == "nest" and my == "nest":
                    # 両方の軸が入れ子: 外接矩形が両方向とも近い斜めの組も本物の外形で判定する
                    ii = [i for i in range(1, c) if i * px < w + gx - 1e-9]
                    jj = [j for j in range(1, r) if j * py < h + gy - 1e-9]
                    if not all(pair_ok(i * px, sj * j * py) for i in ii for j in jj for sj in (1, -1)):
                        continue
                opts.append(((c, r), dict(cols=c, rows=r, edge_x_mm=ex, pitch_x_mm=px, mode_x=mx, edge_y_mm=ey, pitch_y_mm=py, mode_y=my)))
        per_region.append(opts)
    out = []
    import itertools
    for combo in itertools.product(*per_region):
        n = sum(c * r for (c, r), _ in combo)
        if n == 0:
            continue
        out.append(dict(grid=[g for g, _ in combo], n=n, pct=area_max_mm2 * n / basis_mm2 * 100.0 if basis_mm2 > 0 else 0.0,
                        spacing=[sp for _, sp in combo], nest=any(sp is not None and "nest" in (sp["mode_x"], sp["mode_y"]) for _, sp in combo)))
    return out


def _tie(c: dict):
    """同じ N の中では、領域間で行数が近く、列数の多いものを優先。"""
    rows = [r for _, r in c["grid"]]
    return (max(rows) - min(rows), -sum(cc for cc, _ in c["grid"]))


def choose_grid(cands: list[dict], target_pct: float, tol_pct: float, want: int | None = None,
                cands_any_cols: list[dict] | None = None) -> tuple[dict | None, str]:
    """候補から格子を選ぶ。
    1. 充填率が目標 ± tol に入る中で目標に最も近い N（同点なら多い方）。無ければ目標以下で最大の N（警告）。
    2. want（ジョブの残り個数）が 1. の N より少ないときは、want 個が余りなく入る格子（列数も自由 cands_any_cols から）、
       無ければ want 以下で最大の N（残りは次のプレート）。戻り値 (候補, 理由)。"""
    if not cands:
        return None, "格子の候補が無い"
    in_band = [c for c in cands if abs(c["pct"] - target_pct) <= tol_pct + 1e-9]
    if in_band:
        best, why = min(in_band, key=lambda c: (abs(c["pct"] - target_pct), -c["n"], _tie(c))), f"充填率が目標 {target_pct:g} ± {tol_pct:g} % に入る中で目標に最も近い"
    else:
        under = [c for c in cands if c["pct"] <= target_pct + 1e-9]
        if under:
            best, why = min(under, key=lambda c: (-c["n"], _tie(c))), f"目標 {target_pct:g} ± {tol_pct:g} % に入る格子が無いので目標以下で最大（警告）"
        else:
            best, why = min(cands, key=lambda c: (c["n"], _tie(c))), "目標以下の格子が無いので最小の格子（警告）"
    if want is not None and want < best["n"]:
        pool = (cands_any_cols or cands)
        exact = [c for c in pool if c["n"] == want]
        if exact:
            return min(exact, key=_tie), f"ジョブの残り {want} 個がそのまま入る格子"
        under = [c for c in pool if c["n"] < want]
        if under:
            bn = max(c["n"] for c in under)
            return min([c for c in under if c["n"] == bn], key=_tie), f"ジョブの残り {want} 個を余りなく入れる格子が無いので {bn} 個（残りは次のプレート）"
    return best, why


def grid_layout(bed_w: float, bed_h: float, cfg: PlacementCfg, w: float, h: float, grid: list[tuple[int, int]],
                spacing: list[dict | None] | None = None) -> list[dict]:
    """領域ごとの格子を均等割り（部品どうしと領域の端の間隔を同じ）で座標にする。戻り値は下の領域から、行は下から、列は左から。
    (x, y) は部品の外接矩形の中心（load_part が外接箱中心を原点にしているので物体の原点）。
    spacing（grid_candidates の候補の spacing）で入れ子（mode "nest"）の軸は、端の間隔 + ピッチ × 番号 で置く。"""
    out = []
    for k, ((x0, y0, x1, y1), (c, r)) in enumerate(zip(regions(bed_w, bed_h, cfg), grid)):
        if c == 0 or r == 0:
            continue
        sx, sy = equal_spacing(x1 - x0, w, c), equal_spacing(y1 - y0, h, r)
        spk = spacing[k] if spacing else None
        nx = spk is not None and spk["mode_x"] == "nest"
        ny = spk is not None and spk["mode_y"] == "nest"
        for j in range(r):
            for i in range(c):
                x = x0 + spk["edge_x_mm"] + w / 2 + spk["pitch_x_mm"] * i if nx else x0 + sx * (i + 1) + w * i + w / 2
                y = y0 + spk["edge_y_mm"] + h / 2 + spk["pitch_y_mm"] * j if ny else y0 + sy * (j + 1) + h * j + h / 2
                out.append(dict(x=x, y=y, region=len(out) and None, col=i, row=j, spacing_x=sx, spacing_y=sy))
    for k, o in enumerate(out):
        o["index"] = k
    return out


def _items_from_positions(plate: "Plate", specs: list[PartSpec], positions) -> None:
    """位置（物体の原点）から Placed を作って plate に入れる。"""
    plate.items = []
    for spec, (x, y) in zip(specs, positions):
        plate.items.append(Placed(spec=spec, x=float(x), y=float(y), rot_deg=0.0, poly=affinity.translate(spec.footprint, x, y)))
    plate.occupied = unary_union([it.poly for it in plate.items]) if plate.items else None


def _cvt_compute(specs: list[PartSpec], bed_w: float, bed_h: float, cfg: PlacementCfg, keepout, pixel_mm) -> tuple:
    """cvt の計算だけ（別プロセスでも動かせるよう、戻り値は (ok, 位置, 違反, 説明) の pickle できる値）。"""
    t0 = time.time()
    res = cvt_layout(specs, bed_w, bed_h, cfg, regions(bed_w, bed_h, cfg), keepout, pixel_mm=pixel_mm)
    return res.ok, res.positions, res.violations, dict(res.info, seconds=time.time() - t0)


def _apply_cvt(plate: "Plate", specs: list[PartSpec], bed_w: float, bed_h: float, cfg: PlacementCfg, pixel_mm, fallback_label: str,
               computed: tuple | None = None) -> dict:
    """plate の部品（specs）を cvt で配置し直す。全組の間隔・余白・中央帯を満たせば置き換え、満たさなければ plate はそのまま（フォールバック）。
    computed: 別に計算した _cvt_compute の結果（None ならここで計算する）。戻り値: 配置の説明（method = "cvt" / "fallback"）。"""
    ok, positions, violations, info = computed if computed is not None else _cvt_compute(specs, bed_w, bed_h, cfg, plate.keepout, pixel_mm)
    info = dict(info)
    if ok:
        _items_from_positions(plate, specs, positions)
        info["reason"] = "Lloyd 法"
        return info
    info["method"] = "fallback"
    info["fallback"] = fallback_label
    info["reason"] = f"cvt が間隔・余白・中央帯を満たせなかったので {fallback_label} にフォールバック（警告）"
    info["warning"] = info["reason"] + ": " + "、".join(violations[:5])
    return info


def _use_cvt(cfg: PlacementCfg, n: int, n_full: int | None) -> bool:
    """auto: 1 種類で満杯（格子の N）なら grid、それ以外は cvt。n_full=None は複数種類。"""
    if cfg.layout == "cvt":
        return True
    if cfg.layout in ("grid", "rows"):
        return False
    return n_full is None or n < n_full


def plate_metrics(items, bed_w: float, bed_h: float, cfg: PlacementCfg, layout: str | None) -> dict:
    """配置の評価値（cvt.layout_metrics に設定の値と配置できる領域を渡す）。接触組の項が入れ替えの目的関数に入るのは
    contact_spread と cvt_balance_exposure が有効で、レイアウトが cvt のときだけ（それ以外は評価だけ）。"""
    return layout_metrics(items, bed_w, bed_h, mix_cells=tuple(cfg.cvt_mix_cells), mix_min_per_cell=cfg.cvt_mix_min_per_cell,
                          rects=regions(bed_w, bed_h, cfg), contact_tol_mm=cfg.contact_tol_mm,
                          contact_point_spacing_mm=cfg.contact_point_spacing_mm,
                          contact_objective=bool(cfg.contact_spread and cfg.cvt_balance_exposure and layout == "cvt"))


def _finish(plate: "Plate", bed_w: float, bed_h: float, cfg: PlacementCfg, layout: str, info: dict | None) -> None:
    """採用したレイアウト・評価値・警告をプレートに付ける。"""
    plate.layout = layout
    if plate.exposure is not None:
        plate.exposure["layout"] = layout
        if info is not None:
            plate.exposure["grid"] = info
        plate.exposure["layout_eval"] = plate_metrics(plate.items, bed_w, bed_h, cfg, layout)
        w = (plate.exposure.get("grid") or {}).get("warning")
        if w and layout == "fallback":
            plate.warnings.append(w)


def place_grid(specs: list[PartSpec], bed_w: float, bed_h: float, cfg: PlacementCfg, pixel_mm=None) -> list[Plate]:
    """部品 1 種類: 完全な格子（列 × 行）を領域ごとに選び、均等割りで配置する。残りは次のプレート。
    layout が auto でプレートの個数が格子の満杯（目標 ± 許容の N）に届かないとき、または cvt のときは、同じ個数を均等分散（cvt）で置き直す
    （満たせなければこの格子にフォールバック）。"""
    fp = specs[0].footprint
    minx, miny, maxx, maxy = fp.bounds
    w, h = maxx - minx, maxy - miny
    area = np.asarray(specs[0].data.get("area_per_layer_mm2") or [0.0], float)
    area_max = float(area.max()) if len(area) else 0.0
    areas = cfg.exposure_areas(bed_w, bed_h)
    basis = areas["basis_mm2"]
    gaps = effective_gaps(specs[0], cfg)
    pair_ok = pair_checker(specs[0], cfg) if cfg.grid_nest else None
    cands = grid_candidates(bed_w, bed_h, cfg, w, h, area_max, basis, full_width=True, gaps=gaps, pair_ok=pair_ok)
    cands_any = grid_candidates(bed_w, bed_h, cfg, w, h, area_max, basis, full_width=False, gaps=gaps, pair_ok=pair_ok)
    if not cands:
        raise RuntimeError(f"{specs[0].name} ({w:.1f}×{h:.1f} mm) は空のプレート（{bed_w}×{bed_h} mm、余白 {cfg.margin_mm} mm）にも入らない")
    full, _ = choose_grid(cands, cfg.max_exposure_pct, cfg.exposure_tolerance_pct)
    plates: list[Plate] = []
    remaining = list(specs)
    while remaining:
        chosen, why = choose_grid(cands, cfg.max_exposure_pct, cfg.exposure_tolerance_pct, want=len(remaining), cands_any_cols=cands_any)
        n = chosen["n"]
        layout = grid_layout(bed_w, bed_h, cfg, w, h, [tuple(g) for g in chosen["grid"]], chosen.get("spacing"))
        plate = Plate(bed_w, bed_h, cfg)
        take, remaining = remaining[:n], remaining[n:]
        for spec, pos in zip(take, layout):
            cand = affinity.translate(spec.footprint, pos["x"] - (minx + maxx) / 2, pos["y"] - (miny + maxy) / 2)
            plate.items.append(Placed(spec=spec, x=pos["x"] - (minx + maxx) / 2, y=pos["y"] - (miny + maxy) / 2, rot_deg=0.0, poly=cand))
        plate.occupied = unary_union([it.poly for it in plate.items])
        sp = [(g, equal_spacing(x1 - x0, w, g[0]) if g[0] else None, equal_spacing(y1 - y0, h, g[1]) if g[1] else None)
              for g, (x0, y0, x1, y1) in zip(chosen["grid"], regions(bed_w, bed_h, cfg))]
        nest = bool(chosen.get("nest"))
        # 入れ子の格子は外接矩形の間隔が本体の間隔ではないので、本物の外形どうしの最小距離
        plate.gap = (plate.min_gap() if len(plate.items) >= 2 else cfg.gap_mm) if nest else \
            min([v for _, sx, sy in sp for v in (sx, sy) if v is not None], default=cfg.gap_mm)
        spacing_info = []
        for k, (g, sx, sy) in enumerate(sp):
            d = dict(cols=g[0], rows=g[1], x_mm=sx, y_mm=sy)
            spk = (chosen.get("spacing") or [None] * len(sp))[k]
            if spk is not None:
                d.update(mode_x=spk["mode_x"], mode_y=spk["mode_y"], edge_x_mm=spk["edge_x_mm"], edge_y_mm=spk["edge_y_mm"],
                         pitch_x_mm=spk["pitch_x_mm"], pitch_y_mm=spk["pitch_y_mm"])
            spacing_info.append(d)
        li = int(np.argmax(area)) if len(area) else -1
        grid_info = dict(method="grid", regions=[list(r) for r in regions(bed_w, bed_h, cfg)], part_wh=[w, h], min_gaps_xy=list(gaps),
                         chosen=[list(g) for g in chosen["grid"]], reason=why, full_n=full["n"],
                         spacing=spacing_info, nest=nest, grid_nest=cfg.grid_nest,
                         candidates=sorted([dict(grid=c["grid"], n=c["n"], pct=round(c["pct"], 2)) for c in cands
                                            if abs(c["pct"] - cfg.max_exposure_pct) <= cfg.exposure_tolerance_pct + 1e-9],
                                           key=lambda c: -c["n"])[:40],
                         warning=None if "警告" not in why else why)
        plate.exposure = dict(enabled=cfg.max_exposure_pct > 0, limit_pct=cfg.max_exposure_pct, tolerance_pct=cfg.exposure_tolerance_pct,
                              bed_area_mm2=basis, areas=areas, max_count=n, placed=len(take),
                              estimate_mm2=area_max * len(take), estimate_layer=li, estimate_pct=area_max * len(take) / basis * 100 if basis else 0.0,
                              gap_mm=plate.gap, gap_min_mm=cfg.gap_mm, grid=grid_info)
        if _use_cvt(cfg, n, full["n"]):
            info = _apply_cvt(plate, take, bed_w, bed_h, cfg, pixel_mm, f"格子 {' + '.join(f'{c}×{r}' for c, r in chosen['grid'])}")
            info["grid_fallback"] = grid_info
            info["full_n"] = full["n"]
            info["why_count"] = why
            if info["method"] == "cvt":
                plate.gap = plate.min_gap() if len(plate.items) >= 2 else cfg.gap_mm
                plate.exposure["gap_mm"] = plate.gap
            _finish(plate, bed_w, bed_h, cfg, info["method"], info)
        else:
            _finish(plate, bed_w, bed_h, cfg, "grid", None)
        plates.append(plate)
    return plates


def equalize_rows(plate: Plate, bed_w: float, bed_h: float, cfg: PlacementCfg) -> None:
    """複数種類（仮の方式）: 左下詰めの結果を、領域ごとに「y の範囲が重なる部品の帯（行）」にまとめ、
    行の中で（x の順に）幅方向に等間隔、行どうしを高さ方向に等間隔に配り直す。等間隔が gap_mm 未満になる方向は動かさない。"""
    regs = regions(bed_w, bed_h, cfg)
    for (x0, y0, x1, y1) in regs:
        items = [it for it in plate.items if y0 - 1e-6 <= it.poly.bounds[1] and it.poly.bounds[3] <= y1 + 1e-6]
        if not items:
            continue
        # y の範囲が重なるものを同じ行にまとめる（推移的に）
        order = sorted(items, key=lambda it: it.poly.bounds[1])
        bands: list[list] = []
        for it in order:
            lo, hi = it.poly.bounds[1], it.poly.bounds[3]
            if bands and lo < bands[-1][1] - 1e-9:
                bands[-1][0].append(it)
                bands[-1][1] = max(bands[-1][1], hi)
            else:
                bands.append([[it], hi])
        rows = [b[0] for b in bands]
        heights = [max(it.poly.bounds[3] for it in r) - min(it.poly.bounds[1] for it in r) for r in rows]
        sy = (y1 - y0 - sum(heights)) / (len(rows) + 1)
        move_y = sy >= cfg.gap_mm - 1e-9
        ycur = y0
        for row, hh in zip(rows, heights):
            row_bottom = min(it.poly.bounds[1] for it in row)
            row_sorted = sorted(row, key=lambda it: it.poly.bounds[0])
            widths = [it.poly.bounds[2] - it.poly.bounds[0] for it in row_sorted]
            # x の範囲が重なる部品が同じ行にあるときは x を動かさない（積み重なっているので幅方向の等間隔が定義できない）
            overlap_x = any(row_sorted[i].poly.bounds[2] > row_sorted[i + 1].poly.bounds[0] + 1e-9 for i in range(len(row_sorted) - 1))
            sx = (x1 - x0 - sum(widths)) / (len(row_sorted) + 1)
            move_x = (not overlap_x) and sx >= cfg.gap_mm - 1e-9
            xcur = x0
            dy = (ycur + sy - row_bottom) if move_y else 0.0
            for it, ww in zip(row_sorted, widths):
                b = it.poly.bounds
                dx = (xcur + sx - b[0]) if move_x else 0.0
                it.poly = affinity.translate(it.poly, dx, dy)
                it.x, it.y = it.x + dx, it.y + dy
                xcur = (xcur + sx + ww) if move_x else b[2]
            ycur += (sy if move_y else 0.0) + hh
    plate.occupied = unary_union([it.poly for it in plate.items]) if plate.items else None


def place_all(specs: list[PartSpec], bed_w: float, bed_h: float, cfg: PlacementCfg, pixel_mm: tuple[float, float] | None = None) -> list[Plate]:
    """部品 1 種類なら完全な格子（place_grid。満杯でないプレートは layout に従い cvt）。複数種類なら面積の大きい順の左下詰め
    （固定 gap。露光上限で個数を切り、入りきらない分は次のプレート）で個数を決め、layout が auto / cvt なら均等分散（cvt。満たせなければ
    左下詰めのままにフォールバック）、grid / rows なら行ごとの均等割り（従来の仮の方式）。
    pixel_mm を渡すと cvt の位置を画素格子（ベッド中央から整数画素）に丸めてから判定する（composite の合成と同じ丸め）。"""
    keys = {s.key for s in specs}
    if len(keys) == 1 and cfg.max_exposure_pct > 0:
        return place_grid(specs, bed_w, bed_h, cfg, pixel_mm=pixel_mm)
    order = sorted(specs, key=lambda s: (-s.footprint.area, s.name))
    areas = cfg.exposure_areas(bed_w, bed_h)
    bed_area = areas["basis_mm2"]
    limit = bed_area * cfg.max_exposure_pct / 100.0 if cfg.max_exposure_pct > 0 else None
    # 1. 左下詰めで各プレートの部品を決める（プレートの中身は cvt に依らない）
    filled = []
    remaining = list(order)
    while remaining:
        n_limit = max_count_by_exposure(remaining, limit) if limit is not None else len(remaining)
        head, tail = remaining[:n_limit], remaining[n_limit:]
        plate, left = _fill(head, bed_w, bed_h, cfg, cfg.gap_mm)
        if not plate.items:
            s = left[0]
            b = s.footprint.bounds
            raise RuntimeError(f"{s.name} ({b[2]-b[0]:.1f}×{b[3]-b[1]:.1f} mm) は空のプレート"
                               f"（{bed_w}×{bed_h} mm、余白 {cfg.margin_mm} mm）にも入らない")
        filled.append((plate, n_limit))
        remaining = left + tail
    # 2. cvt は複数のプレートを同時に計算する（cvt_workers 枚まで。別プロセス。プレートどうしは独立なので結果は 1 枚ずつ計算したのと同じ）。
    #    時間のほとんどは外形の距離の計算（shapely）で、1 組ずつ呼ぶ距離は GIL を離さないので、スレッドでは速くならない
    want = [k for k, (plate, _) in enumerate(filled) if limit is not None and _use_cvt(cfg, len(plate.items), None)]
    args = {k: ([it.spec for it in filled[k][0].items], bed_w, bed_h, cfg, filled[k][0].keepout, pixel_mm) for k in want}
    nw = min(len(want), cfg.cvt_parallel_plates())
    if nw <= 1:
        computed = {k: _cvt_compute(*args[k]) for k in want}
    else:
        # spawn: 子は親のスレッド（numpy・OpenCV など）を引き継がない。起動に 1〜2 秒かかるが cvt は 1 枚で数分かかる
        with ProcessPoolExecutor(nw, mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = {k: ex.submit(_cvt_compute, *args[k]) for k in want}
            computed = {k: f.result() for k, f in futs.items()}
    infos = {k: _apply_cvt(filled[k][0], args[k][0], bed_w, bed_h, cfg, pixel_mm, "左下詰め", computed=computed[k]) for k in want}
    # 3. プレートごとの仕上げ（順番どおり）
    plates: list[Plate] = []
    for k, (plate, n_limit) in enumerate(filled):
        placed = [it.spec for it in plate.items]
        n = len(placed)
        info = None
        if limit is None:
            method = "fixed"
        elif k in infos:
            info = infos[k]
            method = info["method"]
        else:
            equalize_rows(plate, bed_w, bed_h, cfg)
            method = "rows"
        prof = exposure_profile(placed)
        li = int(np.argmax(prof)) if len(prof) else -1
        plate.gap = plate.min_gap() if n >= 2 else cfg.gap_mm
        plate.exposure = dict(enabled=limit is not None, limit_pct=cfg.max_exposure_pct, bed_area_mm2=bed_area, areas=areas,
                              max_count=n_limit if limit is not None else None, placed=n,
                              estimate_mm2=float(prof[li]) if li >= 0 else 0.0, estimate_layer=li,
                              estimate_pct=float(prof[li] / bed_area * 100) if li >= 0 else 0.0,
                              gap_mm=plate.gap, gap_min_mm=cfg.gap_mm,
                              grid=info or dict(method=method, reason="複数種類: 左下詰めの後に行ごとの均等割り（仮の方式）" if method == "rows" else "左下詰め（固定 gap）"))
        _finish(plate, bed_w, bed_h, cfg, method, None)
        plates.append(plate)
    return plates
