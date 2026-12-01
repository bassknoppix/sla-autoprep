"""スライス結果の実測と合否判定。初期の試作（公開リポジトリには含めていない）の考え方を、縦横別の画素寸法（Saturn 4 は 19×24 µm で非正方形）で書き直したもの。

同じ 3MF を「サポートあり」「サポート・パッドなし（1 層目も同じ厚さ）」でスライスし、差分からサポートだけを取り出す。
  * 接触点 : サポート画素のうち真上の層が本体になっている部分の連結成分で、1 つ上の層の接触面とつながっていないもの。
             「つながっている」は上の層の接触面を continuity_mm だけ膨らませて判定する（斜面では接触面が層ごとに
             layer_height / tan(傾き) ずれる。35° の板で 0.07 mm = 3.7 画素なので、試作の固定 5×5 画素では 1 本が 2 回数えられた）。
             さらに、XY で merge_mm 以内・Z で merge_dz_mm 以内の接触は同じ先端の接触とみなして 1 つにまとめる
             （傾いた板の最下辺では先端が辺の両側の面に触れ、2 つの接触面に分かれて数えられた。先端径 0.6 に対し
             点の間隔は 0.9 以上なので、別の先端を取り込むことはない）。
  * 本体間隔: サポートなし側の全層投影の連結成分どうしの最小距離（輪郭点を mm に直して KD 木で測る）。
  * 余白    : 本体投影と表示領域の端の最小距離。
  * 空の層  : サポートあり側で画素が 1 つも無い層（宙に浮いたサポートを弾く）。
  * 中央帯  : サポートあり側の**ラフトより上の層（≥ raft_layers）**の投影が、切れ目の帯（印刷領域の中央 ± cut_width/2）に掛かっていないこと。
             ラフト層（層 0〜raft_layers−1）の足が帯に掛かるのは許容（切れ目は後処理が足ごと切る）。参考値として別に数える。
  * 露光    : 判定は**サポートなしスライス（モデルのみ）**の層ごとの面積の最大（ラフト層を除く）。サポート込みの最大は参考値。
  * 足      : パッド無しなので層 0 はサポートの足だけ。各物体の接触点が属するサポートの投影の連結成分に
             層 0〜foot_layers の画素（足）があること。無い物体（宙に浮いた木）は NG。
  * 地面   : サポート画素（本体を 1 画素膨らませて除く）を層ごとの連結成分にし、上下の層で重なる成分をつないだ塊（3D の連結）が
             層 0 に届くこと。足の検査は投影（2D）なので、宙に浮いた枝の投影が他の木と重なると見逃す
             （張り出しの下面から垂れた枝が途中で宙に終わると、造形で薄いかけらになる）。
             届かない塊の接触点は「立たなかった点」として置き直しに回す。モデルの上に着地した枝も層 0 に届かないので同じく NG（仮）。
  * 張り出し: 本体の投影の端から全層投影（サポート込み）の端までの最大距離 [mm]。中央帯の clearance の目安。
             帯からの最小距離 [mm] も出す（縦横別の画素寸法で換算）。
画素 → mm は x: display_width / display_pixels_x、y: display_height / display_pixels_y。
display_mirror_x = 1 のとき PNG の列は右から数える（試作と同じ規約。試作で位置一致 97 % 以上を確認済み）。
"""
from __future__ import annotations

import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .config import CenterKeepout, Display, Rules, SupportCfg
from .threemf import local_to_bed


def read_sl1_ini(z: zipfile.ZipFile) -> dict[str, str]:
    cfg = {}
    for line in z.read("prusaslicer.ini").decode("utf8", "ignore").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


TREE_MIN_SIDE_PX = 4    # サポートの木と数える投影の連結成分の外接矩形の短辺の最小 [px]（仮。1〜2 px の線状の差分を除く。measure() 参照）


class Layers:
    """SL1 の層を番号で読む。PNG の展開はスレッドで先読みする。"""

    def __init__(self, path: str, threads: int = 4):
        self.path = path
        self.z = zipfile.ZipFile(path)
        self.names = sorted(n for n in self.z.namelist() if n.lower().endswith(".png") and "thumbnail" not in n.lower())
        self.cfg = read_sl1_ini(self.z)
        self.ini_text = self.z.read("prusaslicer.ini").decode("utf8", "ignore")
        self.threads = max(1, threads)
        self.shape = self[0].shape

    def __len__(self) -> int:
        return len(self.names)

    def _decode(self, i: int) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.z.read(self.names[i]), np.uint8), cv2.IMREAD_GRAYSCALE) > 127

    def __getitem__(self, i: int) -> np.ndarray:
        return self._decode(i)

    def iterate(self, indices):
        """indices の順に層を返す（先読み付き）。"""
        indices = list(indices)
        window = self.threads * 2
        with ThreadPoolExecutor(self.threads) as ex:
            futs = []
            pos = 0
            while pos < len(indices) or futs:
                while pos < len(indices) and len(futs) < window:
                    futs.append(ex.submit(self._decode, indices[pos]))
                    pos += 1
                f = futs.pop(0)
                yield f.result()


@dataclass
class ObjectInfo:
    """検査に要る物体ごとの計画。points は物体座標、meta は点ごとの island / layer / moves、islands は部品の島の表（trace 付き）。"""
    name: str
    part: str
    x: float
    y: float
    rot_deg: float
    minz: float
    points: np.ndarray
    meta: list[dict]
    islands: list[dict] = field(default_factory=list)
    bands: list | None = None
    footprint: object = None          # 本体の XY 投影（ベッド座標。中央帯に最も近い物体を名指しするのに使う）


@dataclass
class Measurement:
    layers_with: int
    layers_bodies: int
    layer_height: float
    elevation_measured_mm: float
    contacts: np.ndarray            # (N, 3) プレート座標 mm
    contact_areas_px: np.ndarray
    merged_contacts: int            # 同じ先端としてまとめた接触面の数
    empty_layers: list[int]
    first_layer_empty: bool
    body_components: int
    min_body_gap_mm: float
    min_margin_mm: float
    min_gap_with_supports_mm: float
    settings: dict
    seconds: float = 0.0
    keepout: dict | None = None             # 切れ目の帯（axis, center_mm, half_width_mm）。無効なら None
    keepout_raft_pixels: int = 0            # ラフト層（層 0〜raft_layers−1）の投影が帯に掛かる画素（足。許容、参考）
    keepout_raft_min_distance_mm: float = float("inf")
    keepout_first_layer: int = -1           # ラフトより上で最初に帯に掛かった層（無ければ -1）
    raft_layers: int = 10
    exposure_model_max_mm2: float = 0.0     # 判定用: サポートなしスライス（モデルのみ、ラフト層を除く）の最大の 1 層の露光面積
    exposure_model_max_layer: int = -1      # サポートあり側の層番号で
    exposure_model_max_pct: float = 0.0
    exposure_basis_mm2: float = 0.0         # 露光率の分母（配置できる面積 or 印刷領域）
    support_overhang_mm: float = 0.0        # 本体の投影の端から全層投影の端までの最大距離（サポートの張り出し）
    feet: dict | None = None                # 足の検査: objects（物体名 → dict(trees, with_foot, missing)）、foot_layers
    exposure_max_mm2: float = 0.0           # 層 1 以降で最大の 1 層の露光面積（モデル＋サポート。縦横別画素）
    exposure_max_layer: int = -1
    exposure_max_pct: float = 0.0           # 印刷面積に対する %
    keepout_pixels: int = 0                 # 判定用: ラフトより上の層の投影が帯に掛かる画素数
    keepout_min_distance_mm: float = float("inf")   # ラフトより上の層の投影（サポート本体・モデル）と帯の最小距離
    grounding_checked: bool = False         # 地面の検査（3D の連結）をしたか
    floating: list = field(default_factory=list)    # 層 0 に届かないサポートの塊（dict: z_min_mm, z_max_mm, volume_mm3, max_area_mm2, landed, x_mm, y_mm, contacts）
    contact_floating: np.ndarray | None = None      # 接触点ごと: 層 0 に届かない塊に付いているか


def _contours_mm(mask: np.ndarray, px_x: float, px_y: float) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        pts = c.reshape(-1, 2).astype(float)
        pts[:, 0] *= px_x
        pts[:, 1] *= px_y
        out.append(pts)
    return out


def _min_gap_mm(mask: np.ndarray, px_x: float, px_y: float) -> tuple[float, int]:
    """連結成分どうしの最小距離 [mm] と成分数（非正方画素対応）。"""
    cs = _contours_mm(mask, px_x, px_y)
    if len(cs) < 2:
        return float("inf"), len(cs)
    trees = [cKDTree(c) for c in cs]
    d = float("inf")
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            dd, _ = trees[j].query(cs[i], k=1)
            d = min(d, float(dd.min()))
    return d, len(cs)


def _margin_mm(mask: np.ndarray, px_x: float, px_y: float) -> float:
    H, W = mask.shape
    cs = _contours_mm(mask, px_x, px_y)
    if not cs:
        return float("inf")
    pts = np.concatenate(cs)
    return float(min(pts[:, 0].min(), pts[:, 1].min(), W * px_x - pts[:, 0].max(), H * px_y - pts[:, 1].max()))


def _merge_contacts(tips: np.ndarray, areas: np.ndarray, merge_mm: float, merge_dz_mm: float,
                    tags: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int] | tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """同じ先端に属する接触面（XY が merge_mm 以内、Z が merge_dz_mm 以内）をまとめる。戻り値は (点, 面積, まとめた数)。
    tags（接触面ごとの値、bool）を渡すと、まとめた点ごとの論理和を 4 つ目に返す。"""
    n = len(tips)
    if n < 2 or merge_mm <= 0:
        return (tips, areas, 0) if tags is None else (tips, areas, 0, np.asarray(tags, bool))
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree = cKDTree(tips[:, :2])
    for a, b in tree.query_pairs(merge_mm):
        if abs(tips[a, 2] - tips[b, 2]) <= merge_dz_mm:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(a) for a in range(n)])
    out_pts, out_area, out_tag = [], [], []
    for r in np.unique(roots):
        sel = roots == r
        w = areas[sel].astype(float)
        c = (tips[sel, :2] * w[:, None]).sum(axis=0) / w.sum()
        out_pts.append([c[0], c[1], float(tips[sel, 2].min())])
        out_area.append(int(w.sum()))
        if tags is not None:
            out_tag.append(bool(np.asarray(tags, bool)[sel].any()))
    res = np.array(out_pts, float), np.array(out_area, int), n - len(out_pts)
    return res if tags is None else (*res, np.array(out_tag, bool))


class _Grounding:
    """サポートの 3D の連結（地面の検査）。measure() は上の層から下の層へ進むので、層ごとに add() を呼ぶ。
    各層のサポート画素（本体を 3×3 で膨らませて除く。サポートあり／なしの三角形分割の違いで本体の縁に沿って出る 1 画素の差分で、
    別の木どうしがつながらないように）を 8 連結の成分に分け、1 つ上の層の成分と重なる（1 画素の余裕を含む）ものを union-find でつなぐ。
    最後に層 0 の成分を含む塊を「地面に届く」とする。"""

    K3 = np.ones((3, 3), np.uint8)

    def __init__(self):
        self.parent: list[int] = []
        self.layer: list[int] = []
        self.area: list[int] = []
        self.landed: list[bool] = []
        self.cx: list[float] = []
        self.cy: list[float] = []
        self.prev = None            # (lab, r0, c0, base) 1 つ上の層
        self.cur = None

    def _find(self, a: int) -> int:
        p = self.parent
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def _union(self, a: int, b: int):
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            self.parent[ra] = rb

    def add(self, i: int, s: np.ndarray, b: np.ndarray):
        H, W = s.shape
        x, y, w_, h_ = cv2.boundingRect(s.view(np.uint8))       # 全画面の走査を 1 回で済ませる
        prev = self.prev
        if prev is not None:
            # 上の層の成分の真下に（膨らませた）本体があれば、その成分はモデルの上に着地している
            plab, pr0, pc0, pbase = prev
            h, w = plab.shape
            sub_b = cv2.dilate(b[pr0:pr0 + h, pc0:pc0 + w].astype(np.uint8), self.K3) > 0
            for c in np.unique(plab[(plab > 0) & sub_b]):
                self.landed[pbase + int(c) - 1] = True
        if w_ == 0 or h_ == 0:
            self.prev = self.cur = None
            return
        r0, r1 = max(y - 2, 0), min(y + h_ + 2, H)
        c0, c1 = max(x - 2, 0), min(x + w_ + 2, W)
        sg = s[r0:r1, c0:c1] & ~(cv2.dilate(b[r0:r1, c0:c1].astype(np.uint8), self.K3) > 0)
        n, lab, st, cen = cv2.connectedComponentsWithStats(sg.astype(np.uint8), connectivity=8)
        base = len(self.parent)
        for c in range(1, n):
            self.parent.append(base + c - 1)
            self.layer.append(i)
            self.area.append(int(st[c, cv2.CC_STAT_AREA]))
            self.landed.append(False)
            self.cx.append(float(cen[c][0] + c0))
            self.cy.append(float(cen[c][1] + r0))
        if prev is not None and n > 1:
            plab, pr0, pc0, pbase = prev
            h, w = plab.shape
            # 重なる窓
            a0, a1 = max(r0, pr0), min(r1, pr0 + h)
            b0, b1 = max(c0, pc0), min(c1, pc0 + w)
            if a0 < a1 and b0 < b1:
                lc = lab[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
                lp = plab[a0 - pr0:a1 - pr0, b0 - pc0:b1 - pc0]
                lcd = cv2.dilate(lc.astype(np.float32), self.K3).astype(np.int64)     # 1 画素の余裕（斜めの細い枝が層の間で重ならない場合）
                mp = lp > 0
                stride = int(plab.max()) + 1
                keys = []
                for x in (lc, lcd):
                    m = mp & (x > 0)
                    if m.any():
                        keys.append(x[m].astype(np.int64) * stride + lp[m])
                if keys:
                    for k in np.unique(np.concatenate(keys)).tolist():
                        self._union(base + k // stride - 1, pbase + k % stride - 1)
        self.prev = (lab, r0, c0, base)
        self.cur = (lab, r0, c0, base)

    def comp_at(self, cx: float, cy: float, r: int = 6) -> int:
        """今の層で (cx, cy)（全体の画素座標）の近くにある成分の番号（無ければ -1）。"""
        if self.cur is None:
            return -1
        lab, r0, c0, base = self.cur
        y, x = int(round(cy)) - r0, int(round(cx)) - c0
        h, w = lab.shape
        win = lab[max(y - r, 0):min(y + r + 1, h), max(x - r, 0):min(x + r + 1, w)]
        nz = win[win > 0]
        return base + int(np.bincount(nz).argmax()) - 1 if len(nz) else -1

    def result(self, min_volume_mm3: float, px_x: float, px_y: float, lh: float, to_mm) -> tuple[list[dict], set[int]]:
        """層 0 に届かない塊（体積 ≥ min_volume_mm3）の表と、その根の集合。"""
        roots = [self._find(a) for a in range(len(self.parent))]
        grounded = {roots[a] for a in range(len(roots)) if self.layer[a] == 0}
        groups: dict[int, list[int]] = {}
        for a, r in enumerate(roots):
            if r not in grounded:
                groups.setdefault(r, []).append(a)
        out, bad = [], set()
        for r, ks in groups.items():
            vol = sum(self.area[a] for a in ks) * px_x * px_y * lh
            if vol < min_volume_mm3:
                continue
            ls = [self.layer[a] for a in ks]
            top = max(ks, key=lambda a: (self.layer[a], self.area[a]))
            xm, ym = to_mm(self.cx[top], self.cy[top])
            out.append(dict(z_min_mm=round(min(ls) * lh, 3), z_max_mm=round((max(ls) + 1) * lh, 3), layer_min=min(ls), layer_max=max(ls),
                            volume_mm3=round(vol, 4), max_area_mm2=round(max(self.area[a] for a in ks) * px_x * px_y, 4),
                            landed=bool(any(self.landed[a] for a in ks)), x_mm=round(xm, 3), y_mm=round(ym, 3), root=r))
            bad.add(r)
        out.sort(key=lambda d: -d["volume_mm3"])
        return out, bad


def band_selector(shape, display: Display, k: CenterKeepout) -> tuple[np.ndarray, int]:
    """切れ目の帯に入る行（axis x）または列（axis y）の選択マスクと、その軸（0 = 行、1 = 列）。"""
    H, W = shape
    px_x, px_y = display.px_x_mm, display.px_y_mm
    c, h = k.center_mm(display.width_mm, display.height_mm), k.half_cut_mm
    if k.axis == "x":
        rows = np.arange(H) + 0.5
        coord = rows * px_y if display.mirror_y else (H - rows) * px_y
        return np.abs(coord - c) <= h, 0
    cols = np.arange(W) + 0.5
    coord = (W - cols) * px_x if display.mirror_x else cols * px_x
    return np.abs(coord - c) <= h, 1


def band_pixels(w: np.ndarray, sel: np.ndarray, axis: int) -> int:
    return int(w[sel, :].sum()) if axis == 0 else int(w[:, sel].sum())


def keepout_measure(all_proj: np.ndarray, display: Display, k: CenterKeepout | None) -> tuple[dict | None, int, float]:
    """投影 all_proj が切れ目の帯に掛かる画素数と、帯からの最小距離 [mm]。"""
    if k is None or not k.enabled:
        return None, 0, float("inf")
    H, W = all_proj.shape
    px_x, px_y = display.px_x_mm, display.px_y_mm
    c, h = k.center_mm(display.width_mm, display.height_mm), k.half_cut_mm
    info = dict(axis=k.axis, center_mm=round(c, 3), half_width_mm=h, cut_width_mm=k.cut_width_mm, clearance_mm=k.clearance_mm)
    # 画素中心の mm 座標（verify の規約: mirror_x なら列は右から、mirror_y でなければ行は下から数える）
    if k.axis == "x":
        rows = np.arange(H) + 0.5
        coord = rows * px_y if display.mirror_y else (H - rows) * px_y
        sel = np.abs(coord - c) <= h
        n = int(all_proj[sel, :].sum())
    else:
        cols = np.arange(W) + 0.5
        coord = (W - cols) * px_x if display.mirror_x else cols * px_x
        sel = np.abs(coord - c) <= h
        n = int(all_proj[:, sel].sum())
    cs = _contours_mm(all_proj, px_x, px_y)
    if not cs:
        return info, n, float("inf")
    pts = np.concatenate(cs)
    if k.axis == "x":
        ys = pts[:, 1] * 1.0
        # _contours_mm は画像座標（行 × px_y）。mm の y に直す
        ys = ys if display.mirror_y else H * px_y - ys
        d = np.abs(ys - c) - h
    else:
        xs = pts[:, 0]
        xs = W * px_x - xs if display.mirror_x else xs
        d = np.abs(xs - c) - h
    return info, n, float(max(0.0, d.min()))


def _overhang_mm(body: np.ndarray, allp: np.ndarray, px_x: float, px_y: float) -> float:
    """本体の投影の輪郭から、全層投影の輪郭の各点までの最小距離の最大値 [mm]。"""
    cb, ca = _contours_mm(body, px_x, px_y), _contours_mm(allp, px_x, px_y)
    if not cb or not ca:
        return 0.0
    tree = cKDTree(np.concatenate(cb))
    d, _ = tree.query(np.concatenate(ca), k=1)
    return float(d.max())


def measure(with_sup: str, bodies: str, display: Display, min_contact_px: int = 3, threads: int = 4,
            continuity_mm: float = 0.15, merge_mm: float = 0.5, merge_dz_mm: float = 0.5,
            keepout: CenterKeepout | None = None, foot_layers: int = 10, raft_layers: int = 10,
            exposure_basis_mm2: float | None = None, min_tree_px: int = 50, grounding: bool = True,
            floating_min_mm3: float = 0.05) -> Measurement:
    """min_tree_px: サポート投影の連結成分をサポートの木と数える最小画素数。サポートあり側のメッシュ（先端の球との和集合）と
    サポートなし側（元の部品）は別々にスライスするので、float の誤差で斜面の縁に 1 画素の差分（点、または縁に沿った 1 行の線。
    bracket_tilt で 1 px × 200 個と 630〜1473 px × 1 行の線 5 本）が出る。それを足の無い木と数えないため、
    面積 ≥ min_tree_px かつ外接矩形の短辺 ≥ TREE_MIN_SIDE_PX（4 px。本物の木は先端径 0.35 mm = 15 px 以上）のものだけ木と数える（仮）。
    grounding: 地面の検査（サポートの 3D の連結が層 0 に届くか）をするか。合成したプレートは型と同じなので省いてよい。
    floating_min_mm3: 層 0 に届かない塊のうち、これより小さいもの（差分のかけら）は数えない。"""
    import time
    t0 = time.time()
    W, B = Layers(with_sup, threads), Layers(bodies, threads)
    H, Wd = W.shape
    if (Wd, H) != (display.pixels_x, display.pixels_y):
        raise ValueError(f"PNG の大きさ {Wd}×{H} が printer.ini の {display.pixels_x}×{display.pixels_y} と違う")
    px_x, px_y = display.px_x_mm, display.px_y_mm
    lh = float(W.cfg["layer_height"])
    ilh_w, ilh_b = float(W.cfg["initial_layer_height"]), float(B.cfg["initial_layer_height"])
    z0 = (ilh_w + (len(W) - 1) * lh) - (ilh_b + (len(B) - 1) * lh)

    def body_layer(i: int):
        zm = ilh_w + i * lh - (lh / 2 if i else ilh_w / 2) - z0
        if zm < 0:
            return None
        j = 0 if zm < ilh_b else int((zm - ilh_b) / lh + 1e-6) + 1
        return j if j < len(B) else None

    basis = exposure_basis_mm2 if exposure_basis_mm2 else display.width_mm * display.height_mm   # 露光率の分母
    body_proj = np.zeros((H, Wd), bool)
    sup_proj = np.zeros((H, Wd), bool)
    all_proj = np.zeros((H, Wd), bool)      # サポートあり側の全層の論理和。張り出しの検査用
    upper_proj = np.zeros((H, Wd), bool)    # ラフトより上の層（≥ raft_layers）の論理和。中央帯の判定用
    raft_proj = np.zeros((H, Wd), bool)     # ラフト層（足）の論理和。参考
    band_sel = band_selector((H, Wd), display, keepout) if (keepout is not None and keepout.enabled) else None
    first_band_layer = -1
    model_px, model_layer = 0, -1           # サポートなしスライス（モデルのみ）の最大露光（ラフト層を除く）
    sup_all = np.zeros((H, Wd), bool)       # サポート画素（本体を除く）の全層の論理和。足の検査用
    feet_mask = np.zeros((H, Wd), bool)     # 層 0〜foot_layers のサポート画素（足）
    none = np.zeros((H, Wd), bool)
    rx, ry = max(1, int(np.ceil(continuity_mm / px_x))), max(1, int(np.ceil(continuity_mm / px_y)))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))
    tips, areas, empty = [], [], []
    tip_comp = []                           # 接触面ごとの地面の検査の成分番号（-1 = 不明）
    gr = _Grounding() if grounding else None
    expo_px, expo_layer = 0, -1
    body_above, contact_above = none, none
    order = list(range(len(W) - 1, -1, -1))
    body_idx = [body_layer(i) for i in order]
    bodies_needed = sorted({j for j in body_idx if j is not None}, reverse=True)
    b_gen = B.iterate(bodies_needed)
    cur_j, cur_b = None, none
    for i, w in zip(order, W.iterate(order)):
        if not w.any():
            empty.append(i)
        all_proj |= w
        if i >= raft_layers:
            upper_proj |= w
            if band_sel is not None and band_pixels(w, *band_sel) > 0:
                first_band_layer = i
        else:
            raft_proj |= w
        if i >= 1:
            a = int(w.sum())
            if a > expo_px:
                expo_px, expo_layer = a, i
        j = body_idx[len(order) - 1 - i]
        if j is not None:
            if j != cur_j:
                cur_j, cur_b = j, next(b_gen)
                body_proj |= cur_b
                if i >= raft_layers:
                    a_b = int(cur_b.sum())
                    if a_b > model_px:
                        model_px, model_layer = a_b, i
            b = cur_b
        else:
            b = none
        s = w & ~b
        sup_all |= s
        if i < foot_layers:
            feet_mask |= s
        if i * lh > 1.5:
            sup_proj |= s
        if gr is not None:
            gr.add(i, s, b)
        contact = s & body_above
        if contact.any():
            rows = np.nonzero(contact.any(axis=1))[0]
            cols = np.nonzero(contact.any(axis=0))[0]
            r0, r1 = max(rows[0] - ry - 1, 0), min(rows[-1] + ry + 2, H)
            c0, c1 = max(cols[0] - rx - 1, 0), min(cols[-1] + rx + 2, Wd)
            sub = contact[r0:r1, c0:c1].astype(np.uint8)
            n, lab, stats, cent = cv2.connectedComponentsWithStats(sub, connectivity=8)
            prev = cv2.dilate(contact_above[r0:r1, c0:c1].astype(np.uint8), k5) > 0
            cont = set(np.unique(lab[prev]).tolist())
            for c in range(1, n):
                if stats[c, cv2.CC_STAT_AREA] >= min_contact_px and c not in cont:
                    cx, cy = cent[c][0] + c0, cent[c][1] + r0
                    xm = (Wd - cx) * px_x if display.mirror_x else cx * px_x
                    ym = cy * px_y if display.mirror_y else (H - cy) * px_y
                    tips.append((xm, ym, i * lh))
                    areas.append(int(stats[c, cv2.CC_STAT_AREA]))
                    tip_comp.append(gr.comp_at(cx, cy) if gr is not None else -1)
        body_above, contact_above = b, contact
    tips_arr = np.array(tips, float).reshape(-1, 3)
    areas_arr = np.array(areas, int)
    floating, tip_float = [], np.zeros(len(tips_arr), bool)
    if gr is not None:
        def to_mm(cx, cy):
            return ((Wd - cx) * px_x if display.mirror_x else cx * px_x, cy * px_y if display.mirror_y else (H - cy) * px_y)
        floating, bad = gr.result(floating_min_mm3, px_x, px_y, lh, to_mm)
        tip_float = np.array([c >= 0 and gr._find(c) in bad for c in tip_comp], bool)
        for f in floating:
            f["contacts"] = int(sum(1 for c in tip_comp if c >= 0 and gr._find(c) == f["root"]))
            del f["root"]
    tips_arr, areas_arr, merged, contact_floating = _merge_contacts(tips_arr, areas_arr, merge_mm, merge_dz_mm, tags=tip_float)
    g_body, n_body = _min_gap_mm(body_proj, px_x, px_y)
    g_sup, _ = _min_gap_mm(body_proj | sup_all, px_x, px_y)
    k_info, k_px, k_dist = keepout_measure(upper_proj, display, keepout)
    _, k_raft_px, k_raft_dist = keepout_measure(raft_proj, display, keepout)
    overhang = _overhang_mm(body_proj, all_proj, px_x, px_y)
    # 足: サポート投影の連結成分ごとに足（層 0〜foot_layers の画素）があるか。接触点ごとに成分のラベルを引く
    n_lab, labels, lab_stats, _ = cv2.connectedComponentsWithStats(sup_all.astype(np.uint8), connectivity=8)
    has_foot = np.zeros(n_lab, bool)
    if n_lab > 1:
        has_foot[np.unique(labels[feet_mask])] = True
    has_foot[0] = False
    valid = ((lab_stats[:, cv2.CC_STAT_AREA] >= max(1, min_tree_px))
             & (np.minimum(lab_stats[:, cv2.CC_STAT_WIDTH], lab_stats[:, cv2.CC_STAT_HEIGHT]) >= TREE_MIN_SIDE_PX))   # 差分の点・線は木と数えない
    valid[0] = False
    labels[~valid[labels]] = 0
    has_foot &= valid
    tip_labels = np.zeros(len(tips_arr), int)
    for n, (xm, ym, _) in enumerate(tips_arr):
        cx = int(round(Wd - xm / px_x)) if display.mirror_x else int(round(xm / px_x))
        cy = int(round(ym / px_y)) if display.mirror_y else int(round(H - ym / px_y))
        r0, r1, c0, c1 = max(cy - 3, 0), min(cy + 4, H), max(cx - 3, 0), min(cx + 4, Wd)
        win = labels[r0:r1, c0:c1]
        nz = win[win > 0]
        tip_labels[n] = int(np.bincount(nz).argmax()) if len(nz) else 0
    feet = dict(foot_layers=foot_layers, trees=int(valid.sum()), trees_with_foot=int(has_foot.sum()),
                tip_labels=tip_labels.tolist(), label_has_foot=has_foot.tolist(), min_tree_px=int(min_tree_px),
                ignored_specks=int(max(n_lab - 1, 0) - valid.sum()))
    keys = ["support_tree_type", "support_object_elevation", "branchingsupport_object_elevation",
            "branchingsupport_head_front_diameter", "branchingsupport_head_penetration", "branchingsupport_head_width",
            "branchingsupport_pillar_diameter", "material_ow_branchingsupport_head_front_diameter",
            "material_ow_branchingsupport_head_penetration", "material_ow_branchingsupport_head_width",
            "material_ow_branchingsupport_pillar_diameter", "branchingsupport_base_diameter",
            "material_ow_branchingsupport_small_pillar_diameter_percent", "branchingsupport_pillar_widening_factor", "layer_height", "initial_layer_height", "pad_enable",
            "display_width", "display_height", "display_pixels_x", "display_pixels_y", "display_mirror_x", "display_mirror_y"]
    settings = {k: W.cfg.get(k) for k in keys}
    return Measurement(layers_with=len(W), layers_bodies=len(B), layer_height=lh, elevation_measured_mm=round(z0, 4),
                       contacts=tips_arr, contact_areas_px=areas_arr, merged_contacts=merged,
                       empty_layers=sorted(empty), first_layer_empty=(0 in empty), body_components=n_body,
                       min_body_gap_mm=g_body, min_margin_mm=_margin_mm(body_proj, px_x, px_y),
                       min_gap_with_supports_mm=g_sup, settings=settings, seconds=time.time() - t0,
                       keepout=k_info, keepout_pixels=k_px, keepout_min_distance_mm=k_dist,
                       keepout_raft_pixels=k_raft_px, keepout_raft_min_distance_mm=k_raft_dist, keepout_first_layer=first_band_layer,
                       raft_layers=raft_layers,
                       exposure_model_max_mm2=model_px * px_x * px_y, exposure_model_max_layer=model_layer,
                       exposure_model_max_pct=model_px * px_x * px_y / basis * 100, exposure_basis_mm2=basis,
                       support_overhang_mm=overhang, feet=feet,
                       exposure_max_mm2=expo_px * px_x * px_y, exposure_max_layer=expo_layer,
                       exposure_max_pct=expo_px * px_x * px_y / basis * 100,
                       grounding_checked=gr is not None, floating=floating, contact_floating=contact_floating)


@dataclass
class VerifyResult:
    ok: bool
    reasons: list[str]
    warnings: list[str]
    measurement: Measurement
    objects: list[dict]                      # 物体ごとの表（島ごとの必要本数/計画/実測、層ごとの累積の判定）
    failed_points: dict[str, list[int]]      # 物体名 -> 立たなかった計画点の添字
    unmatched_contacts: int
    settings_ok: bool
    settings_diff: dict = field(default_factory=dict)
    fixable_by_retry: bool = True            # NG の理由が本数（立たなかった点）だけなら True。露光・中央帯・間隔・余白・空の層・設定の NG は置き直しでは直らない


def _check_settings(settings: dict, sup: SupportCfg, slicer_elevation_mm: float | None = None) -> dict:
    """slicer_elevation_mm: PrusaSlicer に実際に渡した浮かせ高さ（先端の球の突き出し分を引いた値）。None なら sup.elevation_mm。"""
    e = sup.elevation_mm if slicer_elevation_mm is None else slicer_elevation_mm
    want = {
        "support_tree_type": "branching",
        "support_object_elevation": e,
        "branchingsupport_object_elevation": e,
        "material_ow_branchingsupport_head_front_diameter": sup.head_front_diameter_mm,
        "material_ow_branchingsupport_head_penetration": sup.head_penetration_mm,
        "material_ow_branchingsupport_head_width": sup.head_width_mm,
        "material_ow_branchingsupport_pillar_diameter": sup.pillar_diameter_mm,
        "branchingsupport_base_diameter": sup.base_diameter_mm,
        "material_ow_branchingsupport_small_pillar_diameter_percent": sup.small_pillar_diameter_percent,   # SL1 には "50%" の形で入る
        "branchingsupport_pillar_widening_factor": sup.pillar_widening_factor,
        "pad_enable": "0",                      # パッド無し。CLI の --pad-enable=0 が print.ini の 1 に勝っていること
    }
    diff = {}
    for k, v in want.items():
        got = settings.get(k)
        if got is None:
            diff[k] = dict(want=v, got=None)
            continue
        if isinstance(v, str):
            if got != v:
                diff[k] = dict(want=v, got=got)
        else:
            try:
                if abs(float(str(got).rstrip("%")) - float(v)) > 1e-6:
                    diff[k] = dict(want=v, got=got)
            except ValueError:
                diff[k] = dict(want=v, got=got)
    return diff


def band_checkpoints(bands) -> list[tuple[str, int]]:
    """島ごとの推移を見せる年齢: 出現層（0）と、各有限帯の最後の層（max_age_layers − 1）。"""
    out = [("出現層", 0)]
    for b in bands:
        mx = b.max_age_layers if hasattr(b, "max_age_layers") else b["max_age_layers"]
        if mx > 1:
            out.append((f"{mx} 層目（年齢 {mx - 1}）", mx - 1))
    return out


def _segments(md: dict) -> list[tuple[int, int, int | None]]:
    """点の所属の区間 [(島, 開始層, 終了層 or None), ...]。"""
    isl, start = int(md["island"]), int(md["layer"])
    segs = []
    for l, i in md.get("moves") or []:
        segs.append((isl, start, int(l) - 1))
        isl, start = int(i), int(l)
    segs.append((isl, start, None))
    return segs


def tier_counts(metas, n_tiers: int) -> list[int]:
    """点の meta の polish_tier（研磨の段）ごとの本数。段なし・meta に段が無ければ空。"""
    tiers = [int(md["polish_tier"]) for md in metas if "polish_tier" in md]
    if n_tiers <= 0 or not tiers:
        return []
    return np.bincount(tiers, minlength=n_tiers).tolist()


def island_rows(o: ObjectInfo, stood: np.ndarray, tol: float, bands, n_tiers: int = 0) -> list[dict]:
    """物体 o の島ごとに、層ごとの累積（計画・立った点）と必要本数を比べる。n_tiers > 0 なら、島の最後の層でその島に属する点（置き直し後）の
    研磨の段ごとの本数も出す。"""
    rows = []
    segs = [_segments(md) for md in o.meta]
    for t in o.islands:
        trace = t.get("trace") or []
        if not trace:
            continue
        L0, L1 = int(trace[0][0]), int(trace[-1][0])
        nL = L1 - L0 + 1
        req = np.zeros(nL, int)
        for tr in trace:
            if L0 <= tr[0] <= L1:
                req[int(tr[0]) - L0] = int(tr[3])
        planned_ev, stood_ev = np.zeros(nL + 1, int), np.zeros(nL + 1, int)
        for k, sg in enumerate(segs):
            for isl, a, b in sg:
                if isl != t["id"]:
                    continue
                a2 = max(a, L0)
                b2 = L1 if b is None else min(b, L1)
                if a2 > b2:
                    continue
                planned_ev[a2 - L0] += 1
                planned_ev[b2 - L0 + 1] -= 1
                if stood[k]:
                    stood_ev[a2 - L0] += 1
                    stood_ev[b2 - L0 + 1] -= 1
        at_end = [o.meta[k] for k, sg in enumerate(segs) if any(isl == t["id"] and a <= L1 and (b is None or b >= L1) for isl, a, b in sg)]
        planned_cum = np.cumsum(planned_ev)[:nL]
        stood_cum = np.cumsum(stood_ev)[:nL]
        allow = np.maximum(1, np.rint(tol * req).astype(int))
        margin = stood_cum - (req - allow)
        need_one = (req >= 1) & (stood_cum < 1)
        ok = bool((margin >= 0).all() and not need_one.any())
        w = int(np.argmin(np.where(need_one, -10 ** 9, margin)))
        # 計画・立った点は、その島の最後の層（合流した島なら合流直前）での累積
        final_planned, final_stood = int(planned_cum[-1]), int(stood_cum[-1])
        cps = []
        for label, age in band_checkpoints(bands):
            hit = [tr for tr in trace if tr[1] == age]
            if hit:
                cps.append(dict(label=label, layer=int(hit[0][0]), age=age, area_cm2=float(hit[0][2]), required=int(hit[0][3]),
                                planned=int(hit[0][4])))
        rows.append(dict(island=t["id"], birth_layer=t["birth_layer"], birth_z_mm=t.get("birth_z_mm"), end_layer=t.get("end_layer"),
                         parents=t.get("parents", []), merged_into=t.get("merged_into"),
                         required_max=t["required_max"], required_max_layer=t["required_max_layer"],
                         required_max_z_mm=t.get("required_max_z_mm"), area_max_cm2=t.get("area_max_cm2"),
                         area_max_layer=t.get("area_max_layer"),
                         checkpoints=cps, planned=int(final_planned), stood=int(final_stood),
                         fallback_points=t.get("fallback_points", 0), angle_relaxed_points=t.get("angle_relaxed_points", 0),
                         tip_points=t.get("tip_points", 0), genuine=t.get("genuine", True), shortfall_max=t.get("shortfall_max", 0),
                         polish_excluded_candidates=t.get("polish_excluded_candidates", 0), polish_shortfall_max=t.get("polish_shortfall_max", 0),
                         polish_tier_points=tier_counts(at_end, n_tiers),
                         layer_height=t.get("layer_height", 0.05),
                         worst_layer=L0 + w, worst_h_mm=round((L0 + w) * t.get("layer_height", 0.05), 3), worst_required=int(req[w]),
                         worst_planned=int(planned_cum[w]), worst_stood=int(stood_cum[w]), allowed_diff=int(allow[w]), ok=ok))
    return rows


def _band_geom(k: CenterKeepout, display: Display):
    from shapely.geometry import box
    c, h = k.center_mm(display.width_mm, display.height_mm), k.half_cut_mm
    return box(0, c - h, display.width_mm, c + h) if k.axis == "x" else box(c - h, 0, c + h, display.height_mm)


def verify(meas: Measurement, objects: list[ObjectInfo], rules: Rules, display: Display, count_points: bool = True,
           template: bool = False, slicer_elevation_mm: float | None = None) -> VerifyResult:
    """count_points=False（合成したプレート）: 本数（島ごとの累積）は型で済んでいるので見ない。足は木ごと（物体に紐付けず）に見る。
    template=True（部品 1 個をベッド中央に置いた型）: 露光率・中央帯・本体間隔・余白はプレートの話なので見ない（本数・足・空の層・設定だけ）。
    slicer_elevation_mm: PrusaSlicer に渡した浮かせ高さ（先端の球で物体の最下点が部品より下がる分を引いた値）。SL1 内の設定の照合に使う。
    実測の浮かせ高さ（部品の最下面）は sup.elevation_mm と比べる。"""
    v, sup, pl = rules.verify, rules.support, rules.placement
    reasons, warnings = [], []
    tol = v.tolerance_pct / 100.0
    # 計画点をプレート座標に
    all_pts, owner = [], []
    for oi, o in enumerate(objects):
        bed = local_to_bed(o.points, o.x, o.y, o.rot_deg, -o.minz + meas.elevation_measured_mm)
        all_pts.append(bed)
        owner += [(oi, k) for k in range(len(bed))]
    all_pts = np.concatenate(all_pts) if all_pts else np.zeros((0, 3))
    matched = np.zeros(len(all_pts), int)
    unmatched = 0
    cf = meas.contact_floating if meas.contact_floating is not None else np.zeros(len(meas.contacts), bool)
    floating_points = np.zeros(len(all_pts), bool)     # 層 0 に届かない塊に付いた計画点（立たなかった点として置き直す）
    if len(all_pts) and len(meas.contacts):
        tree = cKDTree(all_pts[:, :2])
        d, idx = tree.query(meas.contacts[:, :2], k=1)
        for n, (dd, ii) in enumerate(zip(d, idx)):
            dz = abs(meas.contacts[n, 2] - all_pts[ii, 2])
            if dd <= v.match_radius_mm and dz <= v.match_dz_mm:
                if cf[n]:
                    floating_points[ii] = True
                else:
                    matched[ii] += 1
            else:
                unmatched += 1
    else:
        unmatched = len(meas.contacts)
    # 足: 物体ごとに、その接触点が属するサポートの木（投影の連結成分）に層 0 付近の足があるか
    feet_rows = {}
    if not count_points and meas.feet:
        missing = int(meas.feet["trees"] - meas.feet["trees_with_foot"])
        if missing > 0:
            reasons.append(f"サポートの木 {missing} 本（{meas.feet['trees']} 本中）に層 0〜{meas.feet['foot_layers'] - 1} の足が無い（宙に浮いている）")
    elif meas.feet and len(meas.contacts):
        lab = np.asarray(meas.feet["tip_labels"])
        has = np.asarray(meas.feet["label_has_foot"])
        tree_ = cKDTree(all_pts[:, :2]) if len(all_pts) else None
        for n in range(len(meas.contacts)):
            if tree_ is None:
                break
            dd, ii = tree_.query(meas.contacts[n, :2], k=1)
            if dd > v.match_radius_mm:
                continue
            oi = owner[ii][0]
            row = feet_rows.setdefault(objects[oi].name, dict(contacts=0, trees=set(), without_foot=set()))
            row["contacts"] += 1
            l = int(lab[n])
            row["trees"].add(l)
            if l == 0 or not has[l]:
                row["without_foot"].add(l)
        for name, row in feet_rows.items():
            row["trees"] = len(row["trees"])
            row["without_foot"] = len(row["without_foot"])
            if row["without_foot"]:
                reasons.append(f"{name}: サポートの木 {row['without_foot']} 本に層 0〜{meas.feet['foot_layers'] - 1} の足が無い（宙に浮いている）")
    # 物体・島ごとの集計: 各層で「累積の実測接触点（立った計画点）≥ 必要本数 − 許容差」
    obj_rows, failed = [], {}
    point_reasons = 0          # 置き直しで直せる理由（本数・宙に浮いた塊に付いた計画点）の数
    # 地面の検査: 層 0 に届かないサポートの塊。計画点に付いていれば置き直しで直る見込み（その点は立たなかった点に入る）
    for f in meas.floating:
        kind = "モデルの上に着地" if f["landed"] else "宙に浮いて終わる"
        reasons.append(f"層 0 に届かないサポートの塊（{kind}）: 高さ {f['z_min_mm']:.2f}〜{f['z_max_mm']:.2f} mm、体積 {f['volume_mm3']:.2f} mm³、"
                       f"最大断面 {f['max_area_mm2']:.2f} mm²、位置 X {f['x_mm']:.2f} Y {f['y_mm']:.2f} mm、接触 {f['contacts']} 箇所")
    if meas.floating and count_points and int(cf.sum()) and all(f["contacts"] for f in meas.floating) and floating_points.any():
        point_reasons += len(meas.floating)
    pos = 0
    for oi, o in enumerate(objects):
        n = len(o.points)
        m = matched[pos:pos + n]
        pos += n
        failed[o.name] = [int(k) for k in np.nonzero(m == 0)[0]]
        rows = island_rows(o, m > 0, tol, o.bands or sup.bands, sup.polish_tier_count) if count_points else []
        for r in rows:
            if not r["ok"]:
                point_reasons += 1
                reasons.append(f"{o.name} 島{r['island']}: 層 {r['worst_layer']}（高さ {r['worst_h_mm']:.2f} mm）で必要 {r['worst_required']} 本に対し"
                               f"立った点 {r['worst_stood']} 本（計画 {r['worst_planned']} 本、許容差 −{r['allowed_diff']}）")
        obj_rows.append(dict(name=o.name, part=o.part, planned=n, measured=int(m.sum()), stood=int((m > 0).sum()),
                             failed=len(failed[o.name]), floating_points=int(floating_points[pos - n:pos].sum()),
                             islands=rows, feet=feet_rows.get(o.name),
                             polish_tier_points=tier_counts(o.meta, sup.polish_tier_count)))
    if unmatched:
        warnings.append(f"計画点に対応しない接触が {unmatched} 箇所（枝が本体に触れた等。本数には数えていない）")
    # 幾何（足・ここから先の理由は置き直しでは直らない）
    px_tol = 2 * max(display.px_x_mm, display.px_y_mm)
    skip_plate = template
    if meas.body_components != len(objects):
        reasons.append(f"本体の連結成分 {meas.body_components} 個が物体数 {len(objects)} と違う")
    if not skip_plate and len(objects) > 1 and meas.min_body_gap_mm < pl.gap_mm - px_tol:
        reasons.append(f"本体間隔 {meas.min_body_gap_mm:.2f} mm < ルール {pl.gap_mm} mm")
    if not skip_plate and meas.min_margin_mm < pl.margin_mm - px_tol:
        reasons.append(f"プレート端の余白 {meas.min_margin_mm:.2f} mm < ルール {pl.margin_mm} mm")
    k = pl.center_keepout
    if not skip_plate and k.enabled and meas.keepout is not None and meas.keepout_pixels > 0:
        c, h = meas.keepout["center_mm"], meas.keepout["half_width_mm"]
        nearest = ""
        cands = [(o.footprint.distance(_band_geom(k, display)), o.name) for o in objects if o.footprint is not None]
        if cands:
            d, nm = min(cands)
            nearest = f"、最も近い物体 {nm}（本体から帯まで {d:.2f} mm）"
        reasons.append(f"ラフトより上の層 {meas.keepout_first_layer} でサポート本体／モデルが切れ目の帯（{k.coord_label()} {c:.2f} ± {h:.2f} mm）に掛かる"
                       f"（帯内 {meas.keepout_pixels} px。ラフト層の足 {meas.keepout_raft_pixels} px は許容）{nearest}")
    if not skip_plate and pl.max_exposure_pct > 0 and meas.exposure_model_max_pct > pl.max_exposure_pct + 1e-9:
        reasons.append(f"最大露光面積（モデルのみ、ラフト層を除く）{meas.exposure_model_max_mm2:.0f} mm²（層 {meas.exposure_model_max_layer}、"
                       f"{meas.exposure_model_max_pct:.1f} %） > 上限 {pl.max_exposure_pct:g} %")
    if meas.first_layer_empty:
        reasons.append("1 層目が空")
    if meas.empty_layers:
        reasons.append(f"空の層が {len(meas.empty_layers)} 枚（例: {meas.empty_layers[:5]}）")
    if abs(meas.elevation_measured_mm - sup.elevation_mm) > 0.5:
        warnings.append(f"実測した浮かせ高さ {meas.elevation_measured_mm:.2f} mm が設定 {sup.elevation_mm} mm と違う")
    diff = _check_settings(meas.settings, sup, slicer_elevation_mm)
    if diff:
        reasons.append("SL1 内のサポート設定が設定値と違う: " + ", ".join(f"{k}={d['got']}(期待 {d['want']})" for k, d in diff.items()))
    return VerifyResult(ok=not reasons, reasons=reasons, warnings=warnings, measurement=meas, objects=obj_rows,
                        failed_points=failed, unmatched_contacts=unmatched, settings_ok=not diff, settings_diff=diff,
                        fixable_by_retry=(len(reasons) == point_reasons))
