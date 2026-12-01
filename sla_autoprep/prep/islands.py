"""島の追跡と、本数ルールに従ったサポート点の自前配置。

用語
  層 i        : 部品単体の層。層 0 は部品の最下層（下端 z0）。層 i の断面は中央高さ z0 + (i+0.5)*lh で切る。
  島          : 1 つの層の断面のうち XY で連結な成分。層をまたいで「断面が重なる」ものを同じ島として追跡する。
  出現層      : その島が直下の層のどの島とも重ならずに現れた層。年齢 = 現在層 − 出現層（出現層で 0）。
  密度帯      : 年齢 < max_age_layers となる最初の帯の density_per_cm2（最後の帯 -1 は以降すべて）。
                既定（コード）: 年齢 0〜9 は 120、10〜19 は 100、20 以降は 60 本/cm²（値は設定ファイルで変える）。
  新しい下向き面: 層 i の島の断面から層 i−1 の断面全体を引いた領域（0°）のうち、1 層あたりの広がりが
                d = lh * tan(臨界角) を超える部分（前層を d 膨らませても残る部分を d 戻した範囲）。
                直下の層に支えられていない部分で、**点を置ける面**の判定にだけ使う（本数の計算には使わない）。
                臨界角は設定値（既定 40°）から relax_angles_deg の順に緩和し、最後は 0°（前層の断面をそのまま引く =
                新しい下向き面すべて）。候補点には「どの臨界角で初めて新しい面に入ったか」の段階（angle）を記録する。

本数（累積方式）
  各層 i、島ごとに  required = ceil(density(年齢) × その層の断面積 [cm²])（新しい島は min_points_per_island 以上）。
  分岐の子（出現層を継承した島）は、その層の断面積が split_min_area_mm2 未満なら required = 0（仮。断面が分かれる
  瞬間に 1 層だけ残る小さなかけらは親の断面に乗っていて、置ける下向き面も無い）。
  その島に属する点の累積 placed が required に足りなければ、不足分をその層までに現れたその島の下向き面に置く。
  累積は減らさない（断面が縮んでも、密度帯が下がって required が減っても、点は減らさない）。
  端数は層ごとに切り上げるので持ち越しは無い。

合流・分岐
  合流: 複数の島が 1 つになったら、重なりが最大の親（id と出現層）を引き継ぎ、累積は親の合計、候補点も引き継ぐ。
        旧方式の「若い方の出現層を引き継ぐ」は、累積方式では合流した断面全体に若い帯の密度が掛かり直して
        本数が跳ね上がるのでやめた（仮の解釈）。
  分岐: 1 つの島が複数に分かれたら、重なりが最大の子が親（id）を引き継ぎ、他の子は親の出現層を引き継いだ別の島になる
        （新しい島ではないので最低本数の対象外）。既に置いた点と候補点は XY がどの子の断面に入るかで分け、
        どの子にも入らない点は親を引き継いだ子に残る。
  島が消えてまた同じ場所に現れた場合は別の島（新しい出現層）。その XY の候補点は上の島のために作り直す。

点の置き方
  候補点は部品の XY 範囲に candidate_pitch_mm 刻みで張った格子。各候補は「初めて新しい下向き面に入った層」を
  出現層とし、z はその層の下端（誤差 ≤ lh/2。先端の食い込み 0.3 mm に対して無視できる）。メッシュがあれば
  最近傍の表面に寄せる。
  層 i で不足分 n を置くとき、縁からの距離（edge_margin → その半分 → 0）を外側、臨界角の段階（設定値 → 緩和）を内側の
  ループにして緩めながら（同じ縁の段階の中で臨界角を先に緩め、縁は後で詰める。研磨の段はさらに外側、下記）、
  その島の未使用候補のうち「層 i の断面を縮めた領域の内側」にあるものから選ぶ。各段階では
  その層で現れた新しい面の候補を先に、次にそれ以前の面の候補を、既に置いた点との 3D 距離が min_spacing_mm 以上の中で
  既置点から最も遠いものから順に選ぶ（farthest-point、乱数なし）。縁を緩めて置いた点は fallback、臨界角を緩めて置いた
  点は angle_relaxed としてレポートに出す。
  真に新しい島（分岐の子ではない）の先端（出現層から tip_layers 層 = 年齢 0〜tip_layers−1）では、最小間隔を
  tip_min_spacing_mm（0.6）に詰めて置く（小さな先端にも min_points_per_island 本以上を入れるため）。先端以降に置く点は、先端の
  点も含めた既置点から min_spacing_mm（0.9）以上離す。先端で置いた点は tip_points としてレポートに出る。
  各候補には「縁からどれだけ内側で選べたか」の段階（level: 0 = edge_margin、1 = +step、…）を記録しておき、
  立たなかった点の置き直し（verify）で縁から遠い候補に差し替えるのに使う。
  点ごとの所属（島）は合流・分岐で変わるので、meta の moves に [層, 島] の履歴を残す（検査で層ごとの累積を数えるため）。

被覆（coverage_radius_mm、既定 2.0 mm、0 で無効）
  本数ルールは点の数しか見ないので、累積が足りている島に後から現れた下向き面には点が付かない（後から分かれた枝が
  分かれるときに下の点を引き継いで足りていると、その先に現れる下向き面に 1 本も付かないことがある）。
  そこで各層・島で本数ルールの後に、その層で臨界角（設定値。緩和なし）より寝た新しい下向き面に入った候補（研磨石が届かない凹部を除く）が
  既に置いた点（全島）から R 以内にあるかを見て、R より遠い候補が残らないように点を足す（_cover。足した点も累積に数え、meta に coverage を付ける）。
  置く候補の選び方は _place と同じ入れ子（研磨の段 → 縁 → 臨界角）で、各段階では届かない候補を最も多く R 以内に入れる候補を 1 本ずつ選ぶ。
  届かない候補自身も（縁 0 まで緩めれば）置き場所になるので、普通は全部届く。届かなかった候補の数は coverage_uncovered に残す。

研磨石が届かない凹部
  造形後のバレル研磨で研磨石（半径 R = polish_ball_radius_mm）が届かない凹部に付いたサポートの跡は削れずに残るので、そこには点を置かない。
  候補が島に割り当てられたとき（層・島ごとにまとめて）、候補 (x, y, z) の最近傍の表面点 q とその面の外向き法線 n から研磨石の中心
  c = q + n·R を置き、c から部品表面までの距離が R − polish_margin_mm 未満（球が部品に食い込む）なら候補に unreachable を付ける。
  q は表面上の点で |c − q| = R なので距離は R 以下。平面・凸面はちょうど R で通り、凹部（内側の角から R 以内、曲率半径 R 未満の溝）だけが落ちる。
  unreachable の候補は点を置くとき（_place → _select / _select_dense / 格子選択）、代表点、置き直し（replace_failed）のすべてで使わない。
  本数ルールは変えないので、弾いた分は同じ島の他の下向き面に回り、それでも足りなければ不足として残る（新しい緩和はしない）。
  島ごとに「除いた候補数」（polish_excluded）と「不足のうち研磨石が原因の本数」（polish_shortfall_max: 不足が出た層で、
  unreachable も使ってよいとしたら何本置けたかを試して戻した数と不足の小さい方。層ごとの最大）を記録する。

研磨石の当たりやすさの段（polish_prefer_radii_mm、既定 [10.0, 5.0, 3.5, 2.5]。区切りも）
  凹面は曲率半径が小さいほど研磨石が当たりにくく跡が残りやすいので、同じ判定を大きい半径でも行い、大きい研磨石が当たる面から順に使う。
  候補に段（polish_tier）を付ける: 段 0 = 先頭の半径（10.0）の球が接する（平面・凸面）、
  段 k = k 番目の半径は接するが k−1 番目は接しない、最後の段 = どの半径も接しない（R 1.5 は接する）。段の判定は unreachable と同じ時期・同じ最近傍
  （q と法線は 1 回だけ求め、半径ごとに中心 c と距離だけ計算し直す。大きい半径から順に、接した候補は以降の半径を調べない）。unreachable の候補は最後の段。
  点を置くとき（_place）は、研磨の段（外側）→ 縁からの距離（中）→ 臨界角の段階（内側）の入れ子で緩める。段 0 の候補だけで従来どおり
  縁 0.5 → 0.25 → 0 の各段階で臨界角を設定値 → 緩和と使い、まだ足りなければ段 1 まで許して同じことを繰り返す（緩める順は 臨界角 → 縁 → 研磨の段）。
  縁が外側・臨界角が内側（臨界角を縁より先に緩める。sla_autoprep/prep/README.md 6 節 4 項）なのは段なしと同じで、
  段を下げる前に縁を詰めるよう段をいちばん外側に置く。置き直し（replace_failed）も段を外側にする。
  段は優先順を決めるだけで候補を除かない（本数ルール・不足は変わらない）。polish_prefer_radii_mm = [] なら全候補が段 0 で、点の位置は従来と同じ。
  点の meta に polish_tier（段なしなら付けない）、島・部品に段ごとの本数（polish_tier_points）を残す。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from .config import SupportCfg
from .geometry import LayerStack

DENSE_RATIO = 1.5   # 目標間隔 sqrt(面積/(0.866 n)) が min_spacing のこの倍率未満なら格子から選ぶ（farthest-point だけでは 6 割程度しか入らない）


@dataclass
class Island:
    id: int
    birth: int
    end: int | None = None
    parents: list[int] = field(default_factory=list)
    merged_into: int | None = None
    genuine: bool = True            # 真に新しい島（直下に何もなく現れた）。分岐の子（出現層を継承）は False。先端の間隔詰めの対象判定に使う
    placed: int = 0                 # 累積（この島に属する点の数。合流で足し、分岐で分ける）
    tip_points: int = 0             # 先端（出現層から tip_layers 層）で間隔を詰めて置いた点
    required_max: int = 0           # 必要本数の最大値とその層
    required_max_layer: int = -1
    area_max_cm2: float = 0.0       # 断面積の最大値とその層
    area_max_layer: int = -1
    fallback: int = 0               # 縁を緩和して置いた点
    angle_relaxed: int = 0          # 臨界角を緩和して置いた点
    shortfall_max: int = 0          # 置けなかった不足分の最大（0 なら全層で必要本数を満たした）
    polish_excluded: int = 0        # 研磨石が届かない凹部として除いた候補の数（この島に割り当てたときに数える）
    polish_shortfall_max: int = 0   # 不足のうち研磨石の判定が原因の本数（層ごとの最大。unreachable も使えば置けた本数と不足の小さい方）
    polish_tier_points: list = field(default_factory=list)   # 研磨の段ごとに置いた点の数（段なしなら空。置いた時点の島に数える）
    coverage_points: int = 0        # 被覆（coverage_radius_mm）のために本数ルールとは別に足した点
    coverage_uncovered: int = 0     # 被覆で点を足しても届かなかった候補の数（置ける候補が無い。0 が普通）
    trace: list = field(default_factory=list)   # 層ごと [層, 年齢, 断面積 cm², 必要本数, 累積]

    def to_dict(self, z0: float, lh: float) -> dict:
        return dict(id=self.id, birth_layer=self.birth, end_layer=self.end, birth_z_mm=round(z0 + self.birth * lh, 3),
                    layer_height=lh, parents=self.parents, merged_into=self.merged_into, planned_points=self.placed,
                    required_max=self.required_max, required_max_layer=self.required_max_layer,
                    required_max_z_mm=round(z0 + self.required_max_layer * lh, 3) if self.required_max_layer >= 0 else None,
                    area_max_cm2=round(self.area_max_cm2, 4), area_max_layer=self.area_max_layer,
                    fallback_points=self.fallback, angle_relaxed_points=self.angle_relaxed, shortfall_max=self.shortfall_max,
                    genuine=self.genuine, tip_points=self.tip_points,
                    polish_excluded_candidates=self.polish_excluded, polish_shortfall_max=self.polish_shortfall_max,
                    polish_tier_points=list(self.polish_tier_points),
                    coverage_points=self.coverage_points, coverage_uncovered=self.coverage_uncovered,
                    trace=[[t[0], t[1], round(t[2], 4), t[3], t[4]] for t in self.trace])


@dataclass
class CandidatePool:
    """候補点。配列は同じ長さ。"""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    island: np.ndarray        # 所属する島 id（-1 = 未割当）
    birth: np.ndarray         # 新しい下向き面に入った層（-1 = 未割当）
    level: np.ndarray         # 選べた縁からの段階（-1 = 一度も内側に入っていない）
    angle: np.ndarray         # 新しい面に入ったときの臨界角の段階（0 = 設定値、1〜 = 緩和、-1 = 未割当）
    unreachable: np.ndarray | None = None   # 研磨石が届かない凹部（True の候補には点を置かない。島に割り当てたときに判定）
    polish_tier: np.ndarray | None = None   # 研磨石の当たりやすさの段（0 = 最も大きい球が接する。段なしなら全部 0。unreachable と同じ時期に判定）

    def __post_init__(self):
        if self.unreachable is None:
            self.unreachable = np.zeros(len(self.x), bool)
        if self.polish_tier is None:
            self.polish_tier = np.zeros(len(self.x), int)

    def __len__(self) -> int:
        return len(self.x)

    def xyz(self, idx) -> np.ndarray:
        return np.stack([self.x[idx], self.y[idx], self.z[idx]], axis=-1)

    def append(self, x, y, z, island, birth, angle) -> np.ndarray:
        """候補をまとめて追加し、追加した添字を返す。"""
        n0 = len(self)
        x, y, z = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float), np.atleast_1d(z).astype(float)
        k = len(x)
        self.x, self.y, self.z = np.append(self.x, x), np.append(self.y, y), np.append(self.z, z)
        self.island = np.append(self.island, np.full(k, island, int))
        self.birth = np.append(self.birth, np.full(k, birth, int))
        self.level = np.append(self.level, np.full(k, -1, int))
        self.angle = np.append(self.angle, np.full(k, angle, int))
        self.unreachable = np.append(self.unreachable, np.zeros(k, bool))
        self.polish_tier = np.append(self.polish_tier, np.zeros(k, int))
        return np.arange(n0, n0 + k)

    def save(self, path: str) -> None:
        np.savez_compressed(path, x=self.x, y=self.y, z=self.z, island=self.island, birth=self.birth, level=self.level,
                            angle=self.angle, unreachable=self.unreachable, polish_tier=self.polish_tier)

    @classmethod
    def load(cls, path: str) -> "CandidatePool":
        d = np.load(path)
        return cls(x=d["x"], y=d["y"], z=d["z"], island=d["island"], birth=d["birth"], level=d["level"], angle=d["angle"],
                   unreachable=d["unreachable"] if "unreachable" in d else None,
                   polish_tier=d["polish_tier"] if "polish_tier" in d else None)


def final_island(meta: dict) -> int:
    """点の最終的な所属（合流・分岐の履歴 moves の最後）。"""
    moves = meta.get("moves") or []
    return int(moves[-1][1]) if moves else int(meta["island"])


def island_at(meta: dict, layer: int) -> int:
    """層 layer でのその点の所属。"""
    isl = int(meta["island"])
    for l, i in meta.get("moves") or []:
        if l <= layer:
            isl = int(i)
        else:
            break
    return isl


@dataclass
class PartPlan:
    key: str
    z0: float
    layer_height: float
    n_layers: int
    islands: list[Island]
    points: np.ndarray            # (N, 3) 物体座標
    meta: list[dict]              # 点ごと: island（置いたときの島）, layer, birth_layer, cand, fallback, angle_level, moves
    used: np.ndarray              # pool のどの候補を使ったか（bool）
    pool: CandidatePool
    margin_levels: list[float]
    angle_levels: list[float]
    required_per_layer: list[int] = field(default_factory=list)   # 層ごとの必要本数の合計（全島）
    area_per_layer: list[float] = field(default_factory=list)     # 層ごとの断面積の合計 [cm²]
    polish_radius_mm: float = 0.0                                 # 研磨石の判定に使った半径（0 = 判定していない。無効かメッシュ無し）
    polish_prefer_radii_mm: list = field(default_factory=list)    # 研磨の段の判定に使った半径（空 = 段なし。メッシュ無しも空）
    coverage_radius_mm: float = 0.0                               # 被覆の距離（0 = 無効）

    def polish_tier_totals(self) -> list[int]:
        """研磨の段ごとの本数（計画時。各点を置いた島で数えたものの合計）。段なしなら空。"""
        if not self.polish_prefer_radii_mm:
            return []
        out = [0] * (len(self.polish_prefer_radii_mm) + 1)
        for i in self.islands:
            for t, c in enumerate(i.polish_tier_points):
                out[t] += c
        return out

    def summary(self) -> dict:
        live = [i for i in self.islands if i.merged_into is None]
        req = self.required_per_layer
        peak_layer = int(np.argmax(req)) if req else -1
        area = self.area_per_layer
        area_layer = int(np.argmax(area)) if area else -1
        return dict(part=self.key, layers=self.n_layers, layer_height=self.layer_height, islands=len(live),
                    planned_total=int(len(self.points)),
                    required_peak=int(req[peak_layer]) if req else 0, required_peak_layer=peak_layer,
                    required_peak_z_mm=round(self.z0 + peak_layer * self.layer_height, 3) if peak_layer >= 0 else None,
                    area_max_cm2=round(float(area[area_layer]), 4) if area else 0.0, area_max_layer=area_layer,
                    fallback_points=sum(i.fallback for i in self.islands),
                    angle_relaxed_points=sum(i.angle_relaxed for i in self.islands),
                    tip_points=sum(i.tip_points for i in self.islands),
                    shortfall_max=max((i.shortfall_max for i in self.islands), default=0),
                    polish_ball_radius_mm=self.polish_radius_mm,
                    polish_excluded_candidates=sum(i.polish_excluded for i in self.islands),
                    polish_shortfall_max=max((i.polish_shortfall_max for i in self.islands), default=0),
                    polish_prefer_radii_mm=list(self.polish_prefer_radii_mm), polish_tier_points=self.polish_tier_totals(),
                    coverage_radius_mm=self.coverage_radius_mm,
                    coverage_points=sum(i.coverage_points for i in self.islands),
                    coverage_uncovered=sum(i.coverage_uncovered for i in self.islands),
                    island_table=[i.to_dict(self.z0, self.layer_height) for i in self.islands])


def _overlap_area(a, b) -> float:
    if not a.intersects(b):
        return 0.0
    return float(shapely.intersection(a, b).area)


def _inside(geom, x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """idx の候補のうち geom の内側にあるものを返す（外接箱で絞ってから判定）。"""
    if len(idx) == 0 or geom is None or geom.is_empty:
        return idx[:0]
    minx, miny, maxx, maxy = geom.bounds
    bb = idx[(x[idx] >= minx) & (x[idx] <= maxx) & (y[idx] >= miny) & (y[idx] <= maxy)]
    if len(bb) == 0:
        return bb
    return bb[shapely.contains_xy(geom, x[bb], y[bb])]


class PolishCheck:
    """バレル研磨の研磨石（半径 R）が届かない凹部の判定。

    点 p の最近傍の表面点 q と、その面（最近傍の面）の外向き法線 n から、研磨石の中心 c = q + n·R を置く。c から部品表面までの距離が
    R − margin 未満（球が部品に食い込む）なら届かない（True）。q は表面上で |c − q| = R なので距離は R 以下で、平面・凸面はちょうど R。
    最近傍の表面点と距離は三角形ごとの厳密計算（trimesh.proximity.closest_point と同じ方式: 最寄りの頂点までの距離の箱に掛かる面を
    rtree で集めて最近点を計算）。trimesh の関数は呼ぶたびに頂点の KD 木を作り直す（層・島ごとに
    呼ぶと計画が大きく遅くなる）ので、KD 木と rtree を 1 度だけ作って使い回す。表面サンプル＋cKDTree の近似も試したが、サンプルを作る時間で
    ダミー部品では遅かった。
    外向き: 閉じたメッシュで体積が負（面の向きが内向き）なら法線を反転する。閉じていなければ面の向きをそのまま使う（STL は外向きが規約）。
    研磨の段: check(pts, radii) が同じ最近傍 q・法線で、radii（大きい順）の半径ごとに同じ判定をして段を返す（木は共有）。
    接する球の半径は単調（半径 R の球が接するなら、同じ点で接する小さい球はその内側にあるので接する）なので、大きい半径で接した点は以降を調べない。"""

    TIE_D2 = 1e-12      # 最近点までの距離の 2 乗がこれ以内で同じなら同点（辺・頂点が最近点）。点へ向かうベクトルと法線が最もそろう面を選ぶ

    def __init__(self, mesh, radius_mm: float, margin_mm: float):
        self.mesh = mesh
        self.radius = float(radius_mm)
        self.margin = float(margin_mm)
        self.limit = float(radius_mm) - float(margin_mm)
        sign = -1.0 if (mesh.is_watertight and mesh.volume < 0) else 1.0
        self.normals = np.asarray(mesh.face_normals, float) * sign
        self.tris = np.asarray(mesh.triangles, float)
        self.vtree = cKDTree(np.asarray(mesh.vertices, float)[mesh.referenced_vertices])
        self.rtree = mesh.triangles_tree
        self._tri_ball = None       # 三角形の外接球と小さい三角形の KD 木（_tri_index。研磨の段の判定用、初回に作る）

    def closest(self, pts: np.ndarray, max_dist: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """各点の最近傍の表面点・距離・面。max_dist を渡すと探す範囲をその距離までに絞り、それより遠い点は距離 inf・面 -1。"""
        from trimesh.triangles import closest_point as tri_closest
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        out_q, out_d, out_t = np.zeros((n, 3)), np.full(n, np.inf), np.full(n, -1, int)
        if n == 0:
            return out_q, out_d, out_t
        r = self.vtree.query(pts)[0] + 1e-9            # 最寄りの頂点までの距離（最近点はこの箱の中の面にある）
        if max_dist is not None:
            r = np.minimum(r, max_dist + 1e-9)
        ids, counts = self.rtree.intersection_v(pts - r[:, None], pts + r[:, None])
        ids, counts = np.asarray(ids, int), np.asarray(counts, int)
        if len(ids) == 0:
            return out_q, out_d, out_t
        rep = np.repeat(np.arange(n), counts)
        q = tri_closest(self.tris[ids], pts[rep])
        v = pts[rep] - q
        d2 = np.einsum("ij,ij->i", v, v)
        has = counts > 0
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        mins = np.full(n, np.inf)
        mins[has] = np.minimum.reduceat(d2, starts[has])
        tied = d2 <= mins[rep] + self.TIE_D2
        score = np.where(tied, np.einsum("ij,ij->i", self.normals[ids], v), -np.inf)
        order = np.lexsort((-score, rep))                # 点ごと（rep の順）に score の大きい順
        best = order[starts[has]]
        out_q[has], out_d[has], out_t[has] = q[best], np.sqrt(d2[best]), ids[best]
        if max_dist is not None:
            far = out_d > max_dist
            out_d[far], out_t[far] = np.inf, -1
        return out_q, out_d, out_t

    def _bad(self, q: np.ndarray, tri: np.ndarray, radius: float) -> np.ndarray:
        """最近傍の表面点 q・面 tri（closest の結果）で、法線の先の半径 radius の球が部品に食い込むか（True = 接しない）。"""
        limit = float(radius) - self.margin
        bad = np.zeros(len(q), bool)
        if len(q) == 0 or limit <= 0:
            return bad
        ok = tri >= 0
        c = q[ok] + self.normals[tri[ok]] * float(radius)
        _, d, _ = self.closest(c, max_dist=limit)
        bad[ok] = d < limit
        return bad

    CHUNK = 256         # _bad_fast で一度に調べる点の数（組の配列の大きさを抑える）
    BIG_PCT = 99.0      # _bad_fast: 外接球の半径がこの百分位を超える三角形（大きい三角形、約 1 %）は別に総当たりで調べる

    def _tri_index(self):
        """三角形の外接球（中心・半径）と、小さい三角形の中心の KD 木（研磨の段の判定用。初回に作る）。"""
        if self._tri_ball is None:
            cen = self.tris.mean(axis=1)
            rad = np.sqrt(np.max(np.einsum("ijk,ijk->ij", self.tris - cen[:, None], self.tris - cen[:, None]), axis=1))
            r0 = float(np.percentile(rad, self.BIG_PCT)) if len(rad) else 0.0
            small = rad <= r0
            self._tri_ball = (cen, rad, r0, cKDTree(cen[small]), np.nonzero(small)[0], np.nonzero(~small)[0])
        return self._tri_ball

    def _bad_fast(self, q: np.ndarray, tri: np.ndarray, radius: float) -> np.ndarray:
        """_bad と同じ判定（球の中心 c から表面までの距離 < radius − margin）を、大きい半径でも速く行う（研磨の段用）。
        (1) c から最寄りの頂点までの距離が limit 未満なら食い込む（頂点は表面上）。(2) 残りは、外接球が c から limit 以内に掛かる三角形だけ最近点を求める
        （掛からない三角形は距離 ≥ limit）。候補の三角形は、外接球の半径が r0（99 百分位）以下のものは中心の KD 木で c から limit + r0 以内を引き、
        それより大きい三角形（約 1 %）は総当たりで集める。_bad のように c ± limit の箱を rtree で引くと、半径 5 で 1 点あたり数千、半径 10 では
        さらに多くの三角形が入って遅い（R 10 で 4 倍ほど遅い）。結果は _bad と同じ（_bad は R 1.5 の判定にそのまま使い、
        段なしの挙動を変えない）。"""
        from trimesh.triangles import closest_point as tri_closest
        limit = float(radius) - self.margin
        bad = np.zeros(len(q), bool)
        if len(q) == 0 or limit <= 0:
            return bad
        cen, rad, r0, kd, small_ids, big_ids = self._tri_index()
        ok = np.nonzero(tri >= 0)[0]
        c = q[ok] + self.normals[tri[ok]] * float(radius)
        near = self.vtree.query(c)[0] < limit
        bad[ok[near]] = True
        rest = np.nonzero(~near)[0]
        for a in range(0, len(rest), self.CHUNK):
            j = rest[a:a + self.CHUNK]
            cj = c[j]
            lists = kd.query_ball_point(cj, limit + r0 + 1e-9, return_sorted=False) if len(small_ids) else [[] for _ in j]
            counts = np.fromiter((len(l) for l in lists), int, len(lists))
            ids = small_ids[np.concatenate([np.asarray(l, int) for l in lists])] if counts.sum() else np.zeros(0, int)
            rep = np.repeat(np.arange(len(j)), counts)
            if len(big_ids):
                v = cj[:, None, :] - cen[big_ids][None]
                r2, b2 = np.nonzero(np.einsum("ijk,ijk->ij", v, v) < (limit + rad[big_ids][None]) ** 2)
                ids, rep = np.concatenate([ids, big_ids[b2]]), np.concatenate([rep, r2])
            if len(ids) == 0:
                continue
            v = cj[rep] - cen[ids]
            keep = np.einsum("ij,ij->i", v, v) < (limit + rad[ids]) ** 2
            if not keep.any():
                continue
            ids, rep = ids[keep], rep[keep]
            w = cj[rep] - tri_closest(self.tris[ids], cj[rep])
            hit = np.einsum("ij,ij->i", w, w) < limit * limit
            bad[ok[j[np.unique(rep[hit])]]] = True
        return bad

    def check(self, pts, radii=()) -> tuple[np.ndarray, np.ndarray]:
        """(届かない = self.radius の球が接しない, 研磨の段)。段 = radii（大きい順）のうち最初に球が接する半径の番号、どれも接しなければ len(radii)。
        届かない点の段は len(radii)。radii が空なら段は全部 0。最近傍 q と法線は 1 回だけ求める。"""
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        bad, tier = np.zeros(n, bool), np.zeros(n, int)
        radii = [float(r) for r in radii]
        if n == 0 or (self.limit <= 0 and not radii):
            return bad, tier
        q, _, tri = self.closest(pts)
        if self.limit > 0:
            bad = self._bad(q, tri, self.radius)
        if radii:
            tier[bad] = len(radii)
            rem = np.nonzero(~bad)[0]
            for k, r in enumerate(radii):
                if len(rem) == 0:
                    break
                b = self._bad_fast(q[rem], tri[rem], r)
                tier[rem[~b]] = k
                rem = rem[b]
            tier[rem] = len(radii)
        return bad, tier

    def __call__(self, pts) -> np.ndarray:
        return self.check(pts)[0]


class _Planner:
    def __init__(self, stack: LayerStack, cfg: SupportCfg, margin_levels: list[float], mesh=None):
        self.stack, self.cfg, self.mesh = stack, cfg, mesh
        # 研磨石が届かない凹部の判定（メッシュがあり、半径が正のときだけ）
        self.polish = PolishCheck(mesh, cfg.polish_ball_radius_mm, cfg.polish_margin_mm) \
            if (mesh is not None and cfg.polish_ball_radius_mm > 0) else None
        # 研磨石の当たりやすさの段: 同じ KD 木・rtree を使う（R 1.5 の判定が無効なら半径 0 の判定器を段のためだけに作る）
        self.tier_radii = list(cfg.polish_prefer_radii_mm) if mesh is not None else []
        self.polish_tiers = (self.polish or PolishCheck(mesh, 0.0, cfg.polish_margin_mm)) if self.tier_radii else None
        self.n_tiers = len(self.tier_radii) + 1     # 段なしなら 1（全候補が段 0）
        self.allow_unreachable = False          # True の間は unreachable の候補も使う（研磨石が原因の不足を数える試行だけ）
        self.margin_levels = list(margin_levels)
        self.lh = stack.layer_height
        self.angle_levels = cfg.angle_levels_deg
        self.buffer_d = [self.lh * math.tan(math.radians(a)) if a > 0 else 0.0 for a in self.angle_levels]
        self.islands: dict[int, Island] = {}
        self.next_id = 0
        self.chosen: list[np.ndarray] = []      # (3,) ごと
        self.meta: list[dict] = []
        self.cand_meta: dict[int, int] = {}     # 候補の添字 → meta の添字
        self.tree: cKDTree | None = None
        self.required_per_layer: list[int] = []
        self.area_per_layer: list[float] = []
        self._build_pool()

    # ---------------------------------------------------------------- 候補格子
    def _build_pool(self) -> None:
        polys = [p for layer in self.stack.layers for p in layer]
        if not polys:
            raise ValueError("断面が空（メッシュが薄すぎるか読めていない）")
        b = np.array([p.bounds for p in polys])
        minx, miny, maxx, maxy = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        pitch = self.cfg.candidate_pitch_mm
        gx = np.arange(minx + pitch / 2, maxx, pitch)
        gy = np.arange(miny + pitch / 2, maxy, pitch)
        GX, GY = np.meshgrid(gx, gy)
        n = GX.size
        self.grid_origin = (float(gx[0]) if len(gx) else 0.0, float(gy[0]) if len(gy) else 0.0)
        self.pool = CandidatePool(x=GX.ravel().astype(float), y=GY.ravel().astype(float), z=np.zeros(n),
                                  island=np.full(n, -1, int), birth=np.full(n, -1, int), level=np.full(n, -1, int),
                                  angle=np.full(n, -1, int))
        self.used = np.zeros(n, bool)

    def _append(self, x, y, z, island: int, birth: int, angle: int) -> np.ndarray:
        idx = self.pool.append(x, y, z, island, birth, angle)
        self.used = np.append(self.used, np.zeros(len(idx), bool))
        return idx

    def _mark_unreachable(self, idx: np.ndarray, isl: Island) -> None:
        """島 isl に割り当てた候補 idx に研磨石の判定（届かない、研磨の段）を付け、除いた数を島に数える。"""
        if len(idx) == 0 or (self.polish is None and self.polish_tiers is None):
            return
        if self.polish_tiers is None:
            bad = self.polish(self.pool.xyz(idx))
        else:
            bad, tier = self.polish_tiers.check(self.pool.xyz(idx), self.tier_radii)
            self.pool.polish_tier[idx] = tier
        if self.polish is not None:
            self.pool.unreachable[idx] = bad
            isl.polish_excluded += int(bad.sum())

    # ---------------------------------------------------------------- 距離
    def _dist_to_chosen(self, idx: np.ndarray) -> np.ndarray:
        if not self.chosen:
            return np.full(len(idx), np.inf)
        if self.tree is None:
            self.tree = cKDTree(np.array(self.chosen))
        d, _ = self.tree.query(self.pool.xyz(idx), k=1)
        return d

    def _take(self, k: int, meta: dict) -> None:
        p = self.pool
        self.used[k] = True
        self.chosen.append(np.array([p.x[k], p.y[k], p.z[k]]))
        self.tree = None
        self.cand_meta[k] = len(self.meta)
        self.meta.append(dict(meta, cand=int(k), moves=[]))

    def _select(self, idx: np.ndarray, n: int, geom_for_first, meta: dict, spacing: float) -> int:
        """idx の候補から n 個を farthest-point で選ぶ（既置点との 3D 距離 ≥ spacing）。戻り値は選べた数。"""
        if n <= 0 or len(idx) == 0:
            return 0
        d = self._dist_to_chosen(idx)
        placed = 0
        while placed < n:
            ok = d >= spacing
            if not ok.any():
                break
            if np.isinf(d).all():
                # 最初の点: 縁から最も遠い候補（領域が無ければ先頭）
                if geom_for_first is None or geom_for_first.is_empty:
                    j = 0
                else:
                    depth = shapely.distance(shapely.points(self.pool.x[idx], self.pool.y[idx]), geom_for_first.boundary)
                    j = int(np.argmax(depth))
            else:
                dd = np.where(ok, d, -1.0)
                j = int(np.argmax(dd))
            k = int(idx[j])
            self._take(k, meta)
            placed += 1
            delta = np.sqrt((self.pool.x[idx] - self.pool.x[k]) ** 2 + (self.pool.y[idx] - self.pool.y[k]) ** 2
                            + (self.pool.z[idx] - self.pool.z[k]) ** 2)
            d = np.minimum(d, delta)
            d[j] = 0.0
        return placed

    def _lattice(self, area_mm2: float, n: int, s: float) -> tuple[int, int] | None:
        """n 本を面積 area_mm2 に入れるのに要る密度が高い（目標間隔が min_spacing の dense_ratio 倍未満）なら、
        min_spacing を満たす格子（列の刻み cx、行の刻み cy。候補格子の刻み単位、行ごとに半分ずらす）のうち
        n 本が入る最も粗いもの（無ければ最も密なもの）を返す。そうでなければ None（farthest-point のみ）。"""
        pitch = self.cfg.candidate_pitch_mm
        if n <= 0 or area_mm2 <= 0:
            return None
        target = math.sqrt(area_mm2 / (0.866 * n))
        if target >= DENSE_RATIO * s:
            return None
        kmax = int(math.ceil(2 * s / pitch)) + 1
        feasible = []
        for cy in range(1, kmax + 1):
            for cx in range(1, kmax + 1):
                off = cx // 2
                d = min(cx * pitch, 2 * cy * pitch, math.hypot(off * pitch, cy * pitch), math.hypot((cx - off) * pitch, cy * pitch))
                if d >= s - 1e-9:
                    feasible.append((cx * cy * pitch * pitch, cx, cy))
        if not feasible:
            return None
        fits = [f for f in feasible if area_mm2 / f[0] >= n]
        _, cx, cy = max(fits) if fits else min(feasible)
        return cx, cy

    def _select_dense(self, idx: np.ndarray, n: int, geom, meta: dict, spacing: float) -> int:
        """必要密度が高いときは格子上の候補から先に選び（farthest-point、spacing を満たす最密に近い配置）、
        足りなければ残りの候補から farthest-point で足す。"""
        if n <= 0 or len(idx) == 0:
            return 0
        lat = self._lattice(float(geom.area) if geom is not None and not geom.is_empty else 0.0, n, spacing)
        got = 0
        if lat is not None:
            cx, cy = lat
            pitch = self.cfg.candidate_pitch_mm
            ix = np.rint((self.pool.x[idx] - self.grid_origin[0]) / pitch).astype(int)
            iy = np.rint((self.pool.y[idx] - self.grid_origin[1]) / pitch).astype(int)
            on = (iy % cy == 0) & ((ix - ((iy // cy) % 2) * (cx // 2)) % cx == 0)
            got = self._select(idx[on], n, geom, meta, spacing)
            if got >= n:
                return got
            idx = idx[~self.used[idx]]
        return got + self._select(idx, n - got, geom, meta, spacing)

    # ---------------------------------------------------------------- 島の追跡
    def _new_island(self, birth: int, parents: list[int] | None = None) -> Island:
        isl = Island(id=self.next_id, birth=birth, parents=list(parents or []), genuine=not parents,
                     polish_tier_points=[0] * self.n_tiers if self.tier_radii else [])
        self.islands[isl.id] = isl
        self.next_id += 1
        return isl

    def _resolve(self, pid: int) -> int:
        """合流で id が変わった島の現在の id。"""
        while self.islands[pid].merged_into is not None:
            pid = self.islands[pid].merged_into
        return pid

    def _move_points(self, cand_idx: np.ndarray, to_id: int, layer: int) -> int:
        """候補 cand_idx の所属を to_id に変え、置いた点には履歴を残す。戻り値は移った点の数。"""
        self.pool.island[cand_idx] = to_id
        n = 0
        for k in cand_idx[self.used[cand_idx]]:
            self.meta[self.cand_meta[int(k)]]["moves"].append([int(layer), int(to_id)])
            n += 1
        return n

    def _match(self, i: int, polys: list[Polygon], prev: list[tuple[Polygon, int]]) -> list[tuple[Polygon, Island, bool]]:
        """現在層のポリゴンに島を割り当てる。戻り値は (ポリゴン, 島, 新規か)。"""
        ov = np.zeros((len(polys), len(prev)))
        for a, poly in enumerate(polys):
            for b, (pp, _) in enumerate(prev):
                ov[a, b] = _overlap_area(poly, pp)
        assigned: list[Island | None] = [None] * len(polys)
        is_new = [False] * len(polys)
        continued: dict[int, int] = {}   # 親 id -> それを引き継ぐ現在ポリゴン
        # 各親について、重なりが最大の子が引き継ぐ
        for b, (pp, pid) in enumerate(prev):
            col = ov[:, b]
            if len(col) == 0 or col.max() <= 0:
                continue
            a = int(np.argmax(col))
            continued.setdefault(pid, a)
        col_of = {pid: b for b, (_, pid) in enumerate(prev)}
        # 先に合流（親を引き継ぐ子）を処理し、分岐の副（別の島になる子）はその後に処理する
        order = sorted(range(len(polys)), key=lambda a: (0 if any(continued.get(pid) == a for pid in col_of) else 1, a))
        for a in order:
            poly = polys[a]
            parents = [prev[b][1] for b in np.nonzero(ov[a] > 0)[0]]
            if not parents:
                assigned[a] = self._new_island(i)
                is_new[a] = True
                continue
            mine = [pid for pid in parents if continued.get(pid) == a]
            if not mine:
                # 分岐の副: 重なりが最大の親の出現層を引き継いだ別の島。XY がこの断面に入る点・候補を引き継ぐ
                dom = parents[int(np.argmax([ov[a, col_of[pid]] for pid in parents]))]
                dom_now = self._resolve(dom)
                child = self._new_island(self.islands[dom].birth, parents=[dom_now])
                idx = np.nonzero(self.pool.island == dom_now)[0]
                moved = self._move_points(_inside(poly, self.pool.x, self.pool.y, idx), child.id, i)
                child.placed += moved
                self.islands[dom_now].placed -= moved
                assigned[a] = child
                continue
            # 重なり最大の親を本体として引き継ぎ、残りを合流させる
            dom = max(mine, key=lambda pid: (ov[a, col_of[pid]], -pid))
            isl = self.islands[dom]
            for pid in mine:
                if pid == dom:
                    continue
                other = self.islands[pid]
                other.end = i - 1
                other.merged_into = dom
                isl.placed += other.placed                 # 累積は親の合計（other.placed は合流前の値のまま残す）
                isl.parents.append(pid)                    # 出現層は重なり最大の親のまま（仮。README 参照）
                self._move_points(np.nonzero(self.pool.island == pid)[0], dom, i)
            assigned[a] = isl
        return [(poly, isl, new) for poly, isl, new in zip(polys, assigned, is_new)]

    # ---------------------------------------------------------------- 候補の割当
    def _zones(self, poly, grown: list) -> list:
        """層の島 poly の新しい下向き面を、臨界角の段階ごとに返す。
        段階 k の面 = 「前層の断面をそのまま引いた領域（0°）」のうち、前層を d_k 膨らませても残る部分を d_k 戻した範囲
        （= 1 層あたりの広がりが d_k = lh·tan(臨界角_k) を超える面。広がりが d_k 未満の面 = 臨界角より立った面は含まない）。
        最後の段階（0°）は 0° の領域そのもの。前層が無ければ全段階が poly。"""
        if grown[0] is None:
            return [poly] * len(grown)
        base = poly.difference(grown[-1]) if self.buffer_d[-1] > 0 else poly.difference(grown[-1])
        zones = []
        for k, (g, d) in enumerate(zip(grown, self.buffer_d)):
            if k == len(grown) - 1:
                zones.append(base)
                continue
            core = poly.difference(g)
            zones.append(core.buffer(d).intersection(base) if (not core.is_empty and d > 0) else (core if d <= 0 else core))
        return zones

    def _assign_candidates(self, i: int, isl: Island, zones: list) -> None:
        """層 i の島 isl の新しい下向き面（臨界角の段階ごと zones[k]）に入った候補を島に割り当てる。
        未割当の候補はそのまま割り当て、別の島に割当済み（下に別の島があった）の候補は同じ XY に新しい候補を作る。"""
        p = self.pool
        done = np.zeros(len(p), bool)
        assigned = []
        for k, region in enumerate(zones):
            if region is None or region.is_empty:
                continue
            idx = np.nonzero(~done)[0]
            got = _inside(region, p.x, p.y, idx)
            if len(got) == 0:
                continue
            done[got] = True
            free = got[p.birth[got] < 0]
            p.birth[free] = i
            p.island[free] = isl.id
            p.z[free] = self.stack.z_bottom(i)
            p.angle[free] = k
            assigned.append(free)
            other = got[(p.birth[got] >= 0) & (p.island[got] != isl.id)]
            if len(other):
                new = self._append(p.x[other], p.y[other], np.full(len(other), self.stack.z_bottom(i)), isl.id, i, k)
                done = np.append(done, np.ones(len(new), bool))
                assigned.append(new)
        if assigned:
            self._mark_unreachable(np.concatenate(assigned), isl)

    # ---------------------------------------------------------------- 点を置く
    def _place(self, i: int, isl: Island, poly, n: int) -> int:
        """層 i で島 isl に n 本置く。研磨の段（外側）→ 縁からの距離（中）→ 臨界角の段階（内側）の入れ子で緩める
        （段 0 の候補だけで、従来どおり縁 0.5 → 0.25 → 0 の各段階で臨界角を設定値 → 緩和と使い、まだ足りなければ段 1 まで許して同じことを繰り返す。
        緩める順は 臨界角 → 縁 → 研磨の段。既存の縁と臨界角の相対順はそのまま）。戻り値は置けた数。
        真に新しい島の先端（年齢 < tip_layers）では最小間隔を tip_min_spacing_mm に詰める。先端以降に置く点は
        先端の点も含めた既置点から min_spacing_mm 以上離す。段なし（polish_prefer_radii_mm = []）なら全候補が段 0 で、従来と同じ順。"""
        p = self.pool
        got = 0
        spacing = self.cfg.spacing_for(isl.genuine, i - isl.birth)
        tip = spacing < self.cfg.min_spacing_mm
        margins = [(0, self.margin_levels[0]), (1, self.margin_levels[0] / 2), (2, 0.0)]
        avail = ~self.used if self.allow_unreachable else (~self.used & ~p.unreachable)   # 研磨石が届かない凹部の候補は使わない
        ers: dict[int, object] = {}
        for pt in range(self.n_tiers):
            for fb, m in margins:
                if fb not in ers:
                    ers[fb] = poly.buffer(-m) if m > 0 else poly
                er = ers[fb]
                if er.is_empty:
                    continue
                for k in range(len(self.angle_levels)):
                    own = np.nonzero((p.island == isl.id) & avail & (p.angle >= 0) & (p.angle <= k) & (p.polish_tier <= pt))[0]
                    if len(own) == 0:
                        continue
                    meta = dict(island=isl.id, layer=i, fallback=fb, angle_level=k, spacing=spacing, tip=tip)
                    for tier in (own[p.birth[own] == i], own):
                        tier = tier[~self.used[tier]]
                        sel = _inside(er, p.x, p.y, tier)
                        before, nm = got, len(self.meta)
                        got += self._select_dense(sel, n - got, er, meta, spacing)
                        taken = got - before
                        if fb > 0:
                            isl.fallback += taken
                        if k > 0:
                            isl.angle_relaxed += taken
                        if tip:
                            isl.tip_points += taken
                        if self.tier_radii:
                            for md in self.meta[nm:]:
                                t = int(p.polish_tier[md["cand"]])
                                md["polish_tier"] = t
                                isl.polish_tier_points[t] += 1
                        if got >= n:
                            return got
        return got

    def _polish_lost(self, i: int, isl: Island, poly, shortfall: int) -> int:
        """不足 shortfall のうち研磨石の判定が原因の本数: unreachable の候補も使ってよいとして置いてみて（状態は戻す）、置けた数と不足の小さい方。"""
        p = self.pool
        if self.polish is None or shortfall <= 0 or not np.any((p.island == isl.id) & ~self.used & p.unreachable & (p.angle >= 0)):
            return 0
        used0, nc, nm = self.used.copy(), len(self.chosen), len(self.meta)
        counters = (isl.fallback, isl.angle_relaxed, isl.tip_points, list(isl.polish_tier_points))
        self.allow_unreachable = True
        try:
            got = self._place(i, isl, poly, shortfall)
        finally:
            self.allow_unreachable = False
            for m in self.meta[nm:]:
                self.cand_meta.pop(m["cand"], None)
            del self.chosen[nc:]
            del self.meta[nm:]
            self.used = used0
            self.tree = None
            isl.fallback, isl.angle_relaxed, isl.tip_points, isl.polish_tier_points = counters
        return min(got, shortfall)

    def _cover(self, i: int, isl: Island, poly) -> None:
        """被覆: 層 i で島 isl に現れた臨界角（設定値）より寝た下向き面の候補（研磨石が届かない凹部を除く）のうち、
        既に置いた点（全島）から coverage_radius_mm より遠いものが残らないように点を足す。本数ルールの後に行い、足した点も累積に数える。
        置く候補の選び方は _place と同じ入れ子（研磨の段 → 縁 0.5 / 0.25 / 0 → 臨界角）で緩め、各段階では届かない候補を最も多く
        R 以内に入れる候補（同数なら既置点から遠い方、さらに同じなら添字の小さい方）を 1 本ずつ選ぶ。間隔は _place と同じ（先端なら詰める）。"""
        R = self.cfg.coverage_radius_mm
        p = self.pool
        tgt = np.nonzero((p.island == isl.id) & (p.birth == i) & (p.angle == 0) & ~p.unreachable)[0]
        if R <= 0 or len(tgt) == 0:
            return
        T = p.xyz(tgt)
        unc = self._dist_to_chosen(tgt) > R
        if not unc.any():
            return
        spacing = self.cfg.spacing_for(isl.genuine, i - isl.birth)
        tip = spacing < self.cfg.min_spacing_mm
        margins = [(0, self.margin_levels[0]), (1, self.margin_levels[0] / 2), (2, 0.0)]
        ers: dict[int, object] = {}
        for pt in range(self.n_tiers):
            for fb, m in margins:
                if fb not in ers:
                    ers[fb] = poly.buffer(-m) if m > 0 else poly
                er = ers[fb]
                if er.is_empty:
                    continue
                for k in range(len(self.angle_levels)):
                    while unc.any():
                        own = np.nonzero((p.island == isl.id) & ~self.used & ~p.unreachable & (p.angle >= 0) & (p.angle <= k)
                                         & (p.polish_tier <= pt))[0]
                        own = _inside(er, p.x, p.y, own)
                        if len(own) == 0:
                            break
                        U = T[unc]
                        near, _ = cKDTree(U).query(p.xyz(own), k=1)
                        own = own[near <= R]
                        if len(own) == 0:
                            break
                        dc = self._dist_to_chosen(own)
                        ok = dc >= spacing
                        own, dc = own[ok], dc[ok]
                        if len(own) == 0:
                            break
                        cnt = np.array([len(h) for h in cKDTree(U).query_ball_point(p.xyz(own), R)])
                        j = int(np.lexsort((own, -dc, -cnt))[0])
                        kk = int(own[j])
                        nm = len(self.meta)
                        self._take(kk, dict(island=isl.id, layer=i, fallback=fb, angle_level=k, spacing=spacing, tip=tip, coverage=True))
                        isl.placed += 1
                        isl.coverage_points += 1
                        if fb > 0:
                            isl.fallback += 1
                        if k > 0:
                            isl.angle_relaxed += 1
                        if tip:
                            isl.tip_points += 1
                        if self.tier_radii:
                            t = int(p.polish_tier[kk])
                            self.meta[nm]["polish_tier"] = t
                            isl.polish_tier_points[t] += 1
                        idx = np.nonzero(unc)[0]
                        unc[idx] = np.linalg.norm(U - p.xyz(kk), axis=1) > R
                    if not unc.any():
                        return
        isl.coverage_uncovered += int(unc.sum())

    # ---------------------------------------------------------------- 本体
    def run(self) -> PartPlan:
        cfg, stack, p = self.cfg, self.stack, self.pool
        prev: list[tuple[Polygon, int]] = []
        prev_union = None
        for i, polys in enumerate(stack.layers):
            matched = self._match(i, polys, prev)
            live_ids = {isl.id for _, isl, _ in matched}
            # 終わった島
            for _, pid in prev:
                isl = self.islands[pid]
                if pid not in live_ids and isl.merged_into is None and isl.end is None:
                    isl.end = i - 1
            grown = [None if prev_union is None else (prev_union.buffer(d) if d > 0 else prev_union) for d in self.buffer_d]
            layer_req, layer_area = 0, 0.0
            for poly, isl, new in matched:
                area = float(poly.area) / 100.0
                age = i - isl.birth
                dens = cfg.density_for_age(age)
                req = int(math.ceil(dens * area * (1.0 + cfg.plan_margin_pct / 100.0) - 1e-9))
                if new:
                    req = max(req, int(cfg.min_points_per_island))
                elif not isl.genuine and area * 100.0 < cfg.split_min_area_mm2:
                    req = 0     # 分岐の子の小さなかけら（親の断面に乗っている）。仮（split_min_area_mm2）
                layer_req += req
                layer_area += area
                if req > isl.required_max:
                    isl.required_max, isl.required_max_layer = req, i
                if area > isl.area_max_cm2:
                    isl.area_max_cm2, isl.area_max_layer = area, i
                # 候補の割当（新しい下向き面。臨界角の段階ごと）
                zones = self._zones(poly, grown)
                self._assign_candidates(i, isl, zones)
                deficit = req - isl.placed
                if deficit > 0 and not np.any((p.island == isl.id) & ~self.used & ~p.unreachable):
                    # 使える候補が 1 つも無い（格子より小さい面、または残りが研磨石の届かない凹部だけ）: 新しい面の代表点を候補にする
                    # （代表点も研磨石の判定をし、凹部なら使わない）
                    for k, region in enumerate(zones):
                        if region is not None and not region.is_empty:
                            rp = region.representative_point()
                            self._mark_unreachable(self._append(rp.x, rp.y, stack.z_bottom(i), isl.id, i, k), isl)
                            break
                # 縁からの段階を更新
                own = np.nonzero((p.island == isl.id) & ~self.used)[0]
                for lv, m in enumerate(self.margin_levels):
                    er = poly.buffer(-m)
                    if er.is_empty:
                        break
                    inside = _inside(er, p.x, p.y, own)
                    p.level[inside] = np.maximum(p.level[inside], lv)
                # 不足分を置く
                if deficit > 0:
                    isl.placed += self._place(i, isl, poly, deficit)
                shortfall = req - isl.placed
                if shortfall > isl.shortfall_max:
                    isl.shortfall_max = shortfall
                if shortfall > 0 and self.polish is not None:
                    isl.polish_shortfall_max = max(isl.polish_shortfall_max, self._polish_lost(i, isl, poly, shortfall))
                self._cover(i, isl, poly)
                isl.trace.append([i, age, area, req, isl.placed])
            self.required_per_layer.append(layer_req)
            self.area_per_layer.append(layer_area)
            prev = [(poly, isl.id) for poly, isl, _ in matched]
            prev_union = unary_union(polys) if polys else None
        for _, pid in prev:
            isl = self.islands[pid]
            if isl.merged_into is None and isl.end is None:
                isl.end = len(stack.layers) - 1
        return self._result()

    def _result(self) -> PartPlan:
        pts = np.array(self.chosen, float).reshape(-1, 3)
        if self.mesh is not None and len(pts):
            pts = snap_to_surface(self.mesh, pts, self.lh)
        for m in self.meta:
            m["birth_layer"] = int(self.pool.birth[m["cand"]])
        return PartPlan(key="", z0=self.stack.z0, layer_height=self.lh, n_layers=len(self.stack.layers),
                        islands=sorted(self.islands.values(), key=lambda s: s.id), points=pts, meta=self.meta,
                        used=self.used.copy(), pool=self.pool, margin_levels=self.margin_levels,
                        angle_levels=self.angle_levels, required_per_layer=self.required_per_layer,
                        area_per_layer=self.area_per_layer, polish_radius_mm=self.polish.radius if self.polish is not None else 0.0,
                        polish_prefer_radii_mm=list(self.tier_radii), coverage_radius_mm=float(self.cfg.coverage_radius_mm))


def snap_to_surface(mesh, pts: np.ndarray, max_move: float) -> np.ndarray:
    """最近傍の表面に寄せる（移動量が max_move 以下のときだけ）。"""
    import trimesh.proximity as prox
    closest, dist, _ = prox.closest_point(mesh, pts)
    out = pts.copy()
    ok = dist <= max_move
    out[ok] = closest[ok]
    return out


def plan_support_points(stack: LayerStack, cfg: SupportCfg, margin_levels: list[float] | None = None,
                        mesh=None, key: str = "") -> PartPlan:
    """部品単体の層ごとの断面から、島を追跡してサポート点を置く。"""
    if margin_levels is None:
        margin_levels = [cfg.edge_margin_mm]
    plan = _Planner(stack, cfg, margin_levels, mesh).run()
    plan.key = key
    return plan


# ---------------------------------------------------------------- 立たなかった点の置き直し
def replace_failed(plan: PartPlan, points: np.ndarray, meta: list[dict], used: np.ndarray,
                   failed: list[int], min_level: int, cfg: SupportCfg,
                   mesh=None, max_layers_up: int = 20) -> tuple[np.ndarray, list[dict], np.ndarray, list[dict]]:
    """failed（points の添字）を同じ島（最終的な所属）の未使用候補に差し替える。**点は削除しない**（候補が尽きた点は元の位置のまま残し、
    `unplaceable` を付けて記録する。検査では立たない点として不足に数えられ、NG 理由に出る）。
    置き直し先は「縁からより内側（min_level 段階以上）」かつ「既に立っている点から spacing 以上」を優先し、候補が尽きたら次の順に緩める:
      (a) 縁からの距離の段階を下げる（… → 0。一度も内側に入らなかった候補も含む）、(b) 臨界角を緩和した面の候補も使う（並び順で寝た面を優先）、
      (c) 間隔を tip_min_spacing_mm に詰める、(d) 同じ島の少し上の層（最大 max_layers_up 層）の下向き面の候補に移す。
    2 回以上失敗した点は最初から 1 層以上上の候補（次に新しい面）を優先する。研磨石が届かない凹部の候補（pool.unreachable）は
    どの段階でも使わない。研磨の段は上の段階の外側: 段 0 の候補だけで全段階を試し、無ければ段 1 まで許して
    全段階を繰り返す（_place で研磨の段を外側にしたのと同じ。段なしなら 1 回だけで従来と同じ）。戻り値: 新しい points, meta, used, 置き直しの記録。"""
    p = plan.pool
    tiers_on = bool(plan.polish_prefer_radii_mm)
    n_tiers = len(plan.polish_prefer_radii_mm) + 1 if tiers_on else 1
    points = points.copy()
    meta = [dict(m) for m in meta]
    used = used.copy()
    log = []
    stood = np.ones(len(points), bool)
    stood[failed] = False
    for fi in failed:
        old = points[fi].copy()
        isl = final_island(meta[fi])
        own_spacing = float(meta[fi].get("spacing", cfg.min_spacing_mm))
        tip_spacing = min(cfg.tip_min_spacing_mm, own_spacing)
        old_birth = int(p.birth[meta[fi]["cand"]]) if 0 <= meta[fi].get("cand", -1) < len(p) else int(meta[fi].get("birth_layer", 0))
        fails = int(meta[fi].get("replaced", 0)) + 1
        others = points[stood]
        tree = cKDTree(others) if len(others) else None
        # 候補は同じ島のもので、失敗した点の面より最大 max_layers_up 層だけ上の面まで
        base = (p.island == isl) & ~used & (p.angle >= 0) & (p.birth <= old_birth + max_layers_up)
        polish_skip = int(np.sum(base & p.unreachable))     # 研磨石が届かない凹部の候補は置き直し先にしない
        base &= ~p.unreachable
        up = base & (p.birth > old_birth)
        # 段階: (段階の下限, 間隔, 候補のマスク, 名前)。2 回以上失敗した点は上の層を先に試す
        stages = []
        if fails >= 2:
            stages.append((-1, own_spacing, up, "上の層"))
        for lv in range(min_level, -1, -1):
            stages.append((lv, own_spacing, base, f"縁 {lv} 段階"))
        stages.append((-1, own_spacing, base, "縁 0・角の緩和"))
        stages.append((-1, tip_spacing, base, "間隔 0.6"))
        stages.append((-1, tip_spacing, up, "上の層・間隔 0.6"))
        chosen, how = None, None
        for pt in range(n_tiers):              # 研磨の段: 段 0 の候補だけで全段階を試し、無ければ段 1 まで許して繰り返す（段なしなら 1 回）
            for lv, spacing, mask, name in stages:
                cand = np.nonzero(mask & (p.level >= lv) & (p.polish_tier <= pt))[0]
                if len(cand) == 0:
                    continue
                xyz = p.xyz(cand)
                if tree is not None:
                    d, _ = tree.query(xyz, k=1)
                    cand, xyz = cand[d >= spacing], xyz[d >= spacing]
                dold = np.linalg.norm(xyz - old, axis=1)
                sel = dold >= spacing
                cand, dold = cand[sel], dold[sel]
                if len(cand) == 0:
                    continue
                # 上の層へ移すときは出現層が近い（次に新しい面）順、そうでなければ縁から遠い段階 → 寝た面 → 元の位置に近い順
                if name.startswith("上の層"):
                    order = np.lexsort((dold, p.angle[cand], -p.level[cand], p.birth[cand]))
                else:
                    order = np.lexsort((dold, p.angle[cand], -p.level[cand]))
                chosen, how = int(cand[order[0]]), name + (f"・研磨の段 {pt}" if pt > 0 else "")
                break
            if chosen is not None:
                break
        if chosen is None:
            meta[fi]["unplaceable"] = True
            meta[fi]["replaced"] = fails
            log.append(dict(index=int(fi), old=[round(float(v), 3) for v in old], new=None,
                            reason="同じ島に置き直せる候補がない（点は元の位置に残す）"
                                   + (f"。研磨石が届かない凹部の候補 {polish_skip} 個は除いた" if polish_skip else ""),
                            island=int(isl), polish_excluded=polish_skip))
            continue
        used[chosen] = True
        new_pt = p.xyz(chosen).reshape(1, 3)
        if mesh is not None:
            new_pt = snap_to_surface(mesh, new_pt, plan.layer_height)
        points[fi] = new_pt[0]
        meta[fi]["cand"] = chosen
        meta[fi]["replaced"] = fails
        meta[fi]["angle_level"] = int(p.angle[chosen])
        meta[fi]["birth_layer"] = int(p.birth[chosen])
        meta[fi].pop("unplaceable", None)
        if tiers_on:
            meta[fi]["polish_tier"] = int(p.polish_tier[chosen])
        stood[fi] = True
        log.append(dict(index=int(fi), old=[round(float(v), 3) for v in old], new=[round(float(v), 3) for v in points[fi]],
                        level=int(p.level[chosen]), angle_level=int(p.angle[chosen]), birth_layer=int(p.birth[chosen]),
                        layers_up=int(p.birth[chosen]) - old_birth, how=how, island=int(isl), polish_excluded=polish_skip,
                        **(dict(polish_tier=int(p.polish_tier[chosen])) if tiers_on else {})))
    return points, meta, used, log
