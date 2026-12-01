"""設定（config/rules.toml）と PrusaSlicer のプロファイル（printer.ini / print.ini）の読み込み。

rules.toml に無い項目は既定値で埋める。
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path


@dataclass
class CenterKeepout:
    """1 層目のベタ塗りに入れる切れ目（印刷領域の中央を横切る幅 cut_width_mm の帯）の上に、モデルもサポート（パッド含む）も
    置かないための帯。axis = "x" は帯が X 方向に走る（Y の中央）、"y" は Y 方向に走る（X の中央）。
    配置は中央 ± (cut_width_mm/2 + clearance_mm) を障害物として避け（clearance はサポート・パッドの張り出し分。仮）、
    検査は中央 ± cut_width_mm/2 の帯に全層の投影の画素が無いことを見る。"""
    enabled: bool = True
    axis: str = "x"
    cut_width_mm: float = 0.5
    clearance_mm: float = 3.0

    def __post_init__(self):
        if self.axis not in ("x", "y"):
            raise ValueError(f'placement.center_keepout.axis は "x" か "y": {self.axis}')
        if self.cut_width_mm <= 0 or self.clearance_mm < 0:
            raise ValueError("placement.center_keepout の cut_width_mm は正、clearance_mm は 0 以上")

    @property
    def half_cut_mm(self) -> float:
        return self.cut_width_mm / 2.0

    @property
    def half_keepout_mm(self) -> float:
        """配置で避ける帯の半幅（切れ目の半幅 ＋ 余裕）。"""
        return self.cut_width_mm / 2.0 + self.clearance_mm

    def center_mm(self, bed_w: float, bed_h: float) -> float:
        return bed_h / 2.0 if self.axis == "x" else bed_w / 2.0

    def coord_label(self) -> str:
        return "Y" if self.axis == "x" else "X"


@dataclass
class PlacementCfg:
    gap_mm: float = 1.0
    margin_mm: float = 5.0
    grid_mm: float = 1.0
    rotations_deg: list[float] = field(default_factory=lambda: [0.0])
    center_keepout: CenterKeepout = field(default_factory=CenterKeepout)
    max_exposure_pct: float = 40.0      # 層 1 以降の最大露光面積の上限（exposure_area_basis の面積に対する %）。0 で無効（従来の固定 gap）
    exposure_area_basis: str = "placeable"   # 分母: "placeable" = 余白と中央帯を除いた配置できる面積（既定）、"display" = 印刷領域全体
    exposure_tolerance_pct: float = 3.0      # 格子の個数を選ぶときの充填率の許容幅（目標 ± この値）。部品 1 種類のとき
    mode: str = "composite"             # "composite" = 部品 1 個にサポートを付けてスライスし層画像をコピー配置（既定）、"slice_plate" = プレート全体を PrusaSlicer に渡す（旧）
    layout: str = "auto"                # 配置の方式: "auto" = 1 種類で満杯（格子の N）なら grid、それ以外は cvt / "grid" / "cvt" / "rows"（= grid と同じ従来の方式）
    cvt_point_spacing_mm: float = 0.5   # cvt: 領域を表す点群の間隔（仮）
    cvt_max_iterations: int = 200       # cvt: 反復の上限（仮）
    cvt_tolerance_mm: float = 0.05      # cvt: 1 回の反復での移動量の最大がこれ未満で終了（仮）
    cvt_safety_mm: float = 0.05         # cvt: 画素格子への丸めの余裕。反復では gap_mm + この値を目標にし、領域もこの分縮める（仮）
    cvt_metric: str = "box"             # cvt: 点を割り当てる距離。"box" = 外形の外接箱までの距離、"radius" = 中心からの距離 − 等価半径 √(面積/π)（仮）
    cvt_balance_exposure: bool = True   # cvt: 位置が決まった後に部品を入れ替えて露光の偏り（重心のずれ・4 区画の比）を減らす
    cvt_balance_offset_step_mm: float = 0.1   # cvt: 入れ替えの目的関数で重心のずれを丸める単位。この単位で同じなら 4 区画の比で比べる（仮）
    cvt_balance_relax: bool = True      # cvt: 入れ替えた後に割り当てを固定して Lloyd 反復で整える（仮。厳密判定を通らなければ入れ替え直後のまま）
    cvt_balance_rounds: int = 5         # cvt: 入れ替え → 整える を繰り返す上限（仮）
    cvt_push_passes: int = 20           # cvt: 1 回の反復で重なりを押し戻す走査の上限（仮）
    cvt_settle_iterations: int = 30     # cvt: 収束せず厳密判定も通らないとき、Lloyd の歩幅を 1 → 0 へ減らしながら反復する回数（仮。0 で仕上げなし）
    cvt_settle_push_passes: int = 200   # cvt: 仕上げの最後に引き寄せなしで押し戻す走査の上限（仮）
    cvt_workers: int = 0                # cvt: 同時に計算するプレートの数の上限（0 = CPU の数）。結果は 1 枚ずつと同じ
    support_body_gap_mm: float = 0.75   # サポート（型の投影）と他のコピーの本体の最小距離。0 で無効。composite で型をスライスしてから配置に使う。
                                        # サポートどうしは触れてよい
    support_outline_below_mm: float = 0.75   # 仮: サポート込みの外形に入れる層。浮かせ高さ − この値 より上の層の投影（それより下の根元は他の本体に届かない）
    cvt_mix_types: bool = True          # 複数種類を均等に散らす: 初期格子で種類を交互に入れ、入れ替えの目的関数の主項に種類の偏りを置く
    cvt_mix_cells: list[int] = field(default_factory=lambda: [4, 2])   # 仮: 種類の偏りを測る升目（列 × 行）。升目ごとの種類の割合と全体の割合の差の RMS
    cvt_mix_step: float = 0.01          # 仮: 目的関数で種類の偏り（RMS）を丸める単位。この単位で同じなら種類ごとの重心のずれの最大 → 全体の重心のずれ → 4 区画の比で比べる
    cvt_mix_min_per_cell: int = 6       # 仮: 升目あたりの個数がこれを割るなら升目を粗くする（4×2 → 2×2 → 1×2 → 1×1。少数では割合の偏りが意味を持たない）
    contact_spread: bool = True         # 上面側から受ける力を均一に: 天面がいちばん高い部品（接触組）をプレート全体に散らす。
                                        # 部品の高さは変えない。cvt の入れ替えの目的関数の先頭に「接触の散らばり」（最大空白の半径）を置く。false なら評価だけ
    contact_tol_mm: float = 0.5         # 接触組 = 天面の高さが最大 − この値 以上の部品（0.5 mm 以内は同じく力を受けるとみなす）
    contact_spread_step_mm: float = 0.5     # 仮: 目的関数で接触の散らばり（最大空白の半径）を丸める単位。同じなら種類の偏り → … で比べる
    contact_point_spacing_mm: float = 2.0   # 仮: 接触の散らばりを測る点の間隔（配置できる領域をこの間隔の点で表し、各点から最寄りの接触部品の原点までの距離の最大）
    grid_nest: bool = True              # 仮: 部品 1 種類の格子で、外接矩形の間隔では入らない列数・行数を本物の外形（本体 gap_mm、サポートと他の本体
                                        # support_body_gap_mm）で判定して入れる（L 字や山形などが入れ子になる）。その軸は端を gap_mm + cvt_safety_mm にして余りを部品の間隔に配る。
                                        # 外接矩形の均等割りで入る格子は従来どおり。false で外接矩形だけ（従来）

    def __post_init__(self):
        if isinstance(self.center_keepout, dict):
            self.center_keepout = _fill(CenterKeepout, self.center_keepout)
        if self.max_exposure_pct < 0 or self.max_exposure_pct > 100:
            raise ValueError(f"placement.max_exposure_pct は 0〜100: {self.max_exposure_pct}")
        if self.exposure_tolerance_pct < 0:
            raise ValueError("placement.exposure_tolerance_pct は 0 以上")
        if self.mode not in ("composite", "slice_plate"):
            raise ValueError(f'placement.mode は "composite" か "slice_plate": {self.mode}')
        if self.layout not in ("auto", "grid", "cvt", "rows"):
            raise ValueError(f'placement.layout は "auto" / "grid" / "cvt" / "rows": {self.layout}')
        if self.cvt_balance_offset_step_mm <= 0 or self.cvt_balance_rounds < 1:
            raise ValueError("placement.cvt_balance_offset_step_mm は正の値、cvt_balance_rounds は 1 以上")
        if self.cvt_metric not in ("box", "radius"):
            raise ValueError(f'placement.cvt_metric は "box" か "radius": {self.cvt_metric}')
        if self.cvt_point_spacing_mm <= 0 or self.cvt_max_iterations < 1 or self.cvt_tolerance_mm <= 0 or self.cvt_safety_mm < 0 or self.cvt_push_passes < 1:
            raise ValueError("placement.cvt_*: point_spacing_mm > 0、max_iterations ≥ 1、tolerance_mm > 0、safety_mm ≥ 0、push_passes ≥ 1")
        if self.cvt_settle_iterations < 0 or self.cvt_settle_push_passes < 1:
            raise ValueError("placement.cvt_settle_iterations は 0 以上、cvt_settle_push_passes は 1 以上")
        if self.cvt_workers < 0:
            raise ValueError(f"placement.cvt_workers は 0（全部）以上: {self.cvt_workers}")
        if self.exposure_area_basis not in ("placeable", "display"):
            raise ValueError(f'placement.exposure_area_basis は "placeable" か "display": {self.exposure_area_basis}')
        if self.support_body_gap_mm < 0 or self.support_outline_below_mm < 0:
            raise ValueError("placement.support_body_gap_mm と support_outline_below_mm は 0 以上")
        self.cvt_mix_cells = [int(v) for v in self.cvt_mix_cells]
        if len(self.cvt_mix_cells) != 2 or min(self.cvt_mix_cells) < 1 or self.cvt_mix_step <= 0 or self.cvt_mix_min_per_cell < 1:
            raise ValueError("placement.cvt_mix_cells は [列, 行]（各 1 以上）、cvt_mix_step は正の値、cvt_mix_min_per_cell は 1 以上")
        if self.contact_tol_mm < 0 or self.contact_spread_step_mm <= 0 or self.contact_point_spacing_mm <= 0:
            raise ValueError("placement.contact_tol_mm は 0 以上、contact_spread_step_mm と contact_point_spacing_mm は正の値")

    def cvt_parallel_plates(self) -> int:
        """cvt を同時に計算するプレートの数の上限（cvt_workers、0 なら os.cpu_count()）。"""
        import os
        return self.cvt_workers or (os.cpu_count() or 1)

    def exposure_areas(self, bed_w: float, bed_h: float) -> dict:
        """露光率の分母。display = 印刷領域全体、placeable = 余白と中央帯（clearance 込み）を除いた配置できる面積、basis = 採用する方。"""
        display = bed_w * bed_h
        iw, ih = max(bed_w - 2 * self.margin_mm, 0.0), max(bed_h - 2 * self.margin_mm, 0.0)
        placeable = iw * ih
        k = self.center_keepout
        band = 0.0
        if k.enabled:
            band = 2 * k.half_keepout_mm * (iw if k.axis == "x" else ih)
            placeable = max(placeable - band, 0.0)
        basis = placeable if self.exposure_area_basis == "placeable" else display
        return dict(basis=self.exposure_area_basis, display_mm2=display, placeable_mm2=placeable, band_mm2=band,
                    margin_mm=self.margin_mm, basis_mm2=basis)


@dataclass
class Band:
    """密度帯。島の年齢（出現層からの層数、出現層 = 0）が max_age_layers 未満ならこの密度。max_age_layers = -1 は「それ以降すべて」。"""
    max_age_layers: int
    density_per_cm2: float


DEFAULT_BANDS = [Band(10, 120.0), Band(20, 100.0), Band(-1, 60.0)]   # 出現から 10 層は 120、20 層は 100、以降 60 本/cm²
OLD_SUPPORT_KEYS = {
    "density_near": "[[support.bands]] の density_per_cm2 に置き換える",
    "density_far": "[[support.bands]] の density_per_cm2 に置き換える（最後の帯は max_age_layers = -1）",
    "band_layers": "[[support.bands]] の max_age_layers に置き換える",
    "round_leftover": "廃止（必要本数は層ごとに切り上げるので端数の持ち越しは無い）。行を削除する",
}


@dataclass
class SupportCfg:
    bands: list[Band] = field(default_factory=lambda: list(DEFAULT_BANDS))
    edge_margin_mm: float = 0.5
    min_spacing_mm: float = 0.9
    tip_min_spacing_mm: float = 0.6     # 新しい島の先端（出現層から tip_layers 層）だけ点の最小間隔をこの値に詰める
    tip_layers: int = 10                # 先端とみなす層数（年齢 0〜tip_layers−1）。分岐の子（出現層を継承した島）には適用しない
    critical_angle_deg: float = 40.0
    relax_angles_deg: list[float] = field(default_factory=lambda: [0.0])
    candidate_pitch_mm: float = 0.25
    min_points_per_island: int = 2
    plan_margin_pct: float = 0.0        # 安全率。必要本数 × (1 + plan_margin_pct/100) を計画する（既定 0 = 挙動を変えない）
    split_min_area_mm2: float = 0.1     # 仮: 分岐で生まれた島（出現層を継承した子）は、その層の断面積がこれ未満なら必要本数を 0 にする
                                        # （断面が 2 つに分かれる瞬間に 1 層だけ残る小さなかけらが「必要 1 本」になり、置ける下向き面が無いので NG が確定してしまう。
                                        # 分岐の子は直下の層の親の断面に乗っている）。真に新しい島には適用しない（最低 min_points_per_island 本のまま）。0 で無効
    coverage_radius_mm: float = 2.0     # 被覆（R = 2.0 mm）: 臨界角より寝た新しい下向き面の候補のどれからも、この 3D 距離以内に
                                        # 点があるようにする（本数ルールで足りていても、届かない面には点を足す）。本数だけでは、分岐の子が下の点を引き継いで
                                        # 足りている間に現れた下向き面（後から分かれた枝の先など）に 1 本も付かないことがある。0 で無効
    polish_ball_radius_mm: float = 1.5  # バレル研磨の研磨石の半径。候補点 p の外向き法線 n の先に半径 R の球（中心 p + n·R）を置き、
                                        # 球が部品に食い込む（中心から部品表面までの距離 < R − polish_margin_mm）なら研磨石が届かない凹部なので点を置かない
                                        # （サポートの跡が削れずに残る）。置ける面が凹部しか無ければ不足として報告する（本数ルールは変えない）。0 で無効
    polish_margin_mm: float = 0.05      # 仮: 上の判定の余裕（数値誤差・メッシュの面の折れ）。平面・凸面は距離がちょうど R になるので通る
    polish_prefer_radii_mm: list[float] = field(default_factory=lambda: [10.0, 5.0, 3.5, 2.5])
                                        # 研磨石の当たりやすさの段（区切りも）: 大きい球が接する面から順に使う。
                                        # 段 0 = 先頭の半径の球が接する（平面・凸面）、段 k = k 番目は接するが k−1 番目は接しない、最後の段 = どれも接しない
                                        # （polish_ball_radius_mm は接する）。降順で、すべて polish_ball_radius_mm より大きい。空なら段なし（従来どおり）
    head_front_diameter_mm: float = 0.20    # PrusaSlicer の先端径（先端を細くして食い込みで径を稼ぐ。先端の球は tip_ball で部品側に付ける）
    head_penetration_mm: float = 0.462      # くびれ φ0.35 の計算値。球 φ0.6・中心が表面、先端径 0.20 のとき、球から顔を出す位置（表面から 0.244 mm）で
                                            # 円錐が φ0.35 になる食い込み。先端は球の中心より 0.16 mm 奥（部品の中）に埋まる
    head_width_mm: float = 2.0
    pillar_diameter_mm: float = 1.8
    base_diameter_mm: float = 4.0           # 柱の土台（プレートに立つ円錐）の径。PrusaSlicer の branchingsupport_base_diameter（既定 4）
    small_pillar_diameter_percent: float = 50.0   # 細い柱の径（柱径に対する %）。PrusaSlicer の branchingsupport_small_pillar_diameter_percent（既定 50 %）
    pillar_widening_factor: float = 0.5     # 枝が合流するとき太らせる係数。PrusaSlicer の branchingsupport_pillar_widening_factor（既定 0.5）。
                                            # 太い枝の半径は柱径の半分を下限・土台の半径を上限に、この係数 × 枝の重みで決まる。コマンドラインで渡す
    elevation_mm: float = 5.0
    tip_ball: bool = True                   # 先端の球: 各サポート点に球を部品の形状として付け足し、その最下点にサポートを生やす
    tip_ball_diameter_mm: float = 0.6       # 球の直径（Chitubox の接触球 0.6）
    tip_ball_depth_mm: float = 0.3          # 球の部品への食い込み（0.3 = 半径なら球の中心が部品表面）
    tip_ball_segments: int = 32             # 仮: 球の分割数（経度。緯度はその半分）
    tip_attach: str = "normal"              # サポート点の付け位置: "normal" = 球面上で元の面の法線の延長上（先端が元の面の法線方向に出る）、
                                            # "bottom" = 球の最下点（先端が真下に出る）
    # Erode の補正: 上のサポートの寸法は後処理の Erode が erode_base_px のときの値。--erode N で後処理の Erode を変えたら
    # for_erode(N) がサポートだけ径で (N − erode_base_px) × erode_grow_mm_per_px 太らせて、Erode 後のサポートの太さを変えない（モデルだけ縮む）
    erode_base_px: int = 1
    erode_grow_mm_per_px: float = 0.055     # Erode 1 回が丸い断面の径を削る平均（3x3 で片側 (2/π)(0.019 + 0.024) mm）。型の実測と一致
    erode_px: int | None = None             # for_erode で補正した後の Erode（設定ファイルには書かない。None = 補正なし = erode_base_px）

    def __post_init__(self):
        self.bands = [b if isinstance(b, Band) else Band(int(b["max_age_layers"]), float(b["density_per_cm2"])) for b in self.bands]
        validate_bands(self.bands)
        if self.tip_ball_diameter_mm <= 0:
            raise ValueError(f"support.tip_ball_diameter_mm は正の値: {self.tip_ball_diameter_mm}")
        if not (0 < self.tip_ball_depth_mm <= self.tip_ball_diameter_mm / 2):
            raise ValueError(f"support.tip_ball_depth_mm は 0 より大きく球の半径 {self.tip_ball_diameter_mm / 2:g} 以下: {self.tip_ball_depth_mm}")
        if self.tip_attach not in ("normal", "bottom"):
            raise ValueError(f'support.tip_attach は "normal" か "bottom": {self.tip_attach}')
        if self.tip_ball_segments < 8:
            raise ValueError(f"support.tip_ball_segments は 8 以上: {self.tip_ball_segments}")
        if self.head_penetration_mm < 0 or self.head_penetration_mm > self.head_width_mm:
            raise ValueError(f"support.head_penetration_mm は 0 以上 head_width_mm 以下（PrusaSlicer の制約）: {self.head_penetration_mm}")
        if self.tip_ball and self.head_penetration_mm > self.tip_ball_diameter_mm:
            raise ValueError(f"support.head_penetration_mm {self.head_penetration_mm} が球の直径 {self.tip_ball_diameter_mm:g} を超える"
                             "（先端が球を突き抜けて反対側に出る。部品の中に埋まる分は直径までにする）")
        if self.head_front_diameter_mm <= 0 or self.head_width_mm <= 0 or self.pillar_diameter_mm <= 0 or self.base_diameter_mm <= 0:
            raise ValueError("support の head_front_diameter_mm / head_width_mm / pillar_diameter_mm / base_diameter_mm は正の値: "
                             f"{self.head_front_diameter_mm} / {self.head_width_mm} / {self.pillar_diameter_mm} / {self.base_diameter_mm}")
        if self.pillar_widening_factor < 0:
            raise ValueError(f"support.pillar_widening_factor は 0 以上: {self.pillar_widening_factor}")
        if not (0 < self.small_pillar_diameter_percent <= 100):
            raise ValueError(f"support.small_pillar_diameter_percent は 0 より大きく 100 以下: {self.small_pillar_diameter_percent}")
        if self.erode_base_px < 0 or self.erode_grow_mm_per_px < 0:
            raise ValueError(f"support.erode_base_px / erode_grow_mm_per_px は 0 以上: {self.erode_base_px} / {self.erode_grow_mm_per_px}")
        if self.tip_min_spacing_mm <= 0:
            raise ValueError(f"support.tip_min_spacing_mm は正の値: {self.tip_min_spacing_mm}")
        if self.tip_layers < 0:
            raise ValueError(f"support.tip_layers は 0 以上: {self.tip_layers}")
        if self.plan_margin_pct < 0:
            raise ValueError(f"support.plan_margin_pct は 0 以上: {self.plan_margin_pct}")
        if self.split_min_area_mm2 < 0:
            raise ValueError(f"support.split_min_area_mm2 は 0 以上: {self.split_min_area_mm2}")
        if self.coverage_radius_mm != 0 and self.coverage_radius_mm < self.min_spacing_mm:
            raise ValueError(f"support.coverage_radius_mm は 0（無効）か min_spacing_mm {self.min_spacing_mm:g} 以上"
                             f"（届かない候補から min_spacing_mm 以上離れた点を選べなくなる）: {self.coverage_radius_mm}")
        if self.polish_ball_radius_mm < 0:
            raise ValueError(f"support.polish_ball_radius_mm は 0 以上（0 で無効）: {self.polish_ball_radius_mm}")
        if self.polish_margin_mm < 0:
            raise ValueError(f"support.polish_margin_mm は 0 以上: {self.polish_margin_mm}")
        if not isinstance(self.polish_prefer_radii_mm, (list, tuple)):
            raise ValueError(f"support.polish_prefer_radii_mm は半径 [mm] の配列（空なら段なし）: {self.polish_prefer_radii_mm}")
        self.polish_prefer_radii_mm = [float(r) for r in self.polish_prefer_radii_mm]
        radii = self.polish_prefer_radii_mm
        if any(b >= a for a, b in zip(radii, radii[1:])):
            raise ValueError(f"support.polish_prefer_radii_mm は大きい順（重複なし）: {radii}")
        if radii and radii[-1] <= max(self.polish_ball_radius_mm, self.polish_margin_mm):
            raise ValueError(f"support.polish_prefer_radii_mm はすべて polish_ball_radius_mm {self.polish_ball_radius_mm:g}"
                             f"（と polish_margin_mm {self.polish_margin_mm:g}）より大きい: {radii}")
        if self.critical_angle_deg < 0 or self.critical_angle_deg >= 90:
            raise ValueError(f"support.critical_angle_deg は 0 以上 90 未満: {self.critical_angle_deg}")
        for a in self.relax_angles_deg:
            if a < 0 or a >= 90:
                raise ValueError(f"support.relax_angles_deg は 0 以上 90 未満: {a}")

    @property
    def head_radius_mm(self) -> float:
        return self.head_front_diameter_mm / 2.0

    @property
    def polish_tier_count(self) -> int:
        """研磨石の当たりやすさの段の数（段 0〜len(polish_prefer_radii_mm)）。段なし（空）なら 0。"""
        return len(self.polish_prefer_radii_mm) + 1 if self.polish_prefer_radii_mm else 0

    @property
    def tip_ball_radius_mm(self) -> float:
        return self.tip_ball_diameter_mm / 2.0

    @property
    def erode_grow_mm(self) -> float:
        """for_erode で太らせた径 [mm]（補正なしなら 0）。"""
        return 0.0 if self.erode_px is None else (self.erode_px - self.erode_base_px) * self.erode_grow_mm_per_px

    def for_erode(self, erode_px: int) -> SupportCfg:
        """後処理の Erode を erode_px にするときのサポートの寸法。
        径の増分 g = (erode_px − erode_base_px) × erode_grow_mm_per_px。先端の球・先端の小球・柱の大球の半径を同じ g/2 ずつ増やし、
        それぞれの中心は据え置く（球の食い込み +g/2、先端の食い込み +g（球なしなら +g/2）、先端長 −g）。こうすると先端まわりは元の形を
        全方向に g/2 広げた形と同じになる。土台は径 +g、細い柱も径 +g（柱径に対する % を計算し直す）。erode_px = erode_base_px なら値は変わらない。"""
        if self.erode_px is not None:
            raise ValueError(f"support は既に Erode {self.erode_px} px 用に補正してある（for_erode は 1 回だけ）")
        if erode_px < 0:
            raise ValueError(f"Erode は 0 以上: {erode_px}")
        g = (erode_px - self.erode_base_px) * self.erode_grow_mm_per_px
        r6 = lambda v: round(v, 6)
        small = self.pillar_diameter_mm * self.small_pillar_diameter_percent / 100 + g
        return replace(self, erode_px=int(erode_px),
                       tip_ball_diameter_mm=r6(self.tip_ball_diameter_mm + g), tip_ball_depth_mm=r6(self.tip_ball_depth_mm + g / 2),
                       head_front_diameter_mm=r6(self.head_front_diameter_mm + g),
                       head_penetration_mm=r6(self.head_penetration_mm + (g if self.tip_ball else g / 2)),
                       head_width_mm=r6(self.head_width_mm - g), pillar_diameter_mm=r6(self.pillar_diameter_mm + g),
                       base_diameter_mm=r6(self.base_diameter_mm + g),
                       small_pillar_diameter_percent=round(small / (self.pillar_diameter_mm + g) * 100, 3))

    def spacing_for(self, genuine_new_island: bool, age: int) -> float:
        """層で点を置くときの最小間隔。真に新しい島（分岐の子ではない）の先端（年齢 < tip_layers）だけ tip_min_spacing_mm
        （min_spacing_mm より大きければ min_spacing_mm）。"""
        if genuine_new_island and age < self.tip_layers:
            return min(self.tip_min_spacing_mm, self.min_spacing_mm)
        return self.min_spacing_mm

    def density_for_age(self, age: int) -> float:
        """年齢 age（出現層 = 0）の密度 [本/cm²]。最初に age < max_age_layers となる帯（-1 は無条件）。"""
        return density_for_age(self.bands, age)

    @property
    def angle_levels_deg(self) -> list[float]:
        """点を置く面の判定に使う臨界角の列。先頭が設定値、以降は緩和した値（単調減少、最後は必ず 0°）。"""
        levels = [self.critical_angle_deg]
        for a in self.relax_angles_deg:
            if a < levels[-1]:
                levels.append(a)
        if levels[-1] > 0:
            levels.append(0.0)
        return levels

    def bands_label(self) -> str:
        parts = []
        for b in self.bands:
            if b.max_age_layers < 0:
                parts.append(f"以降 {b.density_per_cm2:g}")
            else:
                parts.append(f"{b.max_age_layers} 層まで {b.density_per_cm2:g}")
        return "出現から " + "、".join(parts) + " 本/cm²"


def validate_bands(bands: list[Band]) -> None:
    if not bands:
        raise ValueError("support.bands が空。少なくとも 1 帯（max_age_layers = -1）が要る")
    if bands[-1].max_age_layers != -1:
        raise ValueError("support.bands の最後の帯は max_age_layers = -1（それ以降すべて）にする")
    prev = 0
    for k, b in enumerate(bands):
        if b.density_per_cm2 <= 0:
            raise ValueError(f"support.bands[{k}].density_per_cm2 は正の値: {b.density_per_cm2}")
        if k < len(bands) - 1:
            if b.max_age_layers <= prev:
                raise ValueError(f"support.bands[{k}].max_age_layers は正で前の帯より大きい値: {b.max_age_layers}")
            prev = b.max_age_layers


def density_for_age(bands: list[Band], age: int) -> float:
    for b in bands:
        if b.max_age_layers < 0 or age < b.max_age_layers:
            return b.density_per_cm2
    return bands[-1].density_per_cm2


@dataclass
class SlicerCfg:
    printer_ini: str = "config/printer.ini"
    print_ini: str = "config/print.ini"
    prusa_slicer: str = ""
    threads: int = 0


@dataclass
class VerifyCfg:
    tolerance_pct: float = 10.0
    match_radius_mm: float = 0.6
    match_dz_mm: float = 1.0
    max_retries: int = 5                # 立たなかった点を置き直して再スライスする最大回数（2 → 5）
    retry_margin_step_mm: float = 0.25
    retry_max_layers_up: int = 20       # 置き直し先が尽きたとき、同じ島の最大この層数だけ上の下向き面に移す（仮: 20 層 = 1 mm）
    foot_layers: int = 10               # 足の検査: 層 0〜この層数−1 にサポート画素がある木を「足がある」とみなす（仮: 10 層 = 0.5 mm）
    raft_layers: int = 10               # ラフト層（層 0〜この層数−1）。後処理の [first_layer_fill] のラフト層数（layers、または thickness_mm / 層厚）と一致させる。中央帯の判定と露光の実測から除く
    min_contact_px: int = 3
    min_tree_px: int = 50               # 仮: サポート投影の連結成分を木と数える最小画素数。先端の球との和集合と元の部品の三角形分割の違いで出る 1 画素の差分を除く
    floating_min_mm3: float = 0.05      # 仮: 地面の検査で、層 0 に届かないサポートの塊のうちこの体積 [mm³] 未満は数えない（差分のかけら）
    continuity_mm: float = 0.15
    merge_mm: float = 0.5
    merge_dz_mm: float = 0.5
    decode_threads: int = 4


@dataclass
class CompositeCfg:
    """型の層画像の読み込みと合成（composite.py）。1 層は 11520×5120 = 59 MB なので、同時に持つ全層画像の枚数（= ワーカー数）で
    ピークメモリが決まる。"""
    workers: int = 4                    # 仮: PNG の展開・合成のスレッド数。全層画像を同時に持つ枚数の上限（4 → 数百 MB）

    def __post_init__(self):
        if self.workers < 1:
            raise ValueError(f"composite.workers は 1 以上: {self.workers}")


@dataclass
class Rules:
    placement: PlacementCfg = field(default_factory=PlacementCfg)
    support: SupportCfg = field(default_factory=SupportCfg)
    slicer: SlicerCfg = field(default_factory=SlicerCfg)
    verify: VerifyCfg = field(default_factory=VerifyCfg)
    composite: CompositeCfg = field(default_factory=CompositeCfg)
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _fill(cls, data: dict | None):
    data = dict(data or {})
    known = {f for f in cls.__dataclass_fields__}
    if cls is SupportCfg:
        old = [k for k in data if k in OLD_SUPPORT_KEYS]
        if old:
            raise ValueError("rules.toml [support]: 旧形式の項目 " + "、".join(f"{k}（{OLD_SUPPORT_KEYS[k]}）" for k in old)
                             + "。本数ルールの密度帯は [[support.bands]] で書く。config/rules.toml を参照")
    unknown = set(data) - known
    if cls is SupportCfg and "erode_px" in data:
        unknown.add("erode_px")         # 補正後の値を持つ内部の項目。Erode は --erode で渡す
    if unknown:
        raise ValueError(f"{cls.__name__}: 不明な設定項目 {sorted(unknown)}")
    if cls is SupportCfg and "bands" in data:
        bands = data["bands"]
        if not isinstance(bands, list):
            raise ValueError("support.bands は [[support.bands]] の配列")
        out = []
        for k, b in enumerate(bands):
            if not isinstance(b, dict) or set(b) != {"max_age_layers", "density_per_cm2"}:
                raise ValueError(f"support.bands[{k}] は max_age_layers と density_per_cm2 の 2 項目: {b}")
            out.append(Band(int(b["max_age_layers"]), float(b["density_per_cm2"])))
        data["bands"] = out
    return cls(**data)


def load_rules(path: str | os.PathLike | None) -> Rules:
    """TOML を読む。path が None なら既定値。"""
    if path is None:
        return Rules()
    p = Path(path)
    with open(p, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - {"placement", "support", "slicer", "verify", "composite"}
    if unknown:
        raise ValueError(f"rules.toml: 不明な節 {sorted(unknown)}")
    rules = Rules(
        placement=_fill(PlacementCfg, raw.get("placement")),
        support=_fill(SupportCfg, raw.get("support")),
        slicer=_fill(SlicerCfg, raw.get("slicer")),
        verify=_fill(VerifyCfg, raw.get("verify")),
        composite=_fill(CompositeCfg, raw.get("composite")),
        source=str(p),
    )
    rules.slicer.printer_ini = resolve_path(rules.slicer.printer_ini, p.parent)
    rules.slicer.print_ini = resolve_path(rules.slicer.print_ini, p.parent)
    return rules


def resolve_path(path: str, base: Path) -> str:
    """相対パスは現在ディレクトリ → 設定ファイルの置き場所 → その親 の順で探す。"""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return str(p)
    for b in (base, base.parent):
        cand = b / p
        if cand.exists():
            return str(cand)
    return str(p)


def read_ini(path: str | os.PathLike) -> dict[str, str]:
    """PrusaSlicer の ini（key = value、# はコメント）を辞書にする。"""
    cfg: dict[str, str] = {}
    with open(path, encoding="utf8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


@dataclass
class Display:
    """printer.ini の表示系。画素は縦横別（Saturn 4 は 19×24 µm で非正方形）。"""
    width_mm: float
    height_mm: float
    pixels_x: int
    pixels_y: int
    mirror_x: bool
    mirror_y: bool

    @property
    def px_x_mm(self) -> float:
        return self.width_mm / self.pixels_x

    @property
    def px_y_mm(self) -> float:
        return self.height_mm / self.pixels_y

    @classmethod
    def from_ini(cls, cfg: dict[str, str]) -> "Display":
        return cls(
            width_mm=float(cfg["display_width"]),
            height_mm=float(cfg["display_height"]),
            pixels_x=int(cfg["display_pixels_x"]),
            pixels_y=int(cfg["display_pixels_y"]),
            mirror_x=cfg.get("display_mirror_x", "0") == "1",
            mirror_y=cfg.get("display_mirror_y", "0") == "1",
        )
