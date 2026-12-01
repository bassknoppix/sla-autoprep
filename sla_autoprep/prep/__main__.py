"""STL 群 → 配置 → サポート点 → PrusaSlicer（Branching、パッド無し）→ 検査。

  python -m sla_autoprep.prep --config config/rules.toml --out out/job a.stl b.stl:3 ... [--erode N]
  （--erode N: 後処理の Erode を N px にするとき、サポートだけ太らせて打ち消す）

既定（placement.mode = "composite"）: 部品の種類ごとに 1 個だけをベッド中央に置いた 3MF をスライスし、本数の検査と
置き直しはその 1 個（型）に対して行う。合格した型の層画像を配置位置へ画素単位で平行移動して OR し、プレートの SL1 を自前で書く。
プレートでは露光率・中央帯・間隔・余白・空の層・足を合成画像で検査する（本数は型で済んでいるので再実施しない）。
旧方式（placement.mode = "slice_plate"）: プレート全体の 3MF を PrusaSlicer に渡す。

出力（プレートごと、k = 1, 2, …）:
  out/job_pk.3mf            配置とサポート点を書いた 3MF（slice_plate のとき。composite では配置の記録用）
  out/job_pk_plan.json      計画（配置、部品ごとの島と本数）
  out/job_pk.sl1            サポートありのスライス（Branching。composite では合成）
  out/job_pk_bodies.sl1     サポート・パッドなしのスライス（検査用）
  out/job_pk_report.json / .md   検査レポート
  out/job_tpl_<部品>.3mf / .sl1 / _bodies.sl1 / _tryN.3mf / _report.json   型（composite のとき）
  out/job_summary.json      全プレートのまとめ
  out/<部品>_pool.npz        部品ごとのサポート点候補（置き直しに使う）
終了コード: 全プレート OK なら 0、NG があれば 1。
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from dataclasses import replace

import numpy as np
from shapely import affinity

from . import __version__
from .composite import check_copy_clearance, compose_plate, read_template, template_outline
from .config import Display, Rules, load_rules, read_ini
from .geometry import footprint, load_part, slice_layers
from .islands import plan_support_points, replace_failed
from .placement import PartSpec, keepout_band, place_all, plate_metrics
from .report import contact_line, now, support_shape_line, write_json, write_markdown
from .slicer import slice_bodies, slice_with_supports, slicer_version
from .threemf import ObjectEntry, write_3mf
from .tipball import add_tip_balls
from .verify import ObjectInfo, measure, verify


def parse_specs(specs: list[str]) -> list[tuple[str, int]]:
    out = []
    for s in specs:
        path, _, cnt = s.rpartition(":")
        if not path or not cnt.isdigit():
            path, cnt = s, "1"
        if not os.path.exists(path):
            sys.exit(f"STL が見つからない: {path}")
        out.append((path, int(cnt)))
    return out


def _shape_dict(sup) -> dict:
    """サポートの寸法と Erode の補正（レポート用）。"""
    return dict(erode_px=sup.erode_px if sup.erode_px is not None else sup.erode_base_px, erode_base_px=sup.erode_base_px,
                grow_mm=round(sup.erode_grow_mm, 6), tip_ball=sup.tip_ball, tip_ball_diameter_mm=sup.tip_ball_diameter_mm,
                tip_ball_depth_mm=sup.tip_ball_depth_mm, head_front_diameter_mm=sup.head_front_diameter_mm,
                head_penetration_mm=sup.head_penetration_mm, head_width_mm=sup.head_width_mm, pillar_diameter_mm=sup.pillar_diameter_mm,
                base_diameter_mm=sup.base_diameter_mm, small_pillar_diameter_percent=sup.small_pillar_diameter_percent,
                pillar_widening_factor=sup.pillar_widening_factor)


def _rule_dicts(rules: Rules, display: Display, keepout_bounds) -> tuple[dict, dict]:
    sup, pl = rules.support, rules.placement
    support_rule = dict(bands=[dict(max_age_layers=b.max_age_layers, density_per_cm2=b.density_per_cm2) for b in sup.bands],
                        label=sup.bands_label(), edge_margin_mm=sup.edge_margin_mm,
                        min_spacing_mm=sup.min_spacing_mm, tip_min_spacing_mm=sup.tip_min_spacing_mm,
                        tip_layers=sup.tip_layers, min_points_per_island=sup.min_points_per_island,
                        critical_angle_deg=sup.critical_angle_deg, relax_angles_deg=list(sup.relax_angles_deg),
                        polish_ball_radius_mm=sup.polish_ball_radius_mm, polish_margin_mm=sup.polish_margin_mm,
                        polish_prefer_radii_mm=list(sup.polish_prefer_radii_mm), coverage_radius_mm=sup.coverage_radius_mm,
                        tip_ball=dict(enabled=sup.tip_ball, diameter_mm=sup.tip_ball_diameter_mm, depth_mm=sup.tip_ball_depth_mm,
                                      segments=sup.tip_ball_segments, attach=sup.tip_attach, head_front_diameter_mm=sup.head_front_diameter_mm,
                                      head_penetration_mm=sup.head_penetration_mm),
                        shape=_shape_dict(sup))
    placement_rule = dict(gap_mm=pl.gap_mm, margin_mm=pl.margin_mm, mode=pl.mode,
                          support_body_gap_mm=pl.support_body_gap_mm, support_outline_below_mm=pl.support_outline_below_mm,
                          cvt_mix_types=pl.cvt_mix_types, cvt_mix_cells=list(pl.cvt_mix_cells),
                          contact_spread=pl.contact_spread, contact_tol_mm=pl.contact_tol_mm, contact_spread_step_mm=pl.contact_spread_step_mm,
                          contact_point_spacing_mm=pl.contact_point_spacing_mm,
                          max_exposure_pct=pl.max_exposure_pct, exposure_tolerance_pct=pl.exposure_tolerance_pct,
                          exposure_areas=pl.exposure_areas(display.width_mm, display.height_mm),
                          center_keepout=dict(enabled=pl.center_keepout.enabled, axis=pl.center_keepout.axis,
                                              cut_width_mm=pl.center_keepout.cut_width_mm, clearance_mm=pl.center_keepout.clearance_mm,
                                              center_mm=pl.center_keepout.center_mm(display.width_mm, display.height_mm),
                                              keepout_bounds=list(keepout_bounds) if keepout_bounds is not None else None))
    return support_rule, placement_rule


def _measurement_dict(m) -> dict:
    return dict(layers_with=m.layers_with, layers_bodies=m.layers_bodies, layer_height=m.layer_height,
                elevation_measured_mm=m.elevation_measured_mm, contacts=len(m.contacts), merged_contacts=m.merged_contacts,
                contact_points=m.contacts.round(3).tolist(), empty_layers=m.empty_layers,
                first_layer_empty=m.first_layer_empty, body_components=m.body_components,
                min_body_gap_mm=m.min_body_gap_mm, min_margin_mm=m.min_margin_mm,
                min_gap_with_supports_mm=m.min_gap_with_supports_mm, settings=m.settings, seconds=m.seconds,
                keepout=m.keepout, keepout_pixels=m.keepout_pixels, keepout_min_distance_mm=m.keepout_min_distance_mm,
                keepout_raft_pixels=m.keepout_raft_pixels, keepout_raft_min_distance_mm=m.keepout_raft_min_distance_mm,
                keepout_first_layer=m.keepout_first_layer, raft_layers=m.raft_layers,
                exposure_model_max_mm2=m.exposure_model_max_mm2, exposure_model_max_layer=m.exposure_model_max_layer,
                exposure_model_max_pct=m.exposure_model_max_pct, exposure_basis_mm2=m.exposure_basis_mm2,
                exposure_max_mm2=m.exposure_max_mm2, exposure_max_layer=m.exposure_max_layer, exposure_max_pct=m.exposure_max_pct,
                support_overhang_mm=m.support_overhang_mm,
                feet=dict(foot_layers=m.feet["foot_layers"], trees=m.feet["trees"], trees_with_foot=m.feet["trees_with_foot"]) if m.feet else None,
                grounding_checked=m.grounding_checked, floating=m.floating)


def _verification_dict(result, objs) -> dict:
    stuck = {o["name"]: sum(1 for md in o["meta"] if md.get("unplaceable")) for o in objs}
    return dict(measurement=_measurement_dict(result.measurement), objects=result.objects, failed_points=result.failed_points,
                unmatched_contacts=result.unmatched_contacts,
                planned_total=sum(len(o["points"]) for o in objs), stood_total=sum(o["stood"] for o in result.objects),
                settings_ok=result.settings_ok, settings_diff=result.settings_diff,
                unplaceable_points={k: v for k, v in stuck.items() if v})


def slice_and_verify(objs: list[dict], parts: dict, base_path: str, name: str, rules: Rules, display: Display, lh: float,
                     footprints: dict, bodies_sl1: str | None = None, count_points: bool = True,
                     template: bool = False) -> tuple[dict, object | None, list[dict]]:
    """objs（物体の点つき）を 3MF に書き、サポートあり／なしをスライスして検査し、立たなかった点を置き直して再試行する。
    戻り値: (attempts の記録と verification を入れた辞書, 最後の VerifyResult, objs)。"""
    sup, ver = rules.support, rules.verify
    tip = sup.tip_ball
    sup_eff = sup                      # PrusaSlicer に渡す設定（先端の球があれば浮かせ高さを突き出し分だけ減らす）
    tip_info = None

    def write_plate(path):
        """3MF を書く。先端の球（tip_ball）があれば「部品 ∪ 全球」のメッシュと各球の最下点を書き、外接箱の中心のずれを build item で補正する。"""
        nonlocal sup_eff, tip_info
        if not tip:
            write_3mf(path, [ObjectEntry(name=o["name"], mesh=o["mesh"], x=o["x"], y=o["y"], rot_deg=o["rot"],
                                         points=o["points"]) for o in objs], sup.head_radius_mm)
            return
        t_b = time.monotonic()
        entries, infos = [], []
        for o in objs:
            tb = add_tip_balls(o["mesh"], o["points"], sup)
            ox, oy = tb.item_offset(o["rot"])
            entries.append(ObjectEntry(name=o["name"], mesh=tb.mesh, x=o["x"] + ox, y=o["y"] + oy, rot_deg=o["rot"], points=tb.points_for_slicer))
            infos.append(tb)
        prot = {round(tb.protrusion_mm, 6) for tb in infos}
        if len(prot) > 1:
            raise ValueError(f"{name}: 先端の球の突き出しが物体ごとに違う {sorted(prot)}（浮かせ高さは 1 つしか渡せない。composite で部品ごとに型を作る）")
        protrusion = infos[0].protrusion_mm if infos else 0.0
        # 突き出し分を引き、層の境界から外す LAYER_EPS_MM を足す（tipball.py 参照。部品の最下面は 5.0005）
        sup_eff = replace(sup, elevation_mm=infos[0].elevation_for_slicer(sup.elevation_mm) if infos else sup.elevation_mm)
        tip_info = dict(enabled=True, attach=sup.tip_attach, diameter_mm=sup.tip_ball_diameter_mm, depth_mm=sup.tip_ball_depth_mm,
                        balls=int(sum(len(tb.bottoms) for tb in infos)),
                        protrusion_mm=round(protrusion, 4), elevation_for_slicer_mm=round(sup_eff.elevation_mm, 4),
                        bbox_shift_mm=[round(float(v), 4) for v in infos[0].shift] if infos else None,
                        union_faces=int(sum(tb.faces for tb in infos)), seconds=round(time.monotonic() - t_b, 1))
        write_3mf(path, entries, sup.head_radius_mm)

    write_plate(base_path + ".3mf")
    if tip:
        print(f"[tipball] {name}: 球 {tip_info['balls']} 個（φ{sup.tip_ball_diameter_mm:g}、食い込み {sup.tip_ball_depth_mm:g}）を部品に付け足し、"
              f"面 {tip_info['union_faces']}、突き出し {tip_info['protrusion_mm']:.3f} mm → PrusaSlicer の浮かせ高さ {sup_eff.elevation_mm:.3f} mm、"
              f"先端径 {sup.head_front_diameter_mm:g}、付け位置 {sup.tip_attach}、{tip_info['seconds']} 秒")
        # 検査用のサポートなしスライスは元の部品だけ（球なし）
        write_3mf(base_path + "_bodies.3mf", [ObjectEntry(name=o["name"], mesh=o["mesh"], x=o["x"], y=o["y"], rot_deg=o["rot"]) for o in objs],
                  sup.head_radius_mm)
    rep = dict(attempts=[], verification=None, ok=None, reasons=[], warnings=[], timing={}, tip_ball=tip_info)
    bodies = slice_bodies(base_path + ("_bodies.3mf" if tip else ".3mf"), bodies_sl1 or base_path + "_bodies.sl1", rules.slicer, sup, lh)
    print(f"[slice] {name} サポートなし {bodies.seconds:.0f} 秒")
    rep["timing"]["bodies_slice_seconds"] = bodies.seconds
    result = None
    for attempt in range(1, ver.max_retries + 2):
        att = dict(attempt=attempt)
        r = slice_with_supports(base_path + ".3mf", base_path + ".sl1", rules.slicer, sup_eff)
        att["slice_seconds"] = r.seconds
        print(f"[slice] {name} サポートあり（試行 {attempt}）{r.seconds:.0f} 秒")
        t2 = time.time()
        meas = measure(base_path + ".sl1", bodies.output, display, ver.min_contact_px, ver.decode_threads,
                       ver.continuity_mm, ver.merge_mm, ver.merge_dz_mm, keepout=rules.placement.center_keepout,
                       foot_layers=ver.foot_layers, raft_layers=ver.raft_layers,
                       exposure_basis_mm2=rules.placement.exposure_areas(display.width_mm, display.height_mm)["basis_mm2"], min_tree_px=ver.min_tree_px,
                       floating_min_mm3=ver.floating_min_mm3)
        infos = [ObjectInfo(name=o["name"], part=o["part"], x=o["x"], y=o["y"], rot_deg=o["rot"], minz=o["minz"],
                            points=o["points"], meta=o["meta"], islands=parts[o["key"]]["summary"]["island_table"],
                            bands=sup.bands, footprint=footprints.get(o["name"])) for o in objs]
        result = verify(meas, infos, rules, display, count_points=count_points, template=template,
                        slicer_elevation_mm=sup_eff.elevation_mm if tip else None)
        att["verify_seconds"] = time.time() - t2
        att["ok"] = result.ok
        n_failed = sum(len(v) for v in result.failed_points.values())
        att["failed_points"] = n_failed
        print(f"[verify] {name} 試行 {attempt}: {'OK' if result.ok else 'NG'}、接触 {len(meas.contacts)}、立たなかった点 {n_failed}、"
              f"本体間隔 {meas.min_body_gap_mm:.2f} mm、余白 {meas.min_margin_mm:.2f} mm、中央帯まで {meas.keepout_min_distance_mm:.2f} mm"
              f"（ラフトより上の帯内 {meas.keepout_pixels} px、ラフト層の足 {meas.keepout_raft_pixels} px）、"
              f"最大露光 モデルのみ {meas.exposure_model_max_pct:.1f} %（層 {meas.exposure_model_max_layer}）/ サポート込み {meas.exposure_max_pct:.1f} %（層 {meas.exposure_max_layer}）、"
              f"張り出し {meas.support_overhang_mm:.2f} mm、木 {meas.feet['trees'] if meas.feet else '-'}（足あり {meas.feet['trees_with_foot'] if meas.feet else '-'}）、"
              f"空の層 {len(meas.empty_layers)}、層 0 に届かない塊 {len(meas.floating) if meas.grounding_checked else '-'}、{att['verify_seconds']:.0f} 秒")
        for s in result.reasons:
            print("   NG:", s)
        if n_failed == 0 or attempt > ver.max_retries or not result.fixable_by_retry:
            if not result.fixable_by_retry and n_failed:
                print(f"[retry] {name}: 置き直しでは直らない NG（露光・中央帯・間隔など）があるので再試行しない")
            rep["attempts"].append(att)
            break
        os.replace(base_path + ".3mf", f"{base_path}_try{attempt}.3mf")
        replaced = stuck = 0
        logs = {}
        for o in objs:
            failed = result.failed_points.get(o["name"], [])
            if not failed:
                continue
            P = parts[o["key"]]
            o["points"], o["meta"], o["used"], log = replace_failed(P["plan"], o["points"], o["meta"], o["used"],
                                                                    failed, attempt, sup, mesh=o["mesh"],
                                                                    max_layers_up=ver.retry_max_layers_up)
            logs[o["name"]] = log
            replaced += sum(1 for l in log if l.get("new") is not None)
            stuck += sum(1 for l in log if l.get("new") is None)
        att["replaced"], att["dropped"], att["unplaceable"], att["replacements"] = replaced, 0, stuck, logs
        rep["attempts"].append(att)
        print(f"[retry] {name}: {replaced} 点を置き直し（縁から内側 → 角の緩和 → 間隔 0.6 → 上の層）、{stuck} 点は置き直せず元の位置のまま")
        write_plate(base_path + ".3mf")
    if result is not None:
        rep["verification"] = _verification_dict(result, objs)
        rep["ok"], rep["reasons"], rep["warnings"] = result.ok, list(result.reasons), list(result.warnings)
        rep["tip_ball"] = tip_info
        stuck = rep["verification"]["unplaceable_points"]
        if stuck:
            rep["warnings"].append("置き直せない点（候補が尽きた。元の位置のまま）: " + "、".join(f"{k} {v} 本" for k, v in stuck.items()))
    return rep, result, objs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl", nargs="+", help="file.stl または file.stl:個数")
    ap.add_argument("--config", default="config/rules.toml")
    ap.add_argument("--out", required=True, help="出力のベース名（拡張子なし）")
    ap.add_argument("--no-slice", action="store_true", help="3MF と計画だけ作る（PrusaSlicer を呼ばない）")
    ap.add_argument("--no-verify", action="store_true", help="（slice_plate のみ）スライスはするが検査しない")
    ap.add_argument("--erode", type=int, default=None, metavar="N",
                    help="後処理の Erode [px]。サポートだけ径を (N − support.erode_base_px) × support.erode_grow_mm_per_px 太らせて打ち消す"
                         "（既定: 補正しない = erode_base_px 用の寸法のまま）")
    a = ap.parse_args(argv)

    t_start = time.time()
    rules = load_rules(a.config)
    if a.erode is not None:
        try:
            rules.support = rules.support.for_erode(a.erode)
        except ValueError as e:
            sys.exit(f"--erode {a.erode}: {e}")
    print("[support] " + support_shape_line(_shape_dict(rules.support)))
    printer = read_ini(rules.slicer.printer_ini)
    print_cfg = read_ini(rules.slicer.print_ini)
    display = Display.from_ini(printer)
    lh = float(print_cfg["layer_height"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out_dir = os.path.dirname(a.out) or "."
    job = os.path.basename(a.out)
    sup, ver, pl = rules.support, rules.verify, rules.placement
    margin_levels = [sup.edge_margin_mm + k * ver.retry_margin_step_mm for k in range(ver.max_retries + 1)]
    composite = pl.mode == "composite"
    if sup.tip_ball and not composite:
        sys.exit('先端の球（[support] tip_ball = true）は placement.mode = "composite" でだけ使える（slice_plate では部品ごとに違う浮かせ高さの補正を '
                 '1 枚の 3MF に渡せない）。tip_ball = false にするか mode を composite にする')

    # 1. 部品ごとの解析（島の追跡とサポート点）
    specs = parse_specs(a.stl)
    parts = {}
    t0 = time.time()
    for path, _ in specs:
        if path in parts:
            continue
        t1 = time.time()
        mesh = load_part(path)
        stack = slice_layers(mesh, lh)
        plan = plan_support_points(stack, sup, margin_levels, mesh=mesh, key=path)
        base = os.path.splitext(os.path.basename(path))[0]
        plan.pool.save(os.path.join(out_dir, f"{base}_pool.npz"))
        parts[path] = dict(mesh=mesh, fp=footprint(mesh), plan=plan, base=base, seconds=time.time() - t1,
                           minz=float(mesh.bounds[0, 2]), height_mm=float(mesh.extents[2]))   # 高さ = メッシュの Z 範囲（浮かせ高さは全部品共通）
        s = plan.summary()
        parts[path]["summary"] = s
        print(f"[plan] {base}: 層 {s['layers']}、島 {s['islands']}、必要本数の最大 {s['required_peak']}（層 {s['required_peak_layer']}）、"
              f"計画 {s['planned_total']}、先端で詰めた点 {s['tip_points']}、縁を緩和 {s['fallback_points']}、角を緩和 {s['angle_relaxed_points']}、"
              + (f"被覆（{s['coverage_radius_mm']:g} mm 以内）で足した点 {s['coverage_points']}"
                 + (f"（届かなかった候補 {s['coverage_uncovered']}）" if s['coverage_uncovered'] else "") + "、" if s.get('coverage_radius_mm') else "")
              + f"不足 {s['shortfall_max']}、"
              f"研磨石 R {s['polish_ball_radius_mm']:g} mm が届かない凹部で除いた候補 {s['polish_excluded_candidates']}（うち不足 {s['polish_shortfall_max']}）、"
              + (f"研磨の段（R {'/'.join(f'{r:g}' for r in s['polish_prefer_radii_mm'])} mm が接する順）ごとの本数 {'/'.join(str(v) for v in s['polish_tier_points'])}、"
                 if s.get("polish_tier_points") else "") +
              f"{parts[path]['seconds']:.1f} 秒")
    plan_seconds = time.time() - t0

    slicer_ver = None if a.no_slice else slicer_version(rules.slicer)
    kb = keepout_band(display.width_mm, display.height_mm, pl)
    support_rule, placement_rule = _rule_dicts(rules, display, kb.bounds if kb is not None else None)
    versions = dict(prusa_slicer=slicer_ver, tool=f"sla_autoprep.prep {__version__}", rules_file=rules.source,
                    printer_ini=rules.slicer.printer_ini, print_ini=rules.slicer.print_ini)

    # 2. 型（composite）: 種類ごとに 1 個をベッド中央でスライス・検査・置き直し。配置より先に作り、型の投影（サポート込みの外形）を配置に渡す
    templates, template_reports = {}, {}
    all_ok = True
    if composite and not a.no_slice:
        cx, cy = display.width_mm / 2, display.height_mm / 2
        elev_layers = int(round(sup.elevation_mm / lh))
        sup_from_layer = max(0, elev_layers - int(round(pl.support_outline_below_mm / lh)))
        for path, P in parts.items():
            if sum(c for p_, c in specs if p_ == path) <= 0:
                continue
            t_tpl = time.time()
            name = f"{job}_tpl_{P['base']}"
            base_path = f"{a.out}_tpl_{P['base']}"
            objs = [dict(name=f"{P['base']}#型", part=P["base"], key=path, x=cx, y=cy, rot=0.0, mesh=P["mesh"], minz=P["minz"],
                         points=P["plan"].points.copy(), meta=copy.deepcopy(P["plan"].meta), used=P["plan"].used.copy())]
            fps = {objs[0]["name"]: affinity.translate(P["fp"], cx, cy)}
            # 型では露光率・中央帯・間隔・余白の NG は意味が無い（1 個をベッド中央に置くだけ）ので本数・足・空の層・設定だけで判定する（verify(template=True)）
            trep, result, objs = slice_and_verify(objs, parts, base_path, name, rules, display, lh, fps, count_points=True, template=True)
            trep["timing"]["seconds"] = time.time() - t_tpl
            trep["points"] = objs[0]["points"]
            trep["meta"] = objs[0]["meta"]
            trep["name"], trep["part"], trep["key"], trep["center_mm"] = name, P["base"], path, [cx, cy]
            trep["sl1"], trep["bodies_sl1"] = base_path + ".sl1", base_path + "_bodies.sl1"
            write_json(base_path + "_report.json", dict(trep, points=trep["points"].tolist(), versions=versions, support_rule=support_rule))
            print(f"[template] {P['base']}: {'OK' if trep['ok'] else 'NG'}、計画 {len(objs[0]['points'])} 本、立った {trep['verification']['stood_total'] if trep['verification'] else '-'}、"
                  f"試行 {len(trep['attempts'])} 回、実測の浮かせ高さ {trep['verification']['measurement']['elevation_measured_mm'] if trep['verification'] else '-'} mm、"
                  f"{trep['timing']['seconds']:.0f} 秒")
            template_reports[path] = trep
            all_ok &= bool(trep["ok"])
            t_read = time.time()
            templates[path] = dict(with_sup=read_template(base_path + ".sl1", path, (cx, cy), rules.composite.workers),
                                   bodies=read_template(base_path + "_bodies.sl1", path, (cx, cy), rules.composite.workers))
            print(f"[template] {P['base']}: 層画像の読み込み {time.time() - t_read:.0f} 秒"
                  f"（サポートあり {templates[path]['with_sup'].n_layers} 層、なし {templates[path]['bodies'].n_layers} 層、切り出し {templates[path]['with_sup'].shape}）")
            # サポート込みの外形（浮かせ高さ − support_outline_below_mm より上の層の投影）。配置で他の本体から support_body_gap_mm 離す
            P["sup_from_layer"] = sup_from_layer
            P["sup_outline"] = template_outline(templates[path]["with_sup"], display, sup_from_layer) if pl.support_body_gap_mm > 0 else None
            if P["sup_outline"] is not None:
                fb, sb = P["fp"].bounds, P["sup_outline"].bounds
                P["sup_overhang_mm"] = [round(fb[0] - sb[0], 3), round(sb[2] - fb[2], 3), round(fb[1] - sb[1], 3), round(sb[3] - fb[3], 3)]
                trep["support_outline"] = dict(from_layer=sup_from_layer, area_mm2=round(P["sup_outline"].area, 2), overhang_mm=P["sup_overhang_mm"],
                                               bounds=[round(v, 3) for v in sb])
                print(f"[template] {P['base']}: サポート込みの外形（層 {sup_from_layer} 以降の投影）{P['sup_outline'].area:.1f} mm²、"
                      f"本体からの張り出し 左 {P['sup_overhang_mm'][0]:.2f} / 右 {P['sup_overhang_mm'][1]:.2f} / 下 {P['sup_overhang_mm'][2]:.2f} / 上 {P['sup_overhang_mm'][3]:.2f} mm")
    elif pl.support_body_gap_mm > 0:
        print(f"[place] 注意: 型が無い（{'--no-slice' if a.no_slice else 'slice_plate'}）のでサポート込みの外形は使わず本体だけで配置する"
              f"（サポートと他の本体の間隔 {pl.support_body_gap_mm} mm は見ていない）")

    # 3. 配置
    part_specs = []
    for path, cnt in specs:
        for k in range(cnt):
            part_specs.append(PartSpec(key=path, name=f"{parts[path]['base']}#{k + 1}", footprint=parts[path]["fp"],
                                       data=dict(area_per_layer_mm2=[v * 100.0 for v in parts[path]["plan"].area_per_layer],
                                                 height_mm=parts[path]["height_mm"]),   # 接触組の判定
                                       support=parts[path].get("sup_outline")))
    plates = place_all(part_specs, display.width_mm, display.height_mm, pl,
                       pixel_mm=(display.px_x_mm, display.px_y_mm) if composite else None)
    print(f"[place] {len(part_specs)} 個 → {len(plates)} 枚のプレート")
    for pi_, pl_ in enumerate(plates, start=1):
        e = pl_.exposure or {}
        if e.get("enabled"):
            g = e.get("grid") or {}
            gtxt = f"、格子 {' + '.join(f'{c}×{r}' for c, r in g['chosen'])}（{g['reason']}）" if g.get("chosen") else ""
            print(f"[place] プレート {pi_}: {e['placed']} 個（上限 {e['max_count']} 個）、間隔 {e['gap_mm']:.2f} mm（下限 {e['gap_min_mm']}）、"
                  f"露光の見積もり {e['estimate_mm2']:.0f} mm² = {e['estimate_pct']:.1f} %（層 {e['estimate_layer']}）{gtxt}")
        ev = e.get("layout_eval") or {}
        g = e.get("grid") or {}
        cvt_txt = f"、反復 {g['iterations']} 回・最終移動 {g['final_move_mm']:.3f} mm" if g.get("iterations") is not None else ""
        nn = ev.get("nearest_gap_mm") or {}
        print(f"[place] プレート {pi_}: レイアウト {pl_.layout}{cvt_txt}、最近接の本体間隔 "
              + (f"最小 {nn['min']:.2f} / 平均 {nn['mean']:.2f} / 最大 {nn['max']:.2f} mm" if nn else "-")
              + (f"、露光の重心のずれ X {ev['centroid_offset_mm'][0]:+.2f} / Y {ev['centroid_offset_mm'][1]:+.2f} mm" if ev.get("centroid_offset_mm") else "")
              + (f"、4 区画の比 {ev['quadrant_ratio']:.2f}" if ev.get("quadrant_ratio") is not None else ("、4 区画の比 ∞（空の区画あり）" if ev.get("quadrant_mm2") else "")))
        sg, tm = ev.get("nearest_support_body_gap_mm"), ev.get("type_mix")
        if sg is not None or (tm and len(ev.get("by_type") or []) > 1):
            print(f"[place] プレート {pi_}: " + "、".join(
                ([f"サポートと他の本体の最小距離 {sg:.2f} mm（ルール {pl.support_body_gap_mm}）"] if sg is not None else [])
                + ([f"種類の偏り RMS {tm['type_mix_rms']:.3f}（最大 {tm['type_mix_max_dev']:.2f}、升目 {tm['cells'][0]}×{tm['cells'][1]}）、"
                    f"種類ごとの重心のずれ " + " / ".join(f"{b_['name']} {b_['offset_mm']:.1f}" for b_ in ev["by_type"]) + " mm"]
                   if tm and len(ev.get("by_type") or []) > 1 else [])))
        ct_txt = contact_line(ev.get("contact"))
        if ct_txt:
            print(f"[place] プレート {pi_}: {ct_txt}")
        b = g.get("balance")
        if b:
            af = b.get("after") or b["before"]
            mix_txt = (f"、種類の偏り RMS {b['before']['type_mix_rms']:.3f} → {af.get('type_mix_rms', 0):.3f}"
                       if b["before"].get("type_mix_rms") is not None else "")
            if b["before"].get("contact_spread_mm") is not None:
                mix_txt = f"、接触の散らばり {b['before']['contact_spread_mm']:.2f} → {af.get('contact_spread_mm', 0):.2f} mm" + mix_txt
            print(f"[place] プレート {pi_}: 露光の釣り合い {'有効' if b.get('enabled') else '無効'}、{b.get('reason', '')}{mix_txt}、"
                  f"重心のずれ {b['before']['offset_mm']:.2f} → {af['offset_mm']:.2f} mm、4 区画の比 "
                  f"{b['before']['quadrant_ratio'] if b['before']['quadrant_ratio'] is None else round(b['before']['quadrant_ratio'], 2)} → "
                  f"{af['quadrant_ratio'] if af['quadrant_ratio'] is None else round(af['quadrant_ratio'], 2)}")
        for w in pl_.warnings:
            print(f"[place] 注意: {w}")

    # 4. プレートごと
    summary = []
    for pi, plate in enumerate(plates, start=1):
        name = f"{job}_p{pi}"
        base_path = f"{a.out}_p{pi}"
        t_plate = time.time()
        objs = []
        for it in plate.items:
            P = parts[it.spec.key]
            objs.append(dict(name=it.name, part=P["base"], key=it.spec.key, x=it.x, y=it.y, rot=it.rot_deg,
                             mesh=P["mesh"], minz=P["minz"],
                             points=P["plan"].points.copy(), meta=copy.deepcopy(P["plan"].meta), used=P["plan"].used.copy()))
        fps = {it.name: it.poly for it in plate.items}
        rep = dict(
            generated=now(), ok=None, reasons=[], warnings=[], versions=versions, rules=rules.to_dict(),
            support_rule=support_rule, placement_rule=placement_rule,
            plate=dict(name=name, index=pi, bed_mm=[display.width_mm, display.height_mm],
                       pixels=[display.pixels_x, display.pixels_y], pixel_mm=[display.px_x_mm, display.px_y_mm],
                       planned_min_gap_mm=plate.min_gap(), planned_min_margin_mm=plate.min_margin(),
                       planned_min_keepout_mm=plate.min_keepout_distance(), planned_min_support_body_gap_mm=plate.min_support_body_gap(),
                       gap_mm=plate.gap, exposure=plate.exposure,
                       mode=pl.mode, layout_method=plate.layout, layout_eval=(plate.exposure or {}).get("layout_eval"),
                       layout=[dict(name=o["name"], part=o["part"], file=o["key"], x=o["x"], y=o["y"], rot_deg=o["rot"],
                                    minz=o["minz"], points=len(o["points"]), bounds=[round(float(v), 3) for v in it.poly.bounds])
                               for o, it in zip(objs, plate.items)]),
            parts=[parts[k]["summary"] for k in dict.fromkeys(o["key"] for o in objs)],
            attempts=[], verification=None, timing=dict(plan_seconds=plan_seconds), templates=None,
        )
        write_json(base_path + "_plan.json", dict(rep, objects=[dict(name=o["name"], points=o["points"], meta=o["meta"]) for o in objs]))
        if a.no_slice:
            rep["warnings"] = list(plate.warnings)
            rep["timing"]["total_seconds"] = time.time() - t_start
            write_json(base_path + "_report.json", rep)
            write_markdown(base_path + "_report.md", rep)
            summary.append(dict(plate=name, ok=None, objects=len(objs)))
            continue

        if composite:
            # 型の点を各コピーに（記録用の 3MF も書く）
            for o in objs:
                trep = template_reports[o["key"]]
                o["points"], o["meta"] = trep["points"].copy(), copy.deepcopy(trep["meta"])
            write_3mf(base_path + ".3mf", [ObjectEntry(name=o["name"], mesh=o["mesh"], x=o["x"], y=o["y"], rot_deg=o["rot"],
                                                        points=o["points"]) for o in objs], sup.head_radius_mm)
            items = [dict(name=o["name"], key=o["key"], x=o["x"], y=o["y"]) for o in objs]
            t1 = time.time()
            cw = compose_plate(base_path + ".sl1", display, {k: v["with_sup"] for k, v in templates.items()}, items, name, rules.composite.workers)
            cb = compose_plate(base_path + "_bodies.sl1", display, {k: v["bodies"] for k, v in templates.items()}, items, name + "_bodies", rules.composite.workers)
            rep["timing"]["compose_seconds"] = time.time() - t1
            print(f"[compose] {name}: サポートあり {cw.n_layers} 層・なし {cb.n_layers} 層を合成、{rep['timing']['compose_seconds']:.0f} 秒")
            # 丸めた後の位置
            for o, pm, lay, it in zip(objs, cw.placements, rep["plate"]["layout"], plate.items):
                o["x"], o["y"] = pm["x_mm"], pm["y_mm"]
                lay["x"], lay["y"] = pm["x_mm"], pm["y_mm"]
                lay["pixel_shift"] = [pm["drow"], pm["dcol"]]
                it.poly = affinity.translate(it.poly, pm["x_mm"] - it.x, pm["y_mm"] - it.y)
                it.x, it.y = pm["x_mm"], pm["y_mm"]
                lay["bounds"] = [round(float(v), 3) for v in it.poly.bounds]
            # 評価値は丸めた後の位置で計算し直す
            rep["plate"]["layout_eval"] = plate_metrics(plate.items, display.width_mm, display.height_mm, pl, plate.layout)
            rep["plate"]["planned_min_support_body_gap_mm"] = plate.min_support_body_gap()
            if plate.exposure is not None:
                plate.exposure["layout_eval"] = rep["plate"]["layout_eval"]
            fps = {o["name"]: affinity.translate(parts[o["key"]]["fp"], o["x"], o["y"]) for o in objs}
            t2 = time.time()
            meas = measure(base_path + ".sl1", base_path + "_bodies.sl1", display, ver.min_contact_px, ver.decode_threads,
                           ver.continuity_mm, ver.merge_mm, ver.merge_dz_mm, keepout=pl.center_keepout,
                           foot_layers=ver.foot_layers, raft_layers=ver.raft_layers,
                           exposure_basis_mm2=pl.exposure_areas(display.width_mm, display.height_mm)["basis_mm2"], min_tree_px=ver.min_tree_px,
                           grounding=False)   # 地面の検査は型で済んでいる（コピーは型と同じ）
            infos = [ObjectInfo(name=o["name"], part=o["part"], x=o["x"], y=o["y"], rot_deg=o["rot"], minz=o["minz"],
                                points=o["points"], meta=o["meta"], islands=parts[o["key"]]["summary"]["island_table"],
                                bands=sup.bands, footprint=fps[o["name"]]) for o in objs]
            # 合成 SL1 の設定（prusaslicer.ini）はこのプレートに載っている最初の型のもの（compose_plate）。先端の球があればその型に渡した浮かせ高さと照合する
            keys_used = {o["key"] for o in objs}
            tb0 = next((r for k, r in template_reports.items() if k in keys_used), next(iter(template_reports.values()))).get("tip_ball")
            result = verify(meas, infos, rules, display, count_points=False,
                            slicer_elevation_mm=tb0["elevation_for_slicer_mm"] if tb0 else None)
            # コピー同士の干渉: 各コピーのサポート（型の投影）と他のコピーの本体の距離を型の画素で実測。ルール未満は NG（置き直しでは直らない）
            clr = None
            if pl.support_body_gap_mm > 0:
                clr = check_copy_clearance({k: v["with_sup"] for k, v in templates.items()}, {k: v["bodies"] for k, v in templates.items()},
                                           [dict(name=o["name"], key=o["key"], drow=lay["pixel_shift"][0], dcol=lay["pixel_shift"][1])
                                            for o, lay in zip(objs, rep["plate"]["layout"])],
                                           display, pl.support_body_gap_mm, {k: parts[k]["sup_from_layer"] for k in templates})
                if clr["violations"]:
                    v0 = clr["violations"][0]
                    result.ok = False
                    result.fixable_by_retry = False
                    result.reasons.append(f"サポートと他のコピーの本体の距離 {clr['min_mm']:.2f} mm < ルール {pl.support_body_gap_mm} mm"
                                          f"（{v0['a']} のサポート – {v0['b']} の本体、{len(clr['violations'])} 組）")
            att = dict(attempt=1, slice_seconds=rep["timing"]["compose_seconds"], verify_seconds=time.time() - t2, ok=result.ok,
                       failed_points=0, composite=True)
            rep["attempts"].append(att)
            clr_txt = f"サポート→他の本体 {clr['min_mm']:.2f} mm、" if clr and clr["min_mm"] is not None else ""
            print(f"[verify] {name}: {'OK' if result.ok else 'NG'}、本体間隔 {meas.min_body_gap_mm:.2f} mm、{clr_txt}余白 {meas.min_margin_mm:.2f} mm、"
                  f"中央帯まで {meas.keepout_min_distance_mm:.2f} mm（ラフトより上の帯内 {meas.keepout_pixels} px、ラフト層の足 {meas.keepout_raft_pixels} px）、"
                  f"最大露光 モデルのみ {meas.exposure_model_max_pct:.1f} %（層 {meas.exposure_model_max_layer}）/ サポート込み {meas.exposure_max_pct:.1f} %、"
                  f"張り出し {meas.support_overhang_mm:.2f} mm、木 {meas.feet['trees'] if meas.feet else '-'}（足あり {meas.feet['trees_with_foot'] if meas.feet else '-'}）、"
                  f"空の層 {len(meas.empty_layers)}、{att['verify_seconds']:.0f} 秒")
            for s in result.reasons:
                print("   NG:", s)
            rep["verification"] = _verification_dict(result, objs)
            rep["verification"]["copy_clearance"] = clr
            # 本数は型の結果（全コピー同一）
            tpls = {}
            for k, trep in template_reports.items():
                if any(o["key"] == k for o in objs):
                    tpls[parts[k]["base"]] = dict(name=trep["name"], part=trep["part"], ok=trep["ok"], reasons=trep["reasons"],
                                                  warnings=trep["warnings"], attempts=trep["attempts"], timing=trep["timing"], tip_ball=trep.get("tip_ball"),
                                                  verification=dict(trep["verification"], measurement={kk: vv for kk, vv in trep["verification"]["measurement"].items() if kk != "contact_points"}) if trep["verification"] else None,
                                                  planned=len(trep["points"]), copies=sum(1 for o in objs if o["key"] == k))
            rep["templates"] = tpls
            rep["verification"]["planned_total"] = sum(len(o["points"]) for o in objs)
            rep["verification"]["stood_total"] = sum(t["verification"]["stood_total"] * t["copies"] for t in tpls.values() if t["verification"])
            rep["verification"]["objects"] = [dict(name=o["name"], part=o["part"], planned=len(o["points"]),
                                                   measured=None, stood=None, failed=0, islands=[], feet=None, template=f"{o['part']}#型")
                                              for o in objs]
            tpl_ng = [f"型 {t['part']}: " + "、".join(t["reasons"]) for t in tpls.values() if not t["ok"]]
            rep["ok"] = result.ok and not tpl_ng
            rep["reasons"] = list(result.reasons) + tpl_ng
            rep["warnings"] = list(result.warnings) + [f"型 {t['part']}: {w}" for t in tpls.values() for w in t["warnings"]]
        else:
            srep, result, objs = slice_and_verify(objs, parts, base_path, name, rules, display, lh, fps, count_points=True)
            rep["attempts"], rep["verification"] = srep["attempts"], srep["verification"]
            rep["ok"], rep["reasons"], rep["warnings"] = srep["ok"], srep["reasons"], srep["warnings"]
            rep["timing"].update(srep["timing"])
            write_json(base_path + "_plan.json", dict(rep, objects=[dict(name=o["name"], points=o["points"], meta=o["meta"]) for o in objs]))
        rep["warnings"] = list(plate.warnings) + list(rep["warnings"])
        rep["timing"]["plate_seconds"] = time.time() - t_plate
        rep["timing"]["total_seconds"] = time.time() - t_start
        write_json(base_path + "_report.json", rep)
        write_markdown(base_path + "_report.md", rep)
        all_ok &= bool(rep["ok"])
        summary.append(dict(plate=name, ok=rep["ok"], objects=len(objs), reasons=rep["reasons"], seconds=rep["timing"]["plate_seconds"]))
        print(f"[done] {name}: {'OK' if rep['ok'] else 'NG' if rep['ok'] is False else '未検査'}、{rep['timing']['plate_seconds']:.0f} 秒")

    write_json(f"{a.out}_summary.json", dict(generated=now(), plates=summary, total_seconds=time.time() - t_start,
                                             prusa_slicer=slicer_ver, rules=rules.source, mode=pl.mode,
                                             templates={parts[k]["base"]: dict(ok=t["ok"], seconds=t["timing"].get("seconds")) for k, t in template_reports.items()}))
    if a.no_slice:
        return 0
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
