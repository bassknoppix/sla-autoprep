"""検査レポート（JSON と Markdown）。"""
from __future__ import annotations

import json
import math
from datetime import datetime


def _f(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isinf(v):
            return "∞"
        return f"{v:.{nd}f}"
    return str(v)


def write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, default=_default)


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and math.isinf(o):
        return None
    return str(o)


def rule_line(s: dict) -> str:
    """本数ルールの 1 行説明（prep と統合レポートで共用）。"""
    bands = s.get("bands") or []
    parts = []
    for b in bands:
        mx, d = b["max_age_layers"], b["density_per_cm2"]
        parts.append(f"以降 {d:g}" if mx < 0 else f"{mx} 層まで {d:g}")
    label = s.get("label") or ("出現から " + "、".join(parts) + " 本/cm²")
    relax = s.get("relax_angles_deg") or []
    tip = f"、先端 {s['tip_layers']} 層は {s['tip_min_spacing_mm']} mm" if s.get("tip_layers") else ""
    pol = (f"、研磨石 R {s['polish_ball_radius_mm']:g} mm が届かない凹部には置かない（余裕 {s.get('polish_margin_mm', 0):g} mm）"
           if s.get("polish_ball_radius_mm") else "")
    pr = s.get("polish_prefer_radii_mm") or []
    if pr:
        pol += (f"、研磨の段: R {'/'.join(f'{r:g}' for r in pr)} mm の球が接する面から順に使う（段 0〜{len(pr)}。段 0 = R {pr[0]:g} が接する、"
                f"段 {len(pr)} = R {pr[-1]:g} も接しない。段を下げる前に縁を詰める）")
    cov = (f"。被覆: 臨界角より寝た下向き面のどこからも {s['coverage_radius_mm']:g} mm 以内に点（届かなければ本数に足す）"
           if s.get("coverage_radius_mm") else "")
    return (f"本数ルール: 各層・島ごとに 累積の接触点 ≥ 密度(年齢) × 断面積。密度は {label}、新しい島は最低 {s.get('min_points_per_island', '-')} 本"
            f"（縁 {s.get('edge_margin_mm')} mm、最小間隔 {s.get('min_spacing_mm')} mm{tip}、"
            f"置ける面の臨界角 {s.get('critical_angle_deg')}°" + (f" → 緩和 {'/'.join(f'{a:g}' for a in relax)}°" if relax else "") + pol + "）" + cov)


def support_shape_line(sh: dict) -> str:
    """サポートの寸法と Erode の補正の 1 行説明（prep と統合レポートで共用。sh は prep の support_rule["shape"]）。"""
    ball = (f"先端の球 φ{sh['tip_ball_diameter_mm']:g}（食い込み {sh['tip_ball_depth_mm']:g}）、" if sh.get("tip_ball") else "")
    grow = (f"基準 {sh['erode_base_px']} px 用から径 {sh['grow_mm']:+g} mm" if sh.get("grow_mm") else "補正なし")
    return (f"サポートの太さ: 後処理の Erode {sh['erode_px']} px 用（{grow}）: {ball}先端径 {sh['head_front_diameter_mm']:g}（食い込み {sh['head_penetration_mm']:g}）、"
            f"先端長 {sh['head_width_mm']:g}、柱径 {sh['pillar_diameter_mm']:g}、土台 {sh['base_diameter_mm']:g}、細い柱 {sh['small_pillar_diameter_percent']:g} % [mm]"
            + (f"、合流の係数 {sh['pillar_widening_factor']:g}" if "pillar_widening_factor" in sh else ""))


def layer_h(layer, lh) -> str:
    if layer is None or layer < 0:
        return "-"
    return f"{layer}（{layer * lh:.2f} mm）"


def checkpoint_labels(bands: list[dict]) -> list[str]:
    out = ["出現層"]
    for b in bands or []:
        if b["max_age_layers"] > 1:
            out.append(f"{b['max_age_layers']} 層目")
    return out


def island_plan_table(p: dict, bands: list[dict]) -> list[str]:
    """部品の島の表（計画）。列: 出現層、各帯の最後の層、最大断面、必要本数の最大、計画。"""
    lh = p.get("layer_height", 0.05)
    labels = checkpoint_labels(bands)
    L = ["| 島 | 出現層（高さ） | 終了層 | 親 | " + " | ".join(f"{lb} 面積[cm²]/必要" for lb in labels)
         + " | 最大断面 [cm²]（層） | 必要本数の最大（層、高さ） | 計画（累積） | 先端で詰めた点 | 縁を緩和 | 角を緩和 | 被覆で足した点 | 不足 | 凹部で除いた候補（うち不足）、研磨の段 0/1/… の本数 |",
         "|---:|---|---:|---|" + "---|" * len(labels) + "---|---|---:|---:|---:|---:|---:|---:|---:|"]
    from .verify import band_checkpoints
    cps = band_checkpoints(bands)
    for i in p["island_table"]:
        trace = i.get("trace") or []
        cells = []
        for _, age in cps:
            hit = [t for t in trace if t[1] == age]
            cells.append(f"{hit[0][2]:.3f} / {hit[0][3]}" if hit else "-")
        parents = (str(i["parents"]) if i["parents"] else "-") + (f" → {i['merged_into']}" if i["merged_into"] is not None else "")
        L.append(f"| {i['id']} | {layer_h(i['birth_layer'], lh)} | {_f(i['end_layer'])} | {parents} | " + " | ".join(cells)
                 + f" | {i['area_max_cm2']:.3f}（{i['area_max_layer']}） | {i['required_max']}（{layer_h(i['required_max_layer'], lh)}） | "
                 f"{i['planned_points']} | {i.get('tip_points', 0)} | {i['fallback_points']} | {i['angle_relaxed_points']} | {coverage_cell(i)} | {i['shortfall_max']} | "
                 f"{polish_cell(i)} |")
    return L


def polish_cell(d: dict) -> str:
    """研磨石が届かない凹部で除いた候補数と、不足のうちそれが原因の本数（島・部品・検査の表で共用）。
    研磨の段があれば段ごとの本数（段 0/1/…）を続ける。"""
    out = f"{d.get('polish_excluded_candidates', 0)}（{d.get('polish_shortfall_max', 0)}）"
    tiers = d.get("polish_tier_points") or []
    return out + (f"、段 {'/'.join(str(v) for v in tiers)}" if tiers else "")


def coverage_cell(d: dict) -> str:
    """被覆で足した点の数（届かなかった候補があれば併記）。"""
    out = str(d.get("coverage_points", 0))
    return out + (f"（届かず {d['coverage_uncovered']}）" if d.get("coverage_uncovered") else "")


def verification_table(objects: list[dict], bands: list[dict]) -> list[str]:
    """検査の島ごとの表（prep と統合レポートで共用）。"""
    labels = checkpoint_labels(bands)
    L = ["| 物体 | 島 | 出現層（高さ） | 親 | " + " | ".join(f"{lb} 必要" for lb in labels)
         + " | 最大断面 [cm²]（層） | 必要の最大（層、高さ） | 計画（累積） | 立った点 | 先端/縁/角 | 凹部で除いた候補（うち不足）、研磨の段 0/1/… の本数 | 最も厳しい層: 必要/立った | 許容差 | 判定 |",
         "|---|---:|---|---|" + "---:|" * len(labels) + "---|---|---:|---:|---|---:|---|---:|---|"]
    for o in objects:
        for r in o.get("islands", []):
            lh = r.get("layer_height", 0.05)
            by = {c["label"].split("（")[0]: c for c in r.get("checkpoints", [])}
            cells = [str(by[lb]["required"]) if lb in by else "-" for lb in labels]
            parents = (str(r.get("parents")) if r.get("parents") else "-") + (f" → {r['merged_into']}" if r.get("merged_into") is not None else "")
            L.append(f"| {o['name']} | {r['island']} | {layer_h(r['birth_layer'], lh)} | {parents} | " + " | ".join(cells)
                     + f" | {_f(r.get('area_max_cm2'), 3)}（{_f(r.get('area_max_layer'))}） | {r['required_max']}（{layer_h(r['required_max_layer'], lh)}） | "
                     f"{r['planned']} | {r['stood']} | {r.get('tip_points', 0)}/{r.get('fallback_points', 0)}/{r.get('angle_relaxed_points', 0)} | "
                     f"{polish_cell(r)} | 層 {r['worst_layer']}: {r['worst_required']} / {r['worst_stood']} | −{r['allowed_diff']} | {'OK' if r['ok'] else 'NG'} |")
    return L


def parts_table(parts: list[dict]) -> list[str]:
    L = ["| 部品 | 層数 | 島 | 最大断面 [cm²]（層） | 必要本数の最大（層、高さ） | 計画本数 | 先端で詰めた点 | 縁を緩和 | 角を緩和 | 被覆で足した点 | 不足 | 凹部で除いた候補（うち不足）、研磨の段 0/1/… の本数 |",
         "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in parts:
        lh = p.get("layer_height", 0.05)
        L.append(f"| {p['part']} | {p['layers']} | {p['islands']} | {p['area_max_cm2']:.3f}（{p['area_max_layer']}） | "
                 f"{p['required_peak']}（{layer_h(p['required_peak_layer'], lh)}） | {p['planned_total']} | {p.get('tip_points', 0)} | {p['fallback_points']} | "
                 f"{p['angle_relaxed_points']} | {coverage_cell(p)} | {p['shortfall_max']} | {polish_cell(p)} |")
    return L


def gap_rule_line(pr: dict, plate: dict | None = None) -> str:
    """間隔ルール（本体間、プレート端、サポートと他の本体）と計画上のサポート→他の本体の距離。"""
    s = f"間隔ルール: 本体間 {pr['gap_mm']} mm、プレート端 {pr['margin_mm']} mm"
    g2 = pr.get("support_body_gap_mm")
    if g2:
        s += f"、サポート（型の投影。浮かせ高さ − {pr.get('support_outline_below_mm', 0)} mm より上の層）と他の本体 {g2} mm"
        d = (plate or {}).get("planned_min_support_body_gap_mm")
        if d is not None:
            s += f"（計画上の最小 {_f(d)} mm）"
    return s


def clearance_measure_line(v: dict) -> str | None:
    """コピー同士の干渉の実測（composite）。"""
    c = (v or {}).get("copy_clearance")
    if not c:
        return None
    s = f"サポートと他のコピーの本体の距離（型の画素で実測、{c['pairs_checked']} 組）: 最小 {_f(c['min_mm'])} mm"
    if c.get("nearest"):
        s += f"（{c['nearest'][0]} のサポート – {c['nearest'][1]} の本体）"
    s += f"、ルール {c['gap_mm']} mm → " + (f"NG {len(c['violations'])} 組" if c["violations"] else "OK")
    return s


def keepout_rule_line(pr: dict) -> str | None:
    k = (pr or {}).get("center_keepout")
    if not k or not k.get("enabled"):
        return None
    lab = "Y" if k.get("axis", "x") == "x" else "X"
    return (f"中央帯（1 層目の切れ目）: {lab} {k['center_mm']:.2f} mm ± {k['cut_width_mm'] / 2:.2f} mm（幅 {k['cut_width_mm']} mm）、"
            f"配置は ± {k['cut_width_mm'] / 2 + k['clearance_mm']:.2f} mm（余裕 {k['clearance_mm']} mm、仮）を障害物として避ける")


def keepout_measure_line(m: dict) -> str | None:
    k = m.get("keepout")
    if not k:
        return None
    lab = "Y" if k.get("axis", "x") == "x" else "X"
    rl = m.get("raft_layers", 10)
    px = m.get("keepout_pixels", 0)
    return (f"中央帯（{lab} {k['center_mm']:.2f} ± {k['half_width_mm']:.2f} mm）: ラフトより上の層（≥ {rl}）の投影（サポート本体・モデル）から帯までの最小距離 "
            f"{_f(m.get('keepout_min_distance_mm'))} mm、帯内の画素 {px} px"
            + (f"（最初に掛かる層 {m.get('keepout_first_layer')}）" if px else "")
            + f" → {'OK' if not px else 'NG'}。ラフト層（0〜{rl - 1}）の足: 帯内 {m.get('keepout_raft_pixels', 0)} px、帯まで {_f(m.get('keepout_raft_min_distance_mm'))} mm（許容。切れ目は後処理が足ごと切る）")


LAYOUT_LABEL = dict(grid="格子＋均等割り", cvt="均等分散（重心ボロノイ分割）", fallback="フォールバック（cvt が条件を満たせず）",
                    rows="左下詰め＋行の均等割り（仮の方式）", fixed="左下詰め（固定 gap）")


def contact_line(ct: dict | None) -> str | None:
    """接触組（天面が最大 − tol 以内の部品）の説明: 種類と高さ、個数、最大空白の半径と最も遠い点、升目ごとの個数。"""
    if not ct:
        return None
    mem = ct.get("members") or []
    on = "、".join(f"{m['name']}（高さ {m['height_mm']:.2f} mm）{m['count']} 個" for m in mem if m.get("contact"))
    off = "、".join(f"{m['name']} {m['height_mm']:.2f} mm" for m in mem if not m.get("contact"))
    s = f"接触組（天面が最大 − {ct['tol_mm']:g} mm 以内）: " + (on or "-") + (f"（対象外: {off}）" if off else "")
    if not ct.get("enabled"):
        return s + f"。散らばりは評価しない（{ct.get('reason')}）"
    if ct.get("spread_mm") is not None:
        p = ct.get("spread_point_mm") or [0.0, 0.0]
        s += (f"、計 {ct['count']} 個。最大空白の半径（配置できる領域の点から最寄りの接触部品の原点まで、点 {ct.get('points')} 個・{ct['point_spacing_mm']:g} mm 間隔）"
              f" {ct['spread_mm']:.2f} mm（最も遠い点 ({p[0]:.1f}, {p[1]:.1f}) mm）")
    cells, cc = ct.get("cells"), ct.get("cell_counts")
    if cells and cc:
        cols, rows = cells
        s += f"。升目 {cols} 列 × {rows} 行ごとの個数（上の行から、左から）: " + " / ".join(" ".join(str(cc[r * cols + c]) for c in range(cols)) for r in range(rows - 1, -1, -1))
    return s + ("。入れ替えの目的関数の先頭" if ct.get("objective") else "。評価だけ（入れ替えの目的関数には入れていない）")


def layout_eval_lines(plate: dict) -> list[str]:
    """配置の評価値（最近接の本体間隔、露光の重心のずれ、4 区画の比）。"""
    p = plate or {}
    ev = p.get("layout_eval") or ((p.get("exposure") or {}).get("layout_eval"))
    if not ev:
        return []
    nn = ev.get("nearest_gap_mm")
    sg = ev.get("nearest_support_body_gap_mm")
    L = [f"- 配置の評価（採用したレイアウト: {p.get('layout_method') or (p.get('exposure') or {}).get('layout', '-')}）: 最近接の本体間隔 "
         + (f"最小 {nn['min']:.2f} / 平均 {nn['mean']:.2f} / 最大 {nn['max']:.2f} mm" if nn else "-（1 個）")
         + (f"、サポート（型の投影）と他の本体の最小距離 {sg:.2f} mm" if sg is not None and sg != float("inf") else "")]
    bt = ev.get("by_type") or []
    tm = ev.get("type_mix")
    if len(bt) > 1:
        L.append("  - 種類ごとの重心のずれ（プレート中心から）: " + "、".join(f"{b['name']} {b['count']} 個 X {b['centroid_offset_mm'][0]:+.2f} / Y {b['centroid_offset_mm'][1]:+.2f} mm" for b in bt))
        if tm:
            cols, rows = tm["cells"]
            L.append(f"  - 種類の偏り（升目 {cols} 列 × {rows} 行、升目ごとの種類の割合 − 全体の割合）: RMS {tm['type_mix_rms']:.3f}、最大 {tm['type_mix_max_dev']:.2f}。"
                     "升目ごとの個数（上の行から、左から）: "
                     + " | ".join(" ".join(f"{b['name']}{b['cell_counts'][r * cols + c]}" for b in bt) for r in range(rows - 1, -1, -1) for c in range(cols)))
    cl = contact_line(ev.get("contact"))
    if cl:
        L.append(f"  - {cl}")
    if ev.get("centroid_offset_mm"):
        q = ev.get("quadrant_mm2") or {}
        ratio = ev.get("quadrant_ratio")
        L.append(f"  - 露光（モデルの最大断面）の重心 ({ev['exposure_centroid_mm'][0]:.2f}, {ev['exposure_centroid_mm'][1]:.2f}) mm、"
                 f"プレート中心とのずれ X {ev['centroid_offset_mm'][0]:+.2f} / Y {ev['centroid_offset_mm'][1]:+.2f} mm。"
                 f"4 区画の露光面積 左下 {q.get('lower_left', 0):.0f} / 右下 {q.get('lower_right', 0):.0f} / 左上 {q.get('upper_left', 0):.0f} / 右上 {q.get('upper_right', 0):.0f} mm²、"
                 f"比（最大 / 最小）" + (f"{ratio:.2f}" if ratio is not None else "∞（空の区画あり）"))
    return L


def grid_lines(plate: dict) -> list[str]:
    """格子（部品 1 種類）、均等分散（cvt）、行の均等割り（複数種類）の説明と評価値。"""
    e = (plate or {}).get("exposure") or {}
    g = e.get("grid") or {}
    if not g:
        return layout_eval_lines(plate)
    if g.get("method") in ("cvt", "fallback"):
        L = [f"- 配置: {LAYOUT_LABEL.get(g['method'])} {e.get('placed')} 個（{g.get('reason')}）。反復 {g.get('iterations')} 回、"
             f"最終の移動量 {g.get('final_move_mm', 0):.3f} mm（{'収束' if g.get('converged') else '上限で打ち切り'}。"
             f"仮の条件: 点群 {g['params']['point_spacing_mm']} mm 間隔、上限 {g['params']['max_iterations']} 回、収束 < {g['params']['tolerance_mm']} mm、距離 {g['params']['metric']}）、"
             f"{g.get('seconds', 0):.1f} 秒"]
        if g.get("init"):
            L.append("  - 領域ごとの割り振り（最大断面の合計）と初期格子: " + "、".join(
                f"領域 {d['region'] + 1}: {d['count']} 個 {d['area_mm2']:.0f} mm²（{d['cols']} 列 × {d['rows']} 行）" for d in g["init"]))
        st = g.get("settle")
        if st:
            L.append(f"  - 仕上げ（仮）: 収束せず厳密判定も通らなかったので、Lloyd の歩幅を 1 → 0 へ減らしながら {st['iterations']} 回反復し、"
                     f"押し戻しだけを最大 {st['push_passes']} 回走査（{st['seconds']:.1f} 秒）。前の違反 {len(st['violations_before'])} 件"
                     + (f"（{st['violations_before'][0]} など）" if st["violations_before"] else "")
                     + (" → 違反 0 件で採用" if st["applied"] else f" → 違反 {len(st['violations'])} 件で不採用"))
        b = g.get("balance")
        if b:
            def _bv(v):
                r = v.get("quadrant_ratio")
                return ((f"接触の散らばり（最大空白の半径）{v['contact_spread_mm']:.2f} mm、" if v.get("contact_spread_mm") is not None else "")
                        + (f"種類の偏り RMS {v['type_mix_rms']:.3f}、" if v.get("type_mix_rms") is not None else "")
                        + f"重心のずれ X {v['centroid_offset_mm'][0]:+.2f} / Y {v['centroid_offset_mm'][1]:+.2f} mm（{v['offset_mm']:.2f} mm）、"
                        f"4 区画の比 " + (f"{r:.2f}" if r is not None else "∞"))
            L.append(f"  - 露光の釣り合い（部品の入れ替え）: {'有効' if b.get('enabled') else '無効'}、{b.get('reason', '')}。"
                     f"前: {_bv(b['before'])} → 後: {_bv(b.get('after') or b['before'])}"
                     + (f"。目的関数 {b.get('objective')}、制約で見送った候補 {b.get('rejected_by_constraints', 0)}" if b.get("applied") else ""))
            for rd in b.get("rounds") or []:
                rl = rd.get("relax") or {}
                L.append(f"    - {rd['round']} 巡目: 入れ替え {rd['swaps']} 回" + (f" → 入れ替え直後 {_bv(rd['after_swap'])}" if rd.get("swaps") else "")
                         + (f" → 整える Lloyd 反復（割り当て固定、仮）{rl.get('iterations')} 回・最終移動 {rl.get('final_move_mm', 0):.3f} mm"
                            + (f"（仕上げ {'採用' if rl['settle']['applied'] else '不採用'}）" if rl.get("settle") else "")
                            + (f" → {_bv(rl['after'])}" if rl.get("after") else "") + ("" if rl.get("applied") else f"（不採用: {rl.get('reason')}）") if rl.get("iterations") is not None else ""))
            for sw in (b.get("swap_log") or [])[:20]:
                L.append(f"    - {sw['a']} ⇔ {sw['b']}（" + (f"接触の散らばり {sw['contact_spread_mm']:.2f} mm、" if sw.get("contact_spread_mm") is not None else "")
                         + (f"種類の偏り {sw['type_mix_rms']:.3f}、" if sw.get("type_mix_rms") is not None else "")
                         + f"重心のずれ {sw['offset_mm']:.2f} mm、比 " + (f"{sw['quadrant_ratio']:.2f}" if sw.get("quadrant_ratio") is not None else "∞") + "）")
        if g.get("full_n") is not None:
            L.append(f"  - 格子方式の満杯 {g['full_n']} 個に対しこのプレートは {e.get('placed')} 個（{g.get('why_count', '')}）")
        if g.get("warning"):
            L.append(f"  - 注意: {g['warning']}")
        return L + layout_eval_lines(plate)
    if g.get("method") == "grid":
        L = [f"- 配置（完全な格子＋均等割り）: " + " + ".join(f"{c} 列 × {r} 行" for c, r in g["chosen"]) + f" = {e['placed']} 個（{g['reason']}）。"
             f"部品の外接矩形 {g['part_wh'][0]:.2f} × {g['part_wh'][1]:.2f} mm、領域 " + "、".join(f"[{r[0]:.2f}〜{r[2]:.2f}] × [{r[1]:.2f}〜{r[3]:.2f}]" for r in g["regions"])]
        for k, sp in enumerate(g.get("spacing", []), start=1):
            if not sp["cols"]:
                continue
            if "nest" in (sp.get("mode_x"), sp.get("mode_y")):
                def _ax(a):
                    if sp[f"mode_{a}"] == "nest":
                        return f"{a.upper()} 入れ子（ピッチ {sp[f'pitch_{a}_mm']:.3f} mm、端 {sp[f'edge_{a}_mm']:.2f} mm）"
                    return f"{a.upper()} 間隔 {sp[f'{a}_mm']:.2f} mm（部品どうしと領域の端で同じ）"
                L.append(f"  - 領域 {k}: {sp['cols']} 列 × {sp['rows']} 行、{_ax('x')} / {_ax('y')}")
            else:
                L.append(f"  - 領域 {k}: {sp['cols']} 列 × {sp['rows']} 行、間隔 X {sp['x_mm']:.2f} mm / Y {sp['y_mm']:.2f} mm（部品どうしと領域の端で同じ）")
        if g.get("nest"):
            L.append("  - 入れ子（grid_nest、仮）: 外接矩形の均等割りでは入らない列数・行数を、本物の外形（本体どうしの間隔、サポートと他の本体の間隔）で判定して入れた"
                     f"（外接矩形の均等割りに要る間隔は X {g['min_gaps_xy'][0]:.2f} / Y {g['min_gaps_xy'][1]:.2f} mm）")
        if g.get("candidates"):
            L.append("  - 候補（充填率が目標 ± 許容に入るもの）: " + "、".join(f"{'+'.join(f'{c}×{r}' for c, r in cc['grid'])} = {cc['n']} 個 {cc['pct']:.1f} %" for cc in g["candidates"][:12]))
        if g.get("warning"):
            L.append(f"  - 注意: {g['warning']}")
        return L + layout_eval_lines(plate)
    return [f"- 配置: {g.get('reason')}（採用した最小間隔 {e.get('gap_mm', 0):.2f} mm）"] + layout_eval_lines(plate)


def template_lines(tpls: dict | None) -> list[str]:
    """型（部品 1 個）の本数検査の結果。全コピー同一。"""
    if not tpls:
        return []
    L = ["## 型（部品 1 個）の本数検査 — 全コピー同一", ""]
    L.append("| 部品 | コピー数 | 判定 | 計画 | 立った | 試行（立たなかった点の推移） | 浮かせ高さ [mm] | 木（足あり） | 所要 [秒] |")
    L.append("|---|---:|---|---:|---:|---|---:|---|---:|")
    for name, t in tpls.items():
        v = t.get("verification") or {}
        m = v.get("measurement") or {}
        f = m.get("feet") or {}
        att = " → ".join(str(a.get("failed_points", "-")) for a in t.get("attempts", []))
        L.append(f"| {t['part']} | {t['copies']} | {'OK' if t['ok'] else 'NG'} | {t['planned']} | {v.get('stood_total', '-')} | {len(t.get('attempts', []))} 回（{att}） | "
                 f"{_f(m.get('elevation_measured_mm'))} | {f.get('trees', '-')}（{f.get('trees_with_foot', '-')}） | {_f(t.get('timing', {}).get('seconds'), 0)} |")
        for r in t.get("reasons", []):
            L.append(f"  - NG: {r}")
    pt = [(t["part"], o["polish_tier_points"]) for t in tpls.values() for o in ((t.get("verification") or {}).get("objects") or [])
          if o.get("polish_tier_points")]
    if pt:
        L.append("")
        L.append("研磨の段ごとの本数（置き直し後の最終。段 0 = 最も大きい研磨石が接する面）: "
                 + "、".join(f"{part} {'/'.join(str(v) for v in c)}" for part, c in pt))
    tb = [(t["part"], t["tip_ball"]) for t in tpls.values() if t.get("tip_ball")]
    if tb:
        L.append("")
        L.append("先端の球: " + "、".join(f"{part} 球 {b['balls']} 個（φ{b['diameter_mm']:g}、食い込み {b['depth_mm']:g}）、突き出し {b['protrusion_mm']:.3f} mm "
                                                 f"→ PrusaSlicer の浮かせ高さ {b['elevation_for_slicer_mm']:.3f} mm" for part, b in tb)
                 + "（部品の最下面は設定の浮かせ高さのまま。サポートの付け位置: "
                 + "、".join(sorted({{"normal": "球面の元の法線の延長上（先端は元の面の法線方向）", "bottom": "球の最下点（先端は真下）"}.get(b.get("attach", "bottom"), str(b.get("attach"))) for _, b in tb}))
                 + "）")
    L.append("")
    return L


def exposure_plan_line(plate: dict) -> str | None:
    e = (plate or {}).get("exposure")
    if not e or not e.get("enabled"):
        return None
    a = e.get("areas") or {}
    basis = ""
    if a:
        basis = (f"。分母 = {'配置できる面積' if a.get('basis') == 'placeable' else '印刷領域全体'} {a['basis_mm2']:.0f} mm²"
                 f"（印刷領域 {a['display_mm2']:.0f} mm²、余白 {a.get('margin_mm', 5)} mm と中央帯 {a.get('band_mm2', 0):.0f} mm² を除いた配置可能面積 {a['placeable_mm2']:.0f} mm²）")
    return (f"露光面積上限 {e['limit_pct']:g} %: 見積もり（モデルのみ）{e['estimate_mm2']:.0f} mm² = {e['estimate_pct']:.1f} %（層 {e['estimate_layer']}）、"
            f"収まる上限 {e['max_count']} 個に対し {e['placed']} 個、採用した間隔 {e['gap_mm']:.2f} mm（下限 {e['gap_min_mm']} mm）" + basis)


def support_measure_line(m: dict) -> str | None:
    if m.get("support_overhang_mm") is None:
        return None
    f = m.get("feet") or {}
    foot = f"、サポートの木 {f.get('trees')} 本のうち層 0〜{f.get('foot_layers', 10) - 1} に足があるもの {f.get('trees_with_foot')} 本" if f else ""
    if m.get("grounding_checked"):
        fl = m.get("floating") or []
        foot += f"、層 0 に届かない塊 {len(fl)} 個" + (f"（最大 {fl[0]['volume_mm3']:.2f} mm³）" if fl else "")
    return f"サポート（パッド無し）: 本体の端からの張り出し 最大 {m['support_overhang_mm']:.2f} mm（ラフト層の足を含む。許容）{foot}"


def exposure_measure_line(m: dict, limit_pct) -> str | None:
    if m.get("exposure_model_max_layer") is None:
        return None
    pct = m.get("exposure_model_max_pct", 0.0)
    verdict = "" if not limit_pct else ("OK" if pct <= limit_pct + 1e-9 else "NG")
    ref = (f"。参考: サポート込みの最大 {m['exposure_max_mm2']:.0f} mm²（層 {m['exposure_max_layer']}、{m.get('exposure_max_pct', 0.0):.1f} %）"
           if m.get("exposure_max_layer", -1) is not None and m.get("exposure_max_layer", -1) >= 0 else "")
    basis = f"、分母 {m['exposure_basis_mm2']:.0f} mm²" if m.get("exposure_basis_mm2") else ""
    return (f"最大露光面積（判定: モデルのみ、ラフト層 0〜{m.get('raft_layers', 10) - 1} を除く）{m['exposure_model_max_mm2']:.0f} mm²"
            f"（層 {m['exposure_model_max_layer']}、{pct:.1f} %{basis}）" + (f" → 上限 {limit_pct:g} % に対し {verdict}" if verdict else "") + ref)


def write_markdown(path: str, rep: dict) -> None:
    L = []
    L.append(f"# 検査レポート {rep['plate']['name']}")
    L.append("")
    L.append(f"- 作成: {rep['generated']}")
    L.append(f"- 判定: **{'OK' if rep['ok'] else 'NG' if rep['ok'] is False else '未検査'}**")
    for r in rep.get("reasons", []):
        L.append(f"  - NG: {r}")
    for w in rep.get("warnings", []):
        L.append(f"  - 注意: {w}")
    L.append(f"- PrusaSlicer: {rep['versions']['prusa_slicer']}")
    L.append(f"- ツール: {rep['versions']['tool']}、設定: {rep['versions']['rules_file']}")
    L.append(f"- プレート: {rep['plate']['bed_mm'][0]}×{rep['plate']['bed_mm'][1]} mm、物体 {len(rep['plate']['layout'])} 個、"
             f"計画上の本体間隔 {_f(rep['plate']['planned_min_gap_mm'])} mm、余白 {_f(rep['plate']['planned_min_margin_mm'])} mm")
    s = rep["support_rule"]
    L.append("- " + rule_line(s))
    if s.get("shape"):
        L.append("- " + support_shape_line(s["shape"]))
    L.append("- " + gap_rule_line(rep["placement_rule"], rep["plate"]))
    kl = keepout_rule_line(rep["placement_rule"])
    if kl:
        L.append(f"- {kl}、計画上の本体から帯（余裕込み）までの距離 {_f(rep['plate'].get('planned_min_keepout_mm'))} mm")
    el = exposure_plan_line(rep["plate"])
    if el:
        L.append(f"- {el}")
    L += grid_lines(rep["plate"])
    L.append("")
    L.append("## 配置" + ("（座標は画素格子に丸めた後の値）" if rep["plate"].get("mode") == "composite" else ""))
    L.append("")
    L.append("| 物体 | 部品 | x [mm] | y [mm] | 回転 [°] | 本体の X 範囲 | 本体の Y 範囲 |")
    L.append("|---|---|---:|---:|---:|---|---|")
    for o in rep["plate"]["layout"]:
        b = o.get("bounds")
        bx = f"{b[0]:.2f}〜{b[2]:.2f}" if b else "-"
        by = f"{b[1]:.2f}〜{b[3]:.2f}" if b else "-"
        L.append(f"| {o['name']} | {o['part']} | {o['x']:.2f} | {o['y']:.2f} | {o['rot_deg']:.0f} | {bx} | {by} |")
    L.append("")
    L.append("## 部品ごとの計画（サポート点）")
    L.append("")
    L.append("必要本数 = 密度(島の年齢) × その層の島の断面積。計画は累積（減らない）。「不足」は候補が尽きて置けなかった本数の最大。")
    L.append("")
    L += parts_table(rep["parts"])
    L.append("")
    for p in rep["parts"]:
        L.append(f"### {p['part']} の島")
        L.append("")
        L += island_plan_table(p, s.get("bands") or [])
        L.append("")
    L += template_lines(rep.get("templates"))
    if rep.get("verification"):
        v = rep["verification"]
        m = v["measurement"]
        L.append("## 実測（スライス結果）" + ("（型の層画像を配置位置へコピーして合成したプレート）" if rep.get("templates") else ""))
        L.append("")
        L.append(f"- 層数: サポートあり {m['layers_with']}、サポートなし {m['layers_bodies']}、積層 {m['layer_height']} mm、"
                 f"実測の浮かせ高さ {m['elevation_measured_mm']:.2f} mm")
        L.append(f"- 接触点: 実測 {m['contacts']} 箇所（計画 {v['planned_total']} 本、立った計画点 {v['stood_total']} 本、"
                 f"計画外の接触 {v['unmatched_contacts']} 箇所）")
        L.append(f"- 本体間隔: 実測 {_f(m['min_body_gap_mm'])} mm（サポート込み {_f(m['min_gap_with_supports_mm'])} mm、参考）、"
                 f"余白 {_f(m['min_margin_mm'])} mm、本体の連結成分 {m['body_components']} 個")
        cl = clearance_measure_line(v)
        if cl:
            L.append(f"- {cl}")
        L.append(f"- 空の層: {len(m['empty_layers'])} 枚、1 層目 {'空' if m['first_layer_empty'] else 'OK'}")
        km = keepout_measure_line(m)
        if km:
            L.append(f"- {km}")
        xl = exposure_measure_line(m, rep["placement_rule"].get("max_exposure_pct"))
        if xl:
            L.append(f"- {xl}")
        sl = support_measure_line(m)
        if sl:
            L.append(f"- {sl}")
        L.append(f"- 検査時間: {m['seconds']:.0f} 秒、試行 {len(rep['attempts'])} 回")
        L.append("")
        if rep.get("templates"):
            L.append("本数の検査は型（上の表）で行い、プレートでは再実施しない（全コピー同一）。プレートでは露光率・中央帯・間隔・余白・空の層・足を合成画像で見る。")
        else:
            L.append("判定: 島ごとに全層で「立った計画点の累積 ≥ 必要本数 − 許容差」（許容差 = 必要本数 × tolerance_pct、最低 1 本。必要 1 本以上なら最低 1 本は立つ）。")
            L.append("")
            L += verification_table(v["objects"], s.get("bands") or [])
        L.append("")
        if v["settings_diff"]:
            L.append("### SL1 内の設定の食い違い")
            for k, d in v["settings_diff"].items():
                L.append(f"- {k}: {d['got']}（期待 {d['want']}）")
            L.append("")
    L.append("## 試行")
    L.append("")
    for a in rep["attempts"]:
        if a.get("composite"):
            L.append(f"- 合成 {a.get('slice_seconds', 0):.0f} 秒、検査 {a.get('verify_seconds', 0):.0f} 秒、判定 {'OK' if a.get('ok') else 'NG'}")
            continue
        L.append(f"- 試行 {a['attempt']}: スライス {a.get('slice_seconds', 0):.0f} 秒、検査 {a.get('verify_seconds', 0):.0f} 秒、"
                 f"判定 {'OK' if a.get('ok') else 'NG'}、立たなかった点 {a.get('failed_points', 0)}、置き直し {a.get('replaced', 0)}、"
                 f"置き直せず元の位置のまま {a.get('unplaceable', a.get('dropped', 0))}")
    L.append("")
    t = rep["timing"]
    L.append(f"合計時間: {t['total_seconds']:.0f} 秒（計画 {t['plan_seconds']:.0f} 秒"
             + (f"、型 {sum((x.get('timing') or {}).get('seconds', 0) for x in (rep.get('templates') or {}).values()):.0f} 秒" if rep.get("templates") else "")
             + (f"、合成 {t['compose_seconds']:.0f} 秒" if t.get("compose_seconds") is not None else "") + "）")
    L.append("")
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(L))


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
