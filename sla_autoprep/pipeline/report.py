"""統合レポート（プレートごとの JSON / Markdown と、ジョブのまとめ JSON）。

prep の検査レポート（本数・密度・最小間隔・試行）、使った版、変換、後処理の summary を 1 つにまとめる。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

from ..prep.report import clearance_measure_line, exposure_measure_line, exposure_plan_line, gap_rule_line, grid_lines, keepout_measure_line, keepout_rule_line, parts_table, rule_line, support_measure_line, support_shape_line, template_lines, verification_table   # 表示は prep 側と共用


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def write_json(path: str | Path, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, default=_default)
        f.write("\n")


def _f(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isinf(v) or math.isnan(v):
            return "-"
        return f"{v:.{nd}f}"
    return str(v)


def _mb(n) -> str:
    return "-" if n is None else f"{n / 1e6:.1f} MB"


def prep_excerpt(prep_rep: dict | None) -> dict | None:
    """prep の検査レポート（*_report.json）から、統合レポートに載せる部分を抜き出す（接触点の座標など大きな配列は除く）。"""
    if not prep_rep:
        return None
    out = dict(
        ok=prep_rep.get("ok"), reasons=prep_rep.get("reasons", []), warnings=prep_rep.get("warnings", []),
        versions=prep_rep.get("versions"), support_rule=prep_rep.get("support_rule"), placement_rule=prep_rep.get("placement_rule"),
        plate=prep_rep.get("plate"), parts=[{k: v for k, v in p.items() if k != "island_table"} for p in prep_rep.get("parts", [])],
        attempts=prep_rep.get("attempts", []), timing=prep_rep.get("timing", {}),
    )
    v = prep_rep.get("verification")
    if v:
        m = dict(v.get("measurement", {}))
        m.pop("contact_points", None)
        m["empty_layers"] = len(m.get("empty_layers", []) or [])
        out["verification"] = dict(
            measurement=m, objects=v.get("objects", []), planned_total=v.get("planned_total"), stood_total=v.get("stood_total"),
            unmatched_contacts=v.get("unmatched_contacts"), settings_ok=v.get("settings_ok"), settings_diff=v.get("settings_diff"),
            failed_points={k: len(x) for k, x in (v.get("failed_points") or {}).items()},
            copy_clearance=v.get("copy_clearance"),      # コピー同士の干渉（サポートと他の本体の距離）
        )
    else:
        out["verification"] = None
    tpls = prep_rep.get("templates")
    if tpls:
        out["templates"] = {k: {kk: vv for kk, vv in t.items() if kk not in ("points", "meta")} for k, t in tpls.items()}
    return out


def write_markdown(path: str | Path, rep: dict) -> None:
    L: list[str] = []
    pl = rep["plate"]
    ok = pl["ok"]
    L.append(f"# {rep['job']['name']} プレート {pl['index']}（{pl['name']}）")
    L.append("")
    L.append(f"- 作成: {rep['generated']}")
    if ok:
        L.append(f"- 判定: **OK** → 出力 `{pl['output_zip']}`（{_mb(pl.get('output_zip_bytes'))}）")
    else:
        L.append(f"- 判定: **NG**（{pl.get('stage_label', '')}。プリンタ用 zip は出力しない）")
    for r in pl.get("reasons", []):
        L.append(f"  - NG: {r}")
    for w in pl.get("warnings", []):
        L.append(f"  - 注意: {w}")
    j = rep["job"]
    L.append(f"- 入力: " + "、".join(f"`{p['file']}` ×{p['count']}" for p in j["parts"]) + (f"（ジョブ設定 `{j['source']}`）" if j.get("source") else ""))
    v = rep["versions"]
    L.append(f"- PrusaSlicer: {v.get('prusa_slicer')}")
    L.append(f"- UVtools: {v.get('uvtools')}")
    L.append(f"- 本ツール: {v['tool']['label']}")
    c = v.get("config", {})
    L.append("- 設定: " + "、".join(f"{k} `{d['path']}`（sha256 {d['sha256']}）" for k, d in c.items() if d))
    L.append("")
    p = rep.get("prep")
    if p:
        s, pr = p.get("support_rule") or {}, p.get("placement_rule") or {}
        L.append("## 配置・本数（prep）")
        L.append("")
        if s:
            L.append("- " + rule_line(s))
            if s.get("shape"):
                L.append("- " + support_shape_line(s["shape"]))
        if pr:
            L.append("- " + gap_rule_line(pr, p.get("plate")))
            kl = keepout_rule_line(pr)
            if kl:
                L.append(f"- {kl}、計画上の本体から帯（余裕込み）までの距離 {_f((p.get('plate') or {}).get('planned_min_keepout_mm'))} mm")
            el = exposure_plan_line(p.get("plate") or {})
            if el:
                L.append(f"- {el}")
        if p.get("plate"):
            pp = p["plate"]
            L.append(f"- プレート: {pp['bed_mm'][0]}×{pp['bed_mm'][1]} mm、物体 {len(pp['layout'])} 個、"
                     f"計画上の本体間隔 {_f(pp['planned_min_gap_mm'])} mm、余白 {_f(pp['planned_min_margin_mm'])} mm")
            L += grid_lines(pp)
        L.append("")
        if p.get("parts"):
            L += parts_table(p["parts"])
            L.append("")
        L += [("### " + x[3:]) if x.startswith("## ") else x for x in template_lines(p.get("templates"))]
        ver = p.get("verification")
        if ver:
            m = ver["measurement"]
            L.append("### 実測（スライス結果）" + ("（型の層画像を合成したプレート。本数は型で検査、全コピー同一）" if p.get("templates") else ""))
            L.append("")
            L.append(f"- 層数: サポートあり {m.get('layers_with')}、サポートなし {m.get('layers_bodies')}、積層 {m.get('layer_height')} mm、"
                     f"実測の浮かせ高さ {_f(m.get('elevation_measured_mm'))} mm")
            L.append(f"- 接触点: 実測 {m.get('contacts')} 箇所（計画 {ver.get('planned_total')} 本、立った計画点 {ver.get('stood_total')} 本、"
                     f"計画外の接触 {ver.get('unmatched_contacts')} 箇所）")
            L.append(f"- 最小間隔: 本体間 {_f(m.get('min_body_gap_mm'))} mm（サポート込み {_f(m.get('min_gap_with_supports_mm'))} mm、参考）、"
                     f"余白 {_f(m.get('min_margin_mm'))} mm、本体の連結成分 {m.get('body_components')} 個")
            cl = clearance_measure_line(ver)
            if cl:
                L.append(f"- {cl}")
            L.append(f"- 空の層: {m.get('empty_layers')} 枚、1 層目 {'空' if m.get('first_layer_empty') else 'OK'}、"
                     f"SL1 内のサポート設定 {'一致' if ver.get('settings_ok') else '不一致'}")
            km = keepout_measure_line(m)
            if km:
                L.append(f"- {km}")
            xl = exposure_measure_line(m, (pr or {}).get("max_exposure_pct"))
            if xl:
                L.append(f"- {xl}")
            sl = support_measure_line(m)
            if sl:
                L.append(f"- {sl}")
            L.append("")
            if not p.get("templates"):
                L += verification_table(ver.get("objects", []), s.get("bands") or [])
            L.append("")
        if p.get("attempts"):
            L.append("- 試行: " + "、".join(
                f"{a['attempt']}: {'OK' if a.get('ok') else 'NG'}（立たなかった点 {a.get('failed_points', 0)}、置き直し {a.get('replaced', 0)}、"
                f"置き直せず {a.get('unplaceable', a.get('dropped', 0))}）" for a in p["attempts"]))
            L.append("")
    cv = rep.get("convert")
    if cv:
        L.append("## 変換（UVtoolsCmd convert → KlipperFile）")
        L.append("")
        L.append(f"- `{cv['output']}`（{_mb(cv['bytes'])}、{cv['seconds']:.0f} 秒）")
        L.append("")
    ps = rep.get("postprocess")
    if ps:
        L.append("## 後処理（postprocess）")
        L.append("")
        L.append(f"- 層数 {ps['layer_count']}、解像度 {ps['resolution'][0]}×{ps['resolution'][1]}、改行 {ps['newline']}、設定 `{ps.get('config')}`")
        L.append(f"- 画像処理した層 {ps['image_layers_processed']}、露光を設定した層 {ps['exposure_layers_set']}、待機を設定した層 {ps['wait_layers_set']}")
        er = ps.get("erode")
        L.append(f"- Erode {er['px']} px（層 {er['start_layer']}〜{'最終層' if er['end_layer'] < 0 else er['end_layer']}）" if er else "- Erode なし")
        L.append(f"- 分割: M1400 を {ps['split_lines']} 行に分割（層 0 は {ps['layer0_segments']} 分割）、M73 更新 {ps['m73_updated']} 行、"
                 f"時間増減 {ps['total_delta_s']:+.1f} 秒")
        dr = ps.get("drain")
        if dr:
            L.append(f"- 引き抜き（{dr['before']} の前）: Z{dr['start_z_mm']:g} → Z{dr['end_z_mm']:g}（液面 {dr['resin_level_mm']:g} ± {dr['resin_level_tol_mm']:g} mm ＋ 余裕 "
                     f"{dr['clear_margin_mm']:g} mm = {dr['distance_mm']:g} mm を {dr['step_mm']:g} mm × {dr['steps']} 回、F{dr['speed']:g} ＋ 1 回ごとに {dr['pause_ms'] / 1000:g} 秒停止）、"
                     f"液切り {dr['drip_s']:g} 秒、計 {dr['total_ms'] / 60000:.1f} 分（時間増減に含む）")
        if ps.get("header_changed"):
            L.append("- ヘッダ: " + "、".join(f"{k} → {v}" for k, v in ps["header_changed"].items()))
        if ps.get("exposures_ms_first_layers"):
            L.append("- 先頭の層の露光 [ms]: " + ", ".join(str(x) for x in ps["exposures_ms_first_layers"][:12]) + " …")
        for w in ps.get("warnings", []):
            L.append(f"  - 警告: {w}")
        L.append(f"- 所要: 画像 {ps['seconds_images']} 秒 / 合計 {ps['seconds_total']} 秒（並列 {ps['workers']}）")
        L.append("")
    t = rep.get("timing", {})
    L.append("## 時間・中間ファイル")
    L.append("")
    L.append(f"- prep {_f(t.get('prep_seconds'), 0)} 秒、変換 {_f(t.get('convert_seconds'), 0)} 秒、後処理 {_f(t.get('postprocess_seconds'), 0)} 秒、"
             f"プレート合計 {_f(t.get('plate_seconds'), 0)} 秒")
    w = rep.get("work", {})
    if w:
        L.append(f"- 中間ファイル: `{w.get('dir')}`" + ("（--clean で削除済み）" if w.get("cleaned") else ""))
        if w.get("prep_report"):
            L.append(f"- prep の検査レポート: `{w['prep_report']}`")
    L.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(L))
