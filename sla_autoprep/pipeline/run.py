"""統合の流れ。

  prep（3MF → SL1 → 検査）→ 検査 OK のプレートだけ UVtoolsCmd convert（KlipperFile）→ postprocess → <out>/<job>_pk.zip
  各プレートに <out>/<job>_pk_report.md / .json、ジョブ全体に <out>/<job>_summary.json。
  中間ファイル（3MF、SL1、変換直後の zip、prep のレポート）は <out>/work/<job>/ に残す（clean=True で削除）。

- 検査 NG のプレートは zip を出力しない（前回の zip が残っていれば消す）。NG 理由はレポートと標準出力に出す。
- 終了コード 0 = 全プレート OK で zip を出力した。
- prep / postprocess の内部は呼ぶだけで変更しない（prep は __main__.main() を呼び、書き出された JSON を読む）。
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

from .convert import ConvertResult, convert_to_klipper
from .job import JobSpec
from .report import now, prep_excerpt, write_json, write_markdown
from .versions import file_sha256, tool_versions, uvtools_version

Log = Callable[[str], None]


@dataclass
class PlateResult:
    name: str
    index: int
    ok: bool
    stage: str                      # "done" | "prep_ng" | "prep_unverified" | "convert_error" | "postprocess_error"
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    output_zip: str | None = None
    output_zip_bytes: int | None = None
    report_json: str | None = None
    report_md: str | None = None
    prep_report: dict | None = None
    convert: dict | None = None
    postprocess: dict | None = None
    timing: dict = field(default_factory=dict)

    @property
    def stage_label(self) -> str:
        return {"done": "完了", "prep_ng": "検査 NG", "prep_unverified": "未検査", "convert_error": "変換で失敗",
                "postprocess_error": "後処理で失敗"}.get(self.stage, self.stage)


@dataclass
class JobResult:
    spec: JobSpec
    ok: bool
    plates: list[PlateResult]
    summary_json: str | None
    error: str | None = None
    seconds: float = 0.0
    work_dir: str | None = None
    cleaned: bool = False

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 1


# ----------------------------------------------------------------------------------------------- 各段の既定実装

def run_prep(spec: JobSpec, work_base: Path, log: Log) -> dict:
    """prep の CLI を同じプロセスで呼び、<work_base>_summary.json を返す。"""
    from ..prep.__main__ import main as prep_main

    argv = ["--config", str(spec.rules), "--out", str(work_base), *(["--erode", str(spec.erode)] if spec.erode is not None else []),
            *spec.prep_specs()]
    log("[prep] python -m sla_autoprep.prep " + " ".join(argv))
    try:
        rc = prep_main(argv)
    except SystemExit as e:  # parse_specs の sys.exit("STL が見つからない: …") など
        if isinstance(e.code, str):
            raise RuntimeError(f"prep が中断した: {e.code}") from None
        rc = int(e.code or 0)
    summary_path = work_base.with_name(work_base.name + "_summary.json")
    if not summary_path.is_file():
        raise RuntimeError(f"prep がまとめを書かなかった（終了コード {rc}）: {summary_path}")
    with open(summary_path, encoding="utf8") as f:
        summary = json.load(f)
    summary["exit_code"] = rc
    return summary


def run_postprocess(raw_zip: Path, out_zip: Path, cfg_path: Path, workers: int | None, log: Log, erode: int | None = None) -> dict:
    from ..postprocess import load_config, run, with_erode

    cfg = load_config(cfg_path)
    if erode is not None:
        cfg = with_erode(cfg, erode)
    summary = run(raw_zip, out_zip, cfg, workers=workers, log=lambda s: log("[postprocess] " + s))
    return asdict(summary)


def _postprocess_erode(cfg_path: Path) -> int | None:
    """postprocess.toml の Erode [px]（読めなければ None。設定の不備は後処理の段で報告する）。"""
    try:
        from ..postprocess import effective_erode, load_config
        return effective_erode(load_config(cfg_path))
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------------------------- 本体

def _config_hashes(spec: JobSpec, prep_versions: dict | None) -> dict:
    d = {"rules": spec.rules, "postprocess": spec.postprocess}
    if prep_versions:
        for k in ("printer_ini", "print_ini"):
            if prep_versions.get(k):
                d[k] = Path(prep_versions[k])
    try:
        from ..postprocess import load_config
        cfg = load_config(spec.postprocess)
        if cfg.image.enabled and cfg.image.mask.enabled and cfg.image.mask.path:
            d["mask"] = cfg.image.mask.path
    except Exception:  # noqa: BLE001 - 設定の不備は後処理の段で報告する
        pass
    return {k: dict(path=str(p), sha256=file_sha256(p)) for k, p in d.items()}


def run_job(spec: JobSpec, clean: bool = False, log: Log | None = None, *, prep=None, convert=None, postprocess=None) -> JobResult:
    """prep / convert / postprocess は差し替え可能（テスト用）。None ならこのモジュールの run_prep / convert_to_klipper / run_postprocess。"""
    prep = prep or run_prep
    convert = convert or convert_to_klipper
    postprocess = postprocess or run_postprocess
    say: Log = log or (lambda s: print(s, flush=True))
    t_job = time.perf_counter()
    out_dir = spec.out_dir
    work_dir = out_dir / "work" / spec.name
    work_dir.mkdir(parents=True, exist_ok=True)
    work_base = work_dir / spec.name
    say(f"[job] {spec.name}: 部品 {sum(n for _, n in spec.parts)} 個（{len(spec.parts)} 種）→ {out_dir}（中間 {work_dir}）")
    # Erode: 指定が無ければ postprocess.toml の値。prep（サポートを同じだけ太らせる）と後処理に同じ値を渡す
    if spec.erode is None:
        spec = replace(spec, erode=_postprocess_erode(spec.postprocess))
    if spec.erode is not None:
        say(f"[job] 後処理の Erode {spec.erode} px（サポートは prep が Erode に合わせて太らせる）")

    tool = tool_versions()
    uv_ver = uvtools_version()
    versions_common = dict(uvtools=uv_ver, tool=tool)
    result = JobResult(spec=spec, ok=False, plates=[], summary_json=None, work_dir=str(work_dir))

    # 1. prep（全プレート。検査まで）
    t0 = time.perf_counter()
    try:
        prep_summary = prep(spec, work_base, say)
    except Exception as e:  # noqa: BLE001 - スライス失敗などはジョブのエラーとして記録し、zip は出さない
        tb = traceback.format_exc()
        result.error = f"prep で失敗: {type(e).__name__}: {e}"
        say(f"[job] NG: {result.error}")
        say(tb.rstrip())
        result.seconds = time.perf_counter() - t_job
        result.summary_json = str(out_dir / f"{spec.name}_summary.json")
        write_json(result.summary_json, dict(generated=now(), job=spec.to_dict(), ok=False, error=result.error, traceback=tb,
                                             plates=[], versions=versions_common, total_seconds=result.seconds))
        return result
    prep_seconds = time.perf_counter() - t0
    prusa_ver = prep_summary.get("prusa_slicer")
    versions_common["prusa_slicer"] = prusa_ver

    # 2. プレートごとに 変換 → 後処理（検査 OK のときだけ）
    all_ok = True
    for pi, ps in enumerate(prep_summary.get("plates", []), start=1):
        t_plate = time.perf_counter()
        name = ps.get("plate") or f"{spec.name}_p{pi}"
        base = work_dir / name
        prep_rep = None
        prep_report_path = base.with_name(base.name + "_report.json")
        if prep_report_path.is_file():
            with open(prep_report_path, encoding="utf8") as f:
                prep_rep = json.load(f)
        final_zip = out_dir / f"{name}.zip"
        if final_zip.exists():
            final_zip.unlink()  # 前回の出力を残さない（NG なら zip は無い状態にする）
        pr = PlateResult(name=name, index=pi, ok=False, stage="done", prep_report=prep_rep)
        pr.reasons = list(ps.get("reasons") or (prep_rep or {}).get("reasons") or [])
        pr.warnings = list((prep_rep or {}).get("warnings") or [])
        pr.timing["prep_seconds"] = ps.get("seconds") or (prep_rep or {}).get("timing", {}).get("plate_seconds")
        ok = ps.get("ok")
        if ok is None:
            pr.stage = "prep_unverified"
            pr.reasons.append("検査が行われていない（prep の判定が未検査）")
        elif not ok:
            pr.stage = "prep_ng"
            if not pr.reasons:
                pr.reasons.append("prep の検査が NG（理由は prep のレポート参照）")
        if pr.stage == "done":
            sl1 = base.with_suffix(".sl1")
            raw_zip = base.with_name(base.name + "_raw.zip")
            try:
                say(f"[convert] {name}: {sl1.name} → {raw_zip.name}")
                t1 = time.perf_counter()
                cv: ConvertResult = convert(sl1, raw_zip, base.with_name(base.name + "_convert.log"))
                pr.convert = asdict(cv)
                pr.timing["convert_seconds"] = time.perf_counter() - t1
                say(f"[convert] {name}: {cv.bytes / 1e6:.1f} MB、{cv.seconds:.0f} 秒")
            except Exception as e:  # noqa: BLE001
                pr.stage, pr.reasons = "convert_error", pr.reasons + [f"UVtoolsCmd convert で失敗: {type(e).__name__}: {e}"]
        if pr.stage == "done":
            try:
                t1 = time.perf_counter()
                pr.postprocess = postprocess(Path(pr.convert["output"]), final_zip, spec.postprocess, spec.workers, say, erode=spec.erode)
                pr.timing["postprocess_seconds"] = time.perf_counter() - t1
                if not final_zip.is_file():
                    raise RuntimeError(f"後処理の出力が無い: {final_zip}")
                pr.ok, pr.output_zip, pr.output_zip_bytes = True, str(final_zip), final_zip.stat().st_size
                pr.warnings += [f"後処理: {w}" for w in (pr.postprocess.get("warnings") or [])]
            except Exception as e:  # noqa: BLE001
                pr.stage, pr.reasons = "postprocess_error", pr.reasons + [f"後処理で失敗: {type(e).__name__}: {e}"]
                if final_zip.exists():
                    final_zip.unlink()
        # プレート合計 = prep のプレート時間（スライス＋検査）＋ 変換 ＋ 後処理
        pr.timing["plate_seconds"] = (pr.timing.get("prep_seconds") or 0) + (time.perf_counter() - t_plate)
        all_ok &= pr.ok

        # レポート
        rep = dict(
            generated=now(), job=spec.to_dict(),
            plate=dict(name=name, index=pi, ok=pr.ok, stage=pr.stage, stage_label=pr.stage_label, output_zip=pr.output_zip,
                       output_zip_bytes=pr.output_zip_bytes, reasons=pr.reasons, warnings=pr.warnings),
            versions=dict(**versions_common, config=_config_hashes(spec, (prep_rep or {}).get("versions"))),
            prep=prep_excerpt(prep_rep), convert=pr.convert, postprocess=pr.postprocess, timing=pr.timing,
            work=dict(dir=str(work_dir), cleaned=clean, prep_report=str(prep_report_path) if prep_rep else None,
                      sl1=str(base.with_suffix(".sl1")), threemf=str(base.with_suffix(".3mf"))),
        )
        pr.report_json = str(out_dir / f"{name}_report.json")
        pr.report_md = str(out_dir / f"{name}_report.md")
        write_json(pr.report_json, rep)
        write_markdown(pr.report_md, rep)
        if pr.ok:
            say(f"[done] {name}: OK → {final_zip}（{pr.output_zip_bytes / 1e6:.1f} MB）、レポート {pr.report_md}")
        else:
            say(f"[done] {name}: NG（{pr.stage_label}）。zip は出力しない。レポート {pr.report_md}")
            for r in pr.reasons:
                say(f"   NG: {r}")
        result.plates.append(pr)

    if not result.plates:
        all_ok = False
        result.error = "prep がプレートを 1 枚も作らなかった"
        say(f"[job] NG: {result.error}")

    # 3. 中間ファイルの削除
    if clean:
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            work_dir.parent.rmdir()  # work/ が空なら消す
        except OSError:
            pass
        result.cleaned = True
        say(f"[clean] {work_dir} を削除")

    result.ok = all_ok
    result.seconds = time.perf_counter() - t_job
    result.summary_json = str(out_dir / f"{spec.name}_summary.json")
    write_json(result.summary_json, dict(
        generated=now(), job=spec.to_dict(), ok=result.ok, error=result.error,
        plates=[dict(plate=p.name, index=p.index, ok=p.ok, stage=p.stage, reasons=p.reasons, output_zip=p.output_zip,
                     output_zip_bytes=p.output_zip_bytes, report_md=p.report_md, report_json=p.report_json, timing=p.timing)
                for p in result.plates],
        versions=dict(prusa_slicer=prusa_ver, uvtools=uv_ver, tool={k: v for k, v in tool.items() if k != "files"}),
        prep_seconds=prep_seconds, total_seconds=result.seconds, work_dir=str(work_dir), cleaned=result.cleaned,
    ))
    n_ok = sum(p.ok for p in result.plates)
    say(f"[job] {spec.name}: {'OK' if result.ok else 'NG'}（{n_ok}/{len(result.plates)} プレート出力、{result.seconds:.0f} 秒）→ {result.summary_json}")
    return result
