"""統合 CLI。

  python -m sla_autoprep run --job /data/in/job.toml [--out DIR/NAME] [--clean]
  python -m sla_autoprep run --out out/job a.stl b.stl:3 [--rules config/rules.toml] [--postprocess config/postprocess.toml] [--clean]
  python -m sla_autoprep run ... --erode 2     # 後処理の Erode を 2 px に。サポートは prep が同じだけ太らせて打ち消す
  python -m sla_autoprep versions

流れ: prep（3MF → SL1 → 検査）→ 検査 OK のプレートだけ UVtoolsCmd convert → postprocess → <out>/<job>_pk.zip ＋ <job>_pk_report.md/.json。
検査 NG のプレートは zip を出力しない。終了コード 0 = 全プレート OK。
"""
from __future__ import annotations

import argparse
import json
import sys


def _cmd_run(a) -> int:
    from .pipeline import JobError, job_from_args, load_job, run_job

    try:
        if a.job:
            if a.stl:
                raise JobError("--job と STL の直接指定は同時に使えない")
            spec = load_job(a.job, out_override=a.out, rules_override=a.rules, postprocess_override=a.postprocess,
                            workers_override=a.workers, erode_override=a.erode)
        else:
            if not a.out:
                raise JobError("--job か --out のどちらかが要る")
            spec = job_from_args(a.out, a.stl, rules=a.rules, postprocess=a.postprocess, workers=a.workers, erode=a.erode)
    except JobError as e:
        print(f"ジョブ設定エラー: {e}", file=sys.stderr)
        return 2
    res = run_job(spec, clean=a.clean)
    return res.exit_code


def _cmd_versions(a) -> int:
    from .pipeline.versions import tool_versions, uvtools_version
    from .prep.config import SlicerCfg
    from .prep.slicer import slicer_version

    d = dict(prusa_slicer=slicer_version(SlicerCfg()), uvtools=uvtools_version(), tool=tool_versions(include_files=a.files))
    print(json.dumps(d, ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sla_autoprep", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="STL 群＋ジョブ設定 → プリンタ用 zip ＋ 検査レポート")
    r.add_argument("stl", nargs="*", help="file.stl または file.stl:個数（--job を使わないとき）")
    r.add_argument("--job", help="ジョブ設定 TOML（例 config/job.example.toml）")
    r.add_argument("--out", help="出力ディレクトリ＋ベース名（例 out/job → out/job_p1.zip）。--job の out_dir/name より優先")
    r.add_argument("--rules", help="prep の設定（既定 config/rules.toml、--job なら job.toml の rules）")
    r.add_argument("--postprocess", help="後処理の設定（既定 config/postprocess.toml、--job なら job.toml の postprocess）")
    r.add_argument("--workers", "-j", type=int, help="後処理の並列数（0 = CPU 数）")
    r.add_argument("--clean", action="store_true", help="中間ファイル（<out>/work/<job>/）を最後に削除する")
    r.add_argument("--erode", type=int, metavar="N", help="後処理の Erode [px]（既定: job.toml の erode → postprocess.toml の [image.erode]、どちらも無ければ 1）。"
                   "サポートは同じだけ太らせて Erode 後の太さを変えない（モデルだけ縮む）")
    r.set_defaults(func=_cmd_run)
    v = sub.add_parser("versions", help="使う PrusaSlicer / UVtools / 本ツールの版を表示")
    v.add_argument("--files", action="store_true", help="ソースファイルごとのハッシュも出す")
    v.set_defaults(func=_cmd_versions)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
