"""CLI: python -m sla_autoprep.postprocess --config config/postprocess.toml in.zip out.zip"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config, with_erode
from .pipeline import run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m sla_autoprep.postprocess",
        description="UVtools の Klipper (Mono) zip を設定ファイルどおりに後処理する（Erode → マスク → 露光/待機/リフト → 段階 Dilate → M1400 分割 → 終了時の引き抜き）。",
    )
    ap.add_argument("input", help="入力 zip（UVtoolsCmd convert ... KlipperFile の出力）")
    ap.add_argument("output", help="出力 zip（入力と同じ構造）")
    ap.add_argument("--config", "-c", required=True, help="設定 TOML（例 config/postprocess.toml）")
    ap.add_argument("--workers", "-j", type=int, default=None, help="並列数（既定: 設定の run.workers、0 なら CPU 数）")
    ap.add_argument("--summary", help="処理結果の JSON を書き出すパス")
    ap.add_argument("--quiet", "-q", action="store_true", help="進捗を出さない")
    ap.add_argument("--erode", type=int, default=None, metavar="N", help="Erode の回数 [px]（既定: 設定の [image.erode] iterations）。"
                    "サポートの補正は prep 側（python -m sla_autoprep run --erode N なら両方に渡る）")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
        if args.erode is not None:
            cfg = with_erode(cfg, args.erode)
    except (ConfigError, OSError) as e:
        print(f"設定エラー: {e}", file=sys.stderr)
        return 2
    log = (lambda s: None) if args.quiet else (lambda s: print(s, file=sys.stderr, flush=True))
    try:
        summary = run(args.input, args.output, cfg, workers=args.workers, log=log)
    except Exception as e:  # noqa: BLE001 - CLI の最終防衛線
        print(f"エラー: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if args.summary:
        Path(args.summary).write_text(summary.to_json() + "\n", encoding="utf-8")
    elif not args.quiet:
        print(summary.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
