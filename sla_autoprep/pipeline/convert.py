"""UVtoolsCmd による SL1 → Klipper (Mono) zip の変換（`convert <in>.sl1 KlipperFile <out>.zip`。出力ファイル名は必須で、`auto` では Klipper にならないので形式を明示する）。"""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .versions import uvtools_cmd


@dataclass
class ConvertResult:
    output: str
    seconds: float
    command: list[str]
    log_path: str
    bytes: int


def convert_to_klipper(sl1: str | os.PathLike, out_zip: str | os.PathLike, log_path: str | os.PathLike | None = None,
                       cmd: str | None = None) -> ConvertResult:
    sl1, out_zip = Path(sl1), Path(out_zip)
    if not sl1.is_file():
        raise FileNotFoundError(f"SL1 が無い: {sl1}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    log_path = Path(log_path) if log_path else out_zip.with_name(out_zip.name + ".log")
    argv = [cmd or uvtools_cmd(), "--no-progress", "convert", str(sl1), "KlipperFile", str(out_zip)]  # --no-progress は convert より前
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, errors="replace")
    with open(log_path, "w", encoding="utf8") as f:
        f.write("$ " + " ".join(argv) + "\n\n" + (r.stdout or "") + "\n" + (r.stderr or ""))
    if r.returncode != 0 or not out_zip.is_file():
        raise RuntimeError(f"UVtoolsCmd convert 失敗（終了コード {r.returncode}、ログ {log_path}）:\n"
                           + ((r.stdout or "") + (r.stderr or ""))[-1500:])
    return ConvertResult(output=str(out_zip), seconds=time.time() - t0, command=argv, log_path=str(log_path),
                         bytes=out_zip.stat().st_size)
