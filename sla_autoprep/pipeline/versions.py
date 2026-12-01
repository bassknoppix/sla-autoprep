"""使った版の記録（レポートに残す）。

- PrusaSlicer: `prusa-slicer --help` の 1 行目（prep.slicer.slicer_version）。
- UVtools: `UVtoolsCmd --core-version`（`--version` は UVtoolsCmd 自体のアセンブリ版 2.2.0 を返すので使わない）。
- 本ツール: git の無い環境でも分かるよう、__version__ ＋ sla_autoprep/**/*.py の内容ハッシュ（sha256 の先頭 12 桁）。
- 設定: rules / postprocess / printer.ini / print.ini / マスクの sha256（先頭 12 桁）。
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from .. import __version__

PACKAGE_DIR = Path(__file__).resolve().parent.parent


def uvtools_cmd() -> str:
    return os.environ.get("UVTOOLS_CMD", "UVtoolsCmd")


def uvtools_version(cmd: str | None = None) -> str:
    try:
        r = subprocess.run([cmd or uvtools_cmd(), "--core-version"], capture_output=True, text=True, timeout=120)
        out = (r.stdout or r.stderr).strip().splitlines()
        return out[-1].strip() if out else "unknown"
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unknown ({e})"


def file_sha256(path: str | os.PathLike, digits: int = 12) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:digits]
    except OSError:
        return None


def source_hashes() -> tuple[str, dict[str, str]]:
    """sla_autoprep 配下の .py を相対パス順に連結した sha256（先頭 12 桁）と、ファイルごとの sha256。"""
    files = sorted(p for p in PACKAGE_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    h = hashlib.sha256()
    per_file: dict[str, str] = {}
    for p in files:
        rel = p.relative_to(PACKAGE_DIR.parent).as_posix()
        data = p.read_bytes()
        h.update(rel.encode("utf8") + b"\0" + data + b"\0")
        per_file[rel] = hashlib.sha256(data).hexdigest()[:12]
    return h.hexdigest()[:12], per_file


def tool_versions(include_files: bool = True) -> dict:
    digest, per_file = source_hashes()
    d = dict(version=__version__, sources_sha256=digest, label=f"sla_autoprep {__version__} (sources {digest})")
    if include_files:
        d["files"] = per_file
    return d
