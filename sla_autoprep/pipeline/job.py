"""ジョブ設定（job.toml）とコマンドライン指定の読み込み。

job.toml（例: config/job.example.toml）
  [job]
  name = "job"                 # 出力のベース名 → <out_dir>/job_p1.zip, job_p1_report.md
  out_dir = "../out"           # 省略時は job.toml の 1 つ上の out/（/data/in/job.toml → /data/out）
  rules = "config/rules.toml"  # 省略時はリポジトリの config/rules.toml
  postprocess = "config/postprocess.toml"
  workers = 0                  # 後処理の並列数（省略時は postprocess.toml の run.workers）
  erode = 2                    # 後処理の Erode [px]（省略時は postprocess.toml の [image.erode]）。サポートは prep が同じだけ太らせて打ち消す
  [[parts]]
  file = "a.stl"               # job.toml からの相対パス（絶対パスも可）
  count = 2

相対パスの解決順: job.toml のディレクトリ → 現在ディレクトリ → リポジトリ直下（このパッケージの 1 つ上）。
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RULES = "config/rules.toml"
DEFAULT_POSTPROCESS = "config/postprocess.toml"


class JobError(ValueError):
    pass


@dataclass
class JobSpec:
    name: str
    out_dir: Path
    parts: list[tuple[Path, int]]          # (STL, 個数)
    rules: Path
    postprocess: Path
    source: Path | None = None             # job.toml（コマンドライン指定なら None）
    workers: int | None = None             # 後処理の並列数（None なら postprocess.toml の値）
    erode: int | None = None               # 後処理の Erode [px]（None なら postprocess.toml の値。run_job が決めて prep と後処理に渡す）
    extra: dict = field(default_factory=dict)

    @property
    def out_base(self) -> Path:
        return self.out_dir / self.name

    def prep_specs(self) -> list[str]:
        """prep の引数形式（file.stl:count）。"""
        return [f"{p}:{n}" for p, n in self.parts]

    def to_dict(self) -> dict:
        return dict(name=self.name, out_dir=str(self.out_dir), source=str(self.source) if self.source else None,
                    rules=str(self.rules), postprocess=str(self.postprocess), workers=self.workers, erode=self.erode,
                    parts=[dict(file=str(p), count=n) for p, n in self.parts])


def resolve_path(path: str | os.PathLike, bases: list[Path], must_exist: bool = True) -> Path:
    """相対パスを bases の順に探す。見つからなければ最初の base 基準のパスを返す（must_exist なら JobError）。"""
    p = Path(path).expanduser()
    if p.is_absolute():
        if must_exist and not p.exists():
            raise JobError(f"ファイルが見つからない: {p}")
        return p
    for b in bases:
        cand = (b / p)
        if cand.exists():
            return cand.resolve()
    if must_exist:
        raise JobError(f"ファイルが見つからない: {p}（探した場所: {', '.join(str(b) for b in bases)}）")
    return (bases[0] / p).resolve()


def parse_part_spec(spec: str) -> tuple[str, int]:
    """'file.stl' または 'file.stl:個数'。"""
    path, sep, cnt = spec.rpartition(":")
    if sep and cnt.isdigit() and path:
        n = int(cnt)
    else:
        path, n = spec, 1
    if n < 1:
        raise JobError(f"個数は 1 以上: {spec}")
    return path, n


def _search_bases(job_dir: Path | None) -> list[Path]:
    bases = []
    if job_dir is not None:
        bases.append(job_dir)
    bases += [Path.cwd(), REPO_ROOT]
    return bases


def check_erode(v, where: str) -> int | None:
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
        raise JobError(f"{where} は 0 以上の整数（Erode の px）: {v!r}")
    return v


def load_job(path: str | os.PathLike, out_override: str | None = None, rules_override: str | None = None,
             postprocess_override: str | None = None, workers_override: int | None = None,
             erode_override: int | None = None) -> JobSpec:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise JobError(f"ジョブ設定が見つからない: {p}")
    with open(p, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - {"job", "parts"}
    if unknown:
        raise JobError(f"{p.name}: 不明な節 {sorted(unknown)}（使えるのは [job] と [[parts]]）")
    job = raw.get("job", {})
    if not isinstance(job, dict):
        raise JobError(f"{p.name}: [job] は表（table）で書く")
    unknown = set(job) - {"name", "out_dir", "rules", "postprocess", "workers", "erode"}
    if unknown:
        raise JobError(f"{p.name}: [job] に不明な項目 {sorted(unknown)}")
    bases = _search_bases(p.parent)
    name = str(job.get("name") or p.stem)
    if "/" in name or "\\" in name or name in (".", ".."):
        raise JobError(f"{p.name}: job.name にパス区切りは使えない: {name!r}")
    if out_override:
        out_dir = Path(out_override).expanduser()
        out_dir, name = out_dir.parent.resolve(), out_dir.name
    elif job.get("out_dir"):
        out_dir = resolve_path(str(job["out_dir"]), [p.parent], must_exist=False)
    else:
        out_dir = (p.parent.parent / "out").resolve()
    rules = resolve_path(rules_override or str(job.get("rules") or DEFAULT_RULES), bases)
    post = resolve_path(postprocess_override or str(job.get("postprocess") or DEFAULT_POSTPROCESS), bases)
    workers = workers_override if workers_override is not None else job.get("workers")
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers < 0):
        raise JobError(f"{p.name}: job.workers は 0 以上の整数（0 = CPU 数）")
    erode = check_erode(erode_override, "--erode") if erode_override is not None else check_erode(job.get("erode"), f"{p.name}: job.erode")
    parts_raw = raw.get("parts", [])
    if not isinstance(parts_raw, list) or not parts_raw:
        raise JobError(f"{p.name}: [[parts]] が無い（STL を 1 つ以上書く）")
    parts: list[tuple[Path, int]] = []
    for i, it in enumerate(parts_raw, start=1):
        if not isinstance(it, dict) or "file" not in it:
            raise JobError(f"{p.name}: parts[{i}] に file が無い")
        unknown = set(it) - {"file", "count"}
        if unknown:
            raise JobError(f"{p.name}: parts[{i}] に不明な項目 {sorted(unknown)}")
        cnt = it.get("count", 1)
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
            raise JobError(f"{p.name}: parts[{i}].count は 1 以上の整数: {cnt!r}")
        stl = resolve_path(str(it["file"]), [p.parent, Path.cwd()])
        parts.append((stl, cnt))
    return JobSpec(name=name, out_dir=out_dir, parts=parts, rules=rules, postprocess=post, source=p, workers=workers, erode=erode)


def job_from_args(out: str, specs: list[str], rules: str | None = None, postprocess: str | None = None,
                  workers: int | None = None, erode: int | None = None) -> JobSpec:
    """--out out/job a.stl b.stl:3 の形から JobSpec を作る。"""
    if not specs:
        raise JobError("STL が指定されていない（file.stl または file.stl:個数）")
    out_path = Path(out).expanduser()
    if not out_path.name or out_path.name in (".", ".."):
        raise JobError(f"--out は出力ディレクトリ＋ベース名（例 out/job）: {out!r}")
    bases = [Path.cwd(), REPO_ROOT]
    parts = []
    for s in specs:
        path, n = parse_part_spec(s)
        parts.append((resolve_path(path, [Path.cwd()]), n))
    return JobSpec(
        name=out_path.name, out_dir=out_path.parent.resolve(), parts=parts,
        rules=resolve_path(rules or DEFAULT_RULES, bases), postprocess=resolve_path(postprocess or DEFAULT_POSTPROCESS, bases),
        source=None, workers=workers, erode=check_erode(erode, "--erode"),
    )
