"""統合 CLI のジョブ設定（job.toml）と STL 指定の読み込み。外部プログラムは呼ばない。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from sla_autoprep.pipeline.job import REPO_ROOT, JobError, job_from_args, load_job, parse_part_spec
from tests.conftest import ROOT


def test_parse_part_spec():
    assert parse_part_spec("a.stl") == ("a.stl", 1)
    assert parse_part_spec("a.stl:3") == ("a.stl", 3)
    assert parse_part_spec("dir/部品 名.stl:12") == ("dir/部品 名.stl", 12)
    assert parse_part_spec("a:b.stl") == ("a:b.stl", 1)  # 末尾が数字でなければ個数ではない
    with pytest.raises(JobError):
        parse_part_spec("a.stl:0")


def test_repo_root_is_repository():
    assert Path(REPO_ROOT) == Path(ROOT)
    assert (REPO_ROOT / "config" / "rules.toml").is_file()


def _write_job(tmp_path: Path, body: str, name: str = "job.toml") -> Path:
    d = tmp_path / "in"
    d.mkdir(exist_ok=True)
    (d / "block.stl").write_bytes(b"solid x\nendsolid x\n")
    (d / "ブロック.stl").write_bytes(b"solid x\nendsolid x\n")
    p = d / name
    p.write_text(body, encoding="utf8")
    return p


def test_load_job_defaults(tmp_path: Path):
    p = _write_job(tmp_path, '[job]\nname = "j1"\n[[parts]]\nfile = "block.stl"\ncount = 2\n[[parts]]\nfile = "ブロック.stl"\n')
    spec = load_job(p)
    assert spec.name == "j1"
    assert spec.out_dir == (tmp_path / "out").resolve()            # 省略時は job.toml の 1 つ上の out/
    assert spec.rules == (REPO_ROOT / "config" / "rules.toml").resolve()
    assert spec.postprocess == (REPO_ROOT / "config" / "postprocess.toml").resolve()
    assert spec.parts == [((tmp_path / "in" / "block.stl").resolve(), 2), ((tmp_path / "in" / "ブロック.stl").resolve(), 1)]
    assert spec.workers is None and spec.erode is None              # Erode の既定は postprocess.toml（run_job が決める）
    assert spec.out_base == (tmp_path / "out" / "j1").resolve()
    assert spec.prep_specs() == [f"{(tmp_path / 'in' / 'block.stl').resolve()}:2", f"{(tmp_path / 'in' / 'ブロック.stl').resolve()}:1"]
    d = spec.to_dict()
    assert d["name"] == "j1" and d["parts"][0]["count"] == 2 and d["source"] == str(p.resolve())


def test_load_job_explicit_and_overrides(tmp_path: Path):
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "r.toml").write_text("[placement]\ngap_mm = 2.0\n", encoding="utf8")
    (tmp_path / "cfg" / "pp.toml").write_text("[image]\nenabled = false\n", encoding="utf8")
    p = _write_job(tmp_path, '[job]\nname = "j2"\nout_dir = "../result"\nrules = "../cfg/r.toml"\npostprocess = "../cfg/pp.toml"\nworkers = 4\n'
                             'erode = 2\n[[parts]]\nfile = "block.stl"\n')
    spec = load_job(p)
    assert spec.out_dir == (tmp_path / "result").resolve()
    assert spec.rules == (tmp_path / "cfg" / "r.toml").resolve() and spec.postprocess == (tmp_path / "cfg" / "pp.toml").resolve()
    assert spec.workers == 4 and spec.parts[0][1] == 1 and spec.erode == 2 and spec.to_dict()["erode"] == 2
    spec2 = load_job(p, out_override=str(tmp_path / "o2" / "name2"), workers_override=0,
                     rules_override=str(REPO_ROOT / "config" / "rules.toml"), erode_override=1)
    assert spec2.erode == 1                                          # --erode が job.toml より優先
    assert spec2.name == "name2" and spec2.out_dir == (tmp_path / "o2").resolve()
    assert spec2.workers == 0 and spec2.rules == (REPO_ROOT / "config" / "rules.toml").resolve()


def test_load_job_name_defaults_to_file_stem(tmp_path: Path):
    p = _write_job(tmp_path, '[[parts]]\nfile = "block.stl"\n', name="夜間ジョブ.toml")
    assert load_job(p).name == "夜間ジョブ"


@pytest.mark.parametrize("body, msg", [
    ('[job]\nname = "x"\n', "parts"),
    ('[[parts]]\nfile = "nothere.stl"\n', "見つからない"),
    ('[[parts]]\nfile = "block.stl"\ncount = 0\n', "count"),
    ('[[parts]]\ncount = 1\n', "file"),
    ('[[parts]]\nfile = "block.stl"\nqty = 1\n', "不明"),
    ('[job]\nname = "a/b"\n[[parts]]\nfile = "block.stl"\n', "区切り"),
    ('[job]\nfoo = 1\n[[parts]]\nfile = "block.stl"\n', "不明"),
    ('[other]\n[[parts]]\nfile = "block.stl"\n', "不明な節"),
    ('[job]\nrules = "no/such/rules.toml"\n[[parts]]\nfile = "block.stl"\n', "見つからない"),
    ('[job]\nworkers = -1\n[[parts]]\nfile = "block.stl"\n', "workers"),
    ('[job]\nerode = -1\n[[parts]]\nfile = "block.stl"\n', "erode"),
    ('[job]\nerode = 1.5\n[[parts]]\nfile = "block.stl"\n', "erode"),
])
def test_load_job_errors(tmp_path: Path, body, msg):
    p = _write_job(tmp_path, body)
    with pytest.raises(JobError, match=msg):
        load_job(p)


def test_load_job_missing_file(tmp_path: Path):
    with pytest.raises(JobError):
        load_job(tmp_path / "none.toml")


def test_job_from_args(tmp_path: Path, monkeypatch):
    (tmp_path / "a.stl").write_bytes(b"solid a\nendsolid a\n")
    monkeypatch.chdir(tmp_path)
    spec = job_from_args("out/job", ["a.stl:3", str(tmp_path / "a.stl")])
    assert spec.name == "job" and spec.out_dir == (tmp_path / "out").resolve()
    assert spec.parts == [((tmp_path / "a.stl").resolve(), 3), ((tmp_path / "a.stl").resolve(), 1)]
    assert spec.rules == (REPO_ROOT / "config" / "rules.toml").resolve()  # cwd に無ければリポジトリ直下
    assert spec.source is None
    with pytest.raises(JobError):
        job_from_args("out/job", [])
    with pytest.raises(JobError):
        job_from_args("out/job", ["missing.stl"])
    with pytest.raises(JobError):
        job_from_args(".", ["a.stl"])


def test_example_job_toml_loads(tmp_path: Path):
    """config/job.example.toml は in/ にダミー STL を置けばそのまま読める。"""
    src = (REPO_ROOT / "config" / "job.example.toml").read_text(encoding="utf8")
    d = tmp_path / "in"
    d.mkdir()
    for n in ("block", "knob", "bracket_tilt", "ring"):
        (d / f"{n}.stl").write_bytes(b"solid\nendsolid\n")
    (d / "job.toml").write_text(src, encoding="utf8")
    spec = load_job(d / "job.toml")
    assert spec.name == "job" and spec.out_dir == (tmp_path / "out").resolve()
    assert [(p.name, n) for p, n in spec.parts] == [("block.stl", 2), ("knob.stl", 3), ("bracket_tilt.stl", 2), ("ring.stl", 3)]
    assert spec.rules.name == "rules.toml" and spec.postprocess.name == "postprocess.toml"
