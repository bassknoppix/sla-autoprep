"""プリンタへのアップロード（sla_autoprep.upload）のテスト。

- 設定・パスの対応（コンテナの /data・/work → WSL）・まとめから送る zip を選ぶ・zip の中身の確認
- 流れ（事前確認 → rsync → 展開）を ssh / rsync を差し替えて確かめる（同名・印刷中・空き容量・確認だけ）
- プリンタ側のスクリプト（REMOTE_SH）を手元の sh で実際に動かす。ssh の代わりに一時ディレクトリをホームにして実行し、
  Moonraker は print_stats と metascan だけ返す小さな HTTP サーバーで代用する（unzip / curl / python3 が無ければ skip）
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from sla_autoprep import upload as up

LAYERS = 5


def make_klipper_zip(path: Path, layers: int = LAYERS, gcode: str = "job_p1_raw.gcode", missing: int = 0, extra: dict | None = None) -> Path:
    """UVtools の Klipper zip と同じ並び（.klipper、gcode、1.png〜、preview）。missing 枚の層画像を抜く。"""
    lines = [";LayerCount:%d" % layers] + [f'M1451 F"{i}.png";Show image' for i in range(1, layers + 1)]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(".klipper", "")
        z.writestr(gcode, "\n".join(lines) + "\n")
        for i in range(1, layers + 1 - missing):
            z.writestr(f"{i}.png", b"png%d" % i)
        z.writestr("preview.png", b"p")
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return path


# ----------------------------------------------------------------------------------------------- 設定・入力

def test_config_file_matches_defaults():
    assert up.load_config() == up.UploadCfg()


@pytest.mark.parametrize("body, msg", [
    ("[upload]\nhost2 = 'x'\n", "不明な項目"),
    ("[other]\n", "不明な節"),
    ("[upload]\nkeep_zip = 1\n", "keep_zip"),
    ("[upload]\nconnect_timeout_s = true\n", "connect_timeout_s"),
    ("[upload]\nsubdir = '../x'\n", "subdir"),
    ("[upload]\nsubdir = '/abs'\n", "subdir"),
    ("[upload]\nhost = ''\n", "host"),
])
def test_config_errors(tmp_path, body, msg):
    p = tmp_path / "u.toml"
    p.write_text(body, encoding="utf8")
    with pytest.raises(up.UploadError, match=msg):
        up.load_config(p)


def test_host_path(monkeypatch):
    monkeypatch.setenv("SLA_DATA_DIR", "/mnt/c/x/sla")
    assert up.host_path("/data/out/a_p1.zip") == Path("/mnt/c/x/sla/out/a_p1.zip")
    assert up.host_path("/work/out/b.zip") == up.REPO_ROOT / "out" / "b.zip"
    assert up.host_path("/database/a.zip") == Path("/database/a.zip")    # /data で始まるだけの別パスは直さない
    assert up.host_path("rel/a.zip") == Path("rel/a.zip")
    monkeypatch.setenv("SLA_DATA_DIR", "")                               # run.sh と同じ: 空なら /data はマウントしない
    assert up.host_path("/data/out/a.zip") == Path("/data/out/a.zip")


def test_data_dir_from_env_then_local_env(tmp_path, monkeypatch):
    """/data のマウント元: 環境変数 SLA_DATA_DIR（空でも優先）→ docker/local.env（git 管理外）→ 無し（docker/run.sh と同じ）。"""
    env = tmp_path / "local.env"
    monkeypatch.setattr(up, "LOCAL_ENV", env)
    monkeypatch.delenv("SLA_DATA_DIR", raising=False)
    assert up.data_dir() == "" and up.host_path("/data/out/a.zip") == Path("/data/out/a.zip")      # どちらも無ければマウントしない
    env.write_text("# コメント\n\nOTHER=1\nSLA_DATA_DIR=/mnt/c/old\nexport SLA_DATA_DIR = \"/mnt/c/Users/x/Documents/sla autoprep\"\n", encoding="utf8")
    assert up.read_local_env() == {"OTHER": "1", "SLA_DATA_DIR": "/mnt/c/Users/x/Documents/sla autoprep"}   # 最後の行、引用符と export は外す
    assert up.host_path("/data/out/a.zip") == Path("/mnt/c/Users/x/Documents/sla autoprep/out/a.zip")
    monkeypatch.setenv("SLA_DATA_DIR", "/mnt/d/sla")
    assert up.data_dir() == "/mnt/d/sla"
    monkeypatch.setenv("SLA_DATA_DIR", "")                               # 空の環境変数は「マウントしない」の指定（local.env は見ない）
    assert up.data_dir() == ""


def test_run_sh_reads_local_env(tmp_path):
    """docker/run.sh も同じ順で /data のマウント元を決める（docker を偽物にして引数を見る）。"""
    if not shutil.which("sh") or not shutil.which("sed"):
        pytest.skip("sh / sed が無い")
    root = tmp_path / "repo"
    (root / "docker").mkdir(parents=True)
    shutil.copy2(up.REPO_ROOT / "docker" / "run.sh", root / "docker" / "run.sh")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker").write_text('#!/bin/sh\necho "$@"\n', encoding="utf8")
    (fake / "docker").chmod(0o755)
    data = tmp_path / "データ dir"
    data.mkdir()

    def run(**extra):
        env = {k: v for k, v in os.environ.items() if k != "SLA_DATA_DIR"}
        env.update(PATH=f"{fake}{os.pathsep}{env.get('PATH', '')}", **extra)
        r = subprocess.run(["sh", str(root / "docker" / "run.sh"), "true"], env=env, text=True, capture_output=True, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr
        return r.stdout
    assert ":/data" not in run()                                          # local.env も環境変数も無い
    (root / "docker" / "local.env").write_text(f"# 手元\nSLA_DATA_DIR='{data}'\n", encoding="utf8")
    assert f"{data}:/data" in run()
    assert ":/data" not in run(SLA_DATA_DIR="")
    assert f"{tmp_path}:/data" in run(SLA_DATA_DIR=str(tmp_path))
    (root / "docker" / "local.env").write_text("SLA_DATA_DIR=/無いフォルダ\n", encoding="utf8")
    assert ":/data" not in run()                                          # 無いフォルダは警告だけ


def test_zips_from_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("SLA_DATA_DIR", str(tmp_path))
    s = tmp_path / "out" / "job_summary.json"
    s.parent.mkdir()
    s.write_text(json.dumps(dict(ok=False, error=None, plates=[
        dict(plate="job_p1", ok=True, stage="done", output_zip="/data/out/job_p1.zip"),
        dict(plate="job_p2", ok=False, stage="prep_ng", output_zip=None),
    ])), encoding="utf8")
    zips, skipped = up.zips_from_summary("/data/out/job_summary.json")
    assert zips == [tmp_path / "out" / "job_p1.zip"]
    assert len(skipped) == 1 and "job_p2" in skipped[0]


def test_inspect_zip_ok(tmp_path):
    zc = up.inspect_zip(make_klipper_zip(tmp_path / "日本語_p1.zip"))
    assert (zc.name, zc.gcode, zc.layers, zc.files) == ("日本語_p1", "job_p1_raw.gcode", LAYERS, LAYERS + 3)


@pytest.mark.parametrize("kw, msg", [
    (dict(missing=1), "層画像が zip に無い"),
    (dict(extra={"b.gcode": "x"}), "gcode が 1 つではない"),
    (dict(extra={"sub/1.png": b"x"}), "フォルダ"),
])
def test_inspect_zip_errors(tmp_path, kw, msg):
    with pytest.raises(up.UploadError, match=msg):
        up.inspect_zip(make_klipper_zip(tmp_path / "a.zip", **kw))


def test_inspect_zip_not_zip(tmp_path):
    p = tmp_path / "a.zip"
    p.write_bytes(b"not a zip")
    with pytest.raises(up.UploadError, match="zip として読めない"):
        up.inspect_zip(p)


# ----------------------------------------------------------------------------------------------- 流れ（ssh / rsync を差し替え）

class FakeRunner:
    """check の答えを決めておき、呼ばれたコマンドを記録する。"""

    def __init__(self, check: str, install: str = "installed=x\nfiles=9\nmeta=ok\nmeta_layers=5\nmeta_time=3600.0\n"):
        self.check, self.install, self.calls = check, install, []

    def __call__(self, cmd):
        if cmd[0] == "rsync":
            self.calls.append(("rsync", cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        argv = shlex.split(cmd[-1])        # sh -c <script> sh <mode> <root> <rel> ...
        assert argv[:2] == ["sh", "-c"] and argv[2] == up.REMOTE_SH
        mode = argv[4]
        self.calls.append((mode, argv[4:]))
        return subprocess.CompletedProcess(cmd, 0, self.check if mode == "check" else self.install, "")


def run_fake(tmp_path, check, **cfg):
    fr = FakeRunner(check)
    u = up.Uploader(up.UploadCfg(**cfg), runner=fr)
    return u.upload(make_klipper_zip(tmp_path / "job_p1.zip")), fr


def test_flow_new(tmp_path):
    r, fr = run_fake(tmp_path, "exists=0\nprint=idle\nfree_kb=999999\n", subdir="tests")
    assert r.ok and not r.replaced and r.dest == "printer_data/gcodes/tests/job_p1"
    assert [c[0] for c in fr.calls] == ["check", "rsync", "install"]
    mode, root, rel, staging, moon, replace, keep, expect, gcode, settle = fr.calls[2][1]
    assert (root, rel, replace, keep, expect, gcode) == ("printer_data/gcodes", "tests/job_p1", "0", "1", str(LAYERS + 3), "job_p1_raw.gcode")
    rs = fr.calls[1][1]
    assert rs[-1] == "sla-printer:printer_data/.sla_autoprep_staging/job_p1.zip" and "BatchMode=yes" in rs[rs.index("-e") + 1]
    assert r.meta_layers == LAYERS and r.meta_time_s == 3600.0 and not r.warnings


@pytest.mark.parametrize("check, cfg, msg", [
    ("exists=1\nprint=idle\nfree_kb=999999\n", {}, "同名のフォルダ"),
    ("exists=1\nprint=busy\nfree_kb=999999\n", dict(replace=True), "印刷の状態: busy"),
    ("exists=1\nprint=unknown\nfree_kb=999999\n", dict(replace=True), "印刷の状態: unknown"),
    ("exists=0\nprint=idle\nfree_kb=0\n", {}, "空き容量"),
    ("error=プリンタに unzip が無い\n", {}, "unzip"),
])
def test_flow_stops_before_sending(tmp_path, check, cfg, msg):
    r, fr = run_fake(tmp_path, check, **cfg)
    assert not r.ok and msg in r.error
    assert [c[0] for c in fr.calls] == ["check"]      # 送らない


def test_flow_replace_and_dry_run(tmp_path):
    r, fr = run_fake(tmp_path, "exists=1\nprint=idle\nfree_kb=999999\n", replace=True)
    assert r.ok and r.replaced and fr.calls[2][1][5] == "1"
    fr = FakeRunner("exists=0\nprint=idle\nfree_kb=999999\n")
    r = up.Uploader(up.UploadCfg(), runner=fr).upload(make_klipper_zip(tmp_path / "d.zip"), dry_run=True)
    assert r.ok and r.dry_run and [c[0] for c in fr.calls] == ["check"]


def test_flow_meta_warning(tmp_path):
    fr = FakeRunner("exists=0\nprint=idle\nfree_kb=999999\n", install="installed=x\nfiles=9\nmeta=URLError: refused\n")
    r = up.Uploader(up.UploadCfg(), runner=fr).upload(make_klipper_zip(tmp_path / "a.zip"))
    assert r.ok and len(r.warnings) == 1 and "メタデータ" in r.warnings[0]


def test_ssh_failure(tmp_path):
    def runner(cmd):
        return subprocess.CompletedProcess(cmd, 255, "", "ssh: connect to host x port 22: No route to host")
    r = up.Uploader(up.UploadCfg(), runner=runner).upload(make_klipper_zip(tmp_path / "a.zip"))
    assert not r.ok and "ssh で接続できない" in r.error


# ----------------------------------------------------------------------------------------------- プリンタ側のスクリプトを手元で動かす

needs_tools = pytest.mark.skipif(not all(shutil.which(t) for t in ("sh", "unzip", "curl", "python3")),
                                 reason="unzip / curl / python3 が無い")


class Moonraker:
    """print_stats と metascan だけ返す。state / filename は試験ごとに書き換える。"""

    def __init__(self):
        self.state, self.filename, self.scans = "standby", "", []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, d, code=200):
                b = json.dumps(d).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self._send({"result": {"status": {"print_stats": {"state": outer.state, "filename": outer.filename}}}})

            def do_POST(self):
                fn = parse_qs(urlparse(self.path).query)["filename"][0]
                outer.scans.append(fn)
                self._send({"result": {"layer_count": LAYERS, "estimated_time": 1234.5, "filename": fn}})

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def printer(tmp_path):
    """一時ディレクトリをプリンタのホームにする。ssh → 手元の sh（cwd = ホーム）、rsync → コピー。"""
    home = tmp_path / "home"
    (home / "printer_data" / "gcodes").mkdir(parents=True)
    moon = Moonraker()

    def runner(cmd):
        if cmd[0] == "rsync":
            dst = home / cmd[-1].split(":", 1)[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cmd[-2], dst)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        assert cmd[0] == "ssh"
        return subprocess.run(["sh", "-c", cmd[-1]], cwd=home, stdin=subprocess.DEVNULL, text=True, capture_output=True)

    def make(**cfg):
        return up.Uploader(up.UploadCfg(moonraker_url=moon.url, **cfg), runner=runner, settle_s=0)

    yield home, moon, make
    moon.close()


@needs_tools
def test_remote_install_and_replace(tmp_path, printer):
    home, moon, make = printer
    z = make_klipper_zip(tmp_path / "試験_p1.zip")
    r = make(subdir="tests").upload(z)
    assert r.ok, r.error
    dest = home / "printer_data" / "gcodes" / "tests" / "試験_p1"
    names = sorted(p.name for p in dest.iterdir())
    assert names == sorted([".klipper", "job_p1_raw.gcode", "preview.png", "試験_p1.zip"] + [f"{i}.png" for i in range(1, LAYERS + 1)])
    assert r.files == LAYERS + 4 and r.meta_layers == LAYERS and r.meta_time_s == 1234.5 and not r.warnings
    assert moon.scans == ["tests/試験_p1/job_p1_raw.gcode"]
    assert all((p.stat().st_mode & 0o777) == 0o644 for p in dest.iterdir())
    assert list((home / "printer_data" / ".sla_autoprep_staging").iterdir()) == []      # 作業場所に何も残さない

    # 同名: replace なしは止まる
    r = make(subdir="tests").upload(z)
    assert not r.ok and "同名のフォルダ" in r.error

    # 印刷中（このフォルダの gcode）は置き換えない。別のフォルダの印刷中なら置き換える
    (dest / "marker").write_text("old")
    moon.state, moon.filename = "printing", "tests/試験_p1/job_p1_raw.gcode"
    r = make(subdir="tests", replace=True).upload(z)
    assert not r.ok and "busy" in r.error and (dest / "marker").exists()
    moon.state, moon.filename = "paused", "tests/試験_p1/job_p1_raw.gcode"
    assert "busy" in make(subdir="tests", replace=True).upload(z).error
    moon.state, moon.filename = "printing", "tests/試験_p10/x.gcode"           # 名前の前方一致だけで busy にしない
    r = make(subdir="tests", replace=True).upload(z)
    assert r.ok and r.replaced and not (dest / "marker").exists()
    assert list((home / "printer_data" / ".sla_autoprep_staging").iterdir()) == []


@needs_tools
def test_remote_unknown_print_state(tmp_path, printer):
    home, moon, make = printer
    z = make_klipper_zip(tmp_path / "a_p1.zip")
    assert make().upload(z).ok
    moon.close()                                     # Moonraker が応答しない → 状態不明 → 置き換えない
    r = make(replace=True).upload(z)
    assert not r.ok and "unknown" in r.error


@needs_tools
def test_remote_broken_transfer_cleans_staging(tmp_path, printer):
    home, moon, make = printer
    z = make_klipper_zip(tmp_path / "a_p1.zip")
    u = make(keep_zip=False)
    good = u.runner

    def truncating(cmd):                              # 送信で壊れた（途中で切れた）ことにする
        r = good(cmd)
        if cmd[0] == "rsync":
            dst = home / cmd[-1].split(":", 1)[1]
            dst.write_bytes(dst.read_bytes()[:100])
        return r
    u.runner = truncating
    r = u.upload(z)
    assert not r.ok and "unzip -t" in r.error
    assert not (home / "printer_data" / "gcodes" / "tests" / "a_p1").exists()
    assert list((home / "printer_data" / ".sla_autoprep_staging").iterdir()) == []
    r = make(keep_zip=False).upload(z)                 # 送り直せば入る。keep_zip = false なら zip は残さない
    assert r.ok and r.files == LAYERS + 3
    assert r.dest == "printer_data/gcodes/tests/a_p1" and (home / r.dest / "job_p1_raw.gcode").is_file()   # 既定の subdir = tests
    r = make(subdir="").upload(z)                      # 空なら gcodes 直下
    assert r.ok and (home / "printer_data" / "gcodes" / "a_p1" / "a_p1.zip").is_file()


# ----------------------------------------------------------------------------------------------- 生成の前の事前確認

def test_job_base_name_matches_run(tmp_path, monkeypatch):
    """ベース名は run（pipeline/job.py の load_job / job_from_args）と同じ規則: --out の最後 → [job] name → job.toml のファイル名。"""
    from sla_autoprep.pipeline.job import job_from_args, load_job

    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.stl").write_text("solid a\nendsolid a\n")
    named = tmp_path / "in" / "job.toml"
    named.write_text('[job]\nname = "job_24"\n[[parts]]\nfile = "a.stl"\ncount = 2\n', encoding="utf8")
    unnamed = tmp_path / "in" / "試験.toml"
    unnamed.write_text('[[parts]]\nfile = "a.stl"\n', encoding="utf8")
    for job, out in ((named, None), (unnamed, None), (named, "out/別名"), (unnamed, "/data/out/x")):
        assert up.job_base_name(str(job), out) == load_job(job, out_override=out).name, (job, out)
    assert up.job_base_name(None, "out/直接") == job_from_args("out/直接", [str(tmp_path / "in" / "a.stl")]).name
    monkeypatch.setenv("SLA_DATA_DIR", str(tmp_path))                  # コンテナのパスのまま渡せる
    assert up.job_base_name("/data/in/job.toml") == "job_24"
    with pytest.raises(up.UploadError, match="見つからない"):
        up.job_base_name("/data/in/無い.toml")
    with pytest.raises(up.UploadError, match="--job か --out"):
        up.job_base_name()


class PlatesRunner:
    """plates の答えを決めておく（"plate=<状態> <フォルダ>" の行）。呼ばれた引数を記録する。"""

    def __init__(self, out: str = "", rc: int = 0, err: str = ""):
        self.out, self.rc, self.err, self.calls = out, rc, err, []

    def __call__(self, cmd):
        argv = shlex.split(cmd[-1])
        self.calls.append(argv[4:])
        return subprocess.CompletedProcess(cmd, self.rc, self.out, self.err)


@pytest.mark.parametrize("out, cfg, rc, msg", [
    ("", {}, 0, "同名のフォルダなし"),
    ("plate=idle job_p1\nplate=idle job_p2\n", {}, 1, "同名のフォルダがある: job_p1, job_p2"),
    ("plate=idle job_p1\nplate=idle job_p2\n", dict(replace=True), 0, "置き換える: job_p1, job_p2"),
    ("plate=idle job_p1\nplate=busy job_p2\n", dict(replace=True), 1, "印刷中・一時停止中なので置き換えられない: job_p2"),
    ("plate=unknown job_p1\n", dict(replace=True), 3, "印刷の状態が取れない"),
    ("plate=busy job_p1\n", {}, 1, "同名のフォルダがある"),           # replace なしなら印刷の状態に依らず止める
])
def test_precheck(capsys, out, cfg, rc, msg):
    pr = PlatesRunner(out)
    assert up.precheck(up.Uploader(up.UploadCfg(**cfg), runner=pr), "job") == rc
    assert msg in capsys.readouterr().out
    mode, root, rel = pr.calls[0][:3]
    assert (mode, root, rel) == ("plates", "printer_data/gcodes", "tests/job")


def test_precheck_ssh_failure_and_order(capsys):
    pr = PlatesRunner(rc=255, err="ssh: connect to host x port 22: No route to host")
    assert up.precheck(up.Uploader(up.UploadCfg(), runner=pr), "job") == 3
    assert "ssh で接続できない" in capsys.readouterr().out
    u = up.Uploader(up.UploadCfg(subdir=""), runner=PlatesRunner("plate=idle j_p10\nplate=idle j_p2\nplate=idle j_p1\n"))
    assert [f for f, _ in u.existing_plates("j")] == ["j_p1", "j_p2", "j_p10"]     # 番号順
    assert u.runner.calls[0][2] == "j"                                               # subdir 空なら gcodes 直下


def test_main_precheck(tmp_path, monkeypatch, capsys):
    job = tmp_path / "job.toml"
    job.write_text('[job]\nname = "n"\n', encoding="utf8")
    seen = []
    monkeypatch.setattr(up.Uploader, "existing_plates", lambda self, base: seen.append((base, self.cfg.subdir, self.cfg.replace)) or [("n_p1", "idle")])
    assert up.main(["--precheck", "--job", str(job)]) == 1
    assert up.main(["--precheck", "--job", str(job), "--replace", "--subdir", ""]) == 0
    assert up.main(["--precheck", "--out", "/data/out/m", "--job", str(job)]) == 1          # --out の名前が優先
    assert seen == [("n", "tests", False), ("n", "", True), ("m", "tests", False)]
    for argv in (["--precheck"], ["--precheck", "--job", str(job), "a.zip"], ["--job", str(job)]):
        assert up.main(argv) == 2, argv


@needs_tools
def test_remote_plates(tmp_path, printer):
    """プリンタ側の plates: <ベース名>_p<番号> のフォルダだけを返す（番号でないもの・ファイル・別の名前・別の置き場所は除く）。印刷の状態はフォルダごと。"""
    home, moon, make = printer
    g = home / "printer_data" / "gcodes"
    for d in ("tests/試験_p1", "tests/試験_p2", "tests/試験_p10", "tests/試験_pa", "tests/試験_p", "tests/試験x_p1", "tests/x試験_p1", "試験_p3"):
        (g / d).mkdir(parents=True)
    (g / "tests" / "試験_p4").write_text("ファイル")
    moon.state, moon.filename = "printing", "tests/試験_p2/job_p2_raw.gcode"
    assert make(subdir="tests").existing_plates("試験") == [("試験_p1", "idle"), ("試験_p2", "busy"), ("試験_p10", "idle")]
    assert make(subdir="").existing_plates("試験") == [("試験_p3", "idle")]
    assert make(subdir="無い").existing_plates("試験") == []              # 置き場所のフォルダがまだ無い
    moon.close()
    assert make(subdir="tests").existing_plates("試験")[0] == ("試験_p1", "unknown")


# ----------------------------------------------------------------------------------------------- docker/run_and_upload.sh の引数の振り分け

FAKE_RUN_SH = """#!/bin/sh
python3 -c 'import json, os, sys; open(os.environ["FAKE_LOG"], "a").write(json.dumps(["run.sh"] + sys.argv[1:]) + "\\n")' "$@"
echo "[job] fake → /data/out/x_summary.json"
exit ${FAKE_RUN_RC:-0}
"""
FAKE_UPLOAD = """import json, os, sys
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(["upload"] + sys.argv[1:]) + "\\n")
sys.exit(int(os.environ.get("FAKE_PRE_RC" if "--precheck" in sys.argv else "FAKE_UP_RC", "0")))
"""


@pytest.fixture
def wrapper(tmp_path):
    """run_and_upload.sh を一時ディレクトリに置き、docker/run.sh と sla_autoprep.upload を偽物にする（呼ばれた引数を記録）。"""
    if not shutil.which("bash"):
        pytest.skip("bash が無い")
    root = tmp_path / "repo"
    (root / "docker").mkdir(parents=True)
    (root / "sla_autoprep").mkdir()
    shutil.copy2(up.REPO_ROOT / "docker" / "run_and_upload.sh", root / "docker" / "run_and_upload.sh")
    (root / "docker" / "run.sh").write_text(FAKE_RUN_SH, encoding="utf8")
    (root / "docker" / "run.sh").chmod(0o755)
    (root / "sla_autoprep" / "__init__.py").write_text("", encoding="utf8")
    (root / "sla_autoprep" / "upload.py").write_text(FAKE_UPLOAD, encoding="utf8")
    log = tmp_path / "calls.jsonl"

    def run(*args, pre_rc=0, run_rc=0, up_rc=0):
        if log.exists():
            log.unlink()
        env = {**os.environ, "FAKE_LOG": str(log), "FAKE_PRE_RC": str(pre_rc), "FAKE_RUN_RC": str(run_rc), "FAKE_UP_RC": str(up_rc)}
        r = subprocess.run(["bash", str(root / "docker" / "run_and_upload.sh"), *args], env=env, text=True, capture_output=True, cwd=tmp_path)
        calls = [json.loads(l) for l in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
        return r, calls
    return run


def test_wrapper_routes_upload_options_without_dashdash(wrapper):
    r, calls = wrapper("--job", "/data/in/job.toml", "--replace")
    assert r.returncode == 0, r.stderr
    assert calls == [
        ["upload", "--precheck", "--job", "/data/in/job.toml", "--replace"],
        ["run.sh", "python", "-m", "sla_autoprep", "run", "--job", "/data/in/job.toml"],
        ["upload", "--summary", "/data/out/x_summary.json", "--replace"],
    ]


def test_wrapper_mixed_and_legacy_dashdash(wrapper):
    r, calls = wrapper("--out=/data/out/n", "/data/in/a.stl:2", "--subdir", "", "--clean", "--dry-run", "--", "--host", "h")
    assert r.returncode == 0, r.stderr
    assert calls[0] == ["upload", "--precheck", "--out=/data/out/n", "--subdir", "", "--dry-run", "--host", "h"]
    assert calls[1] == ["run.sh", "python", "-m", "sla_autoprep", "run", "--out=/data/out/n", "/data/in/a.stl:2", "--clean"]
    assert calls[2] == ["upload", "--summary", "/data/out/x_summary.json", "--subdir", "", "--dry-run", "--host", "h"]


@pytest.mark.parametrize("pre_rc", [1, 2])
def test_wrapper_stops_before_run(wrapper, pre_rc):
    r, calls = wrapper("--job", "/data/in/job.toml", pre_rc=pre_rc)
    assert r.returncode == pre_rc and "生成を始めずに止めた" in r.stderr
    assert [c[0] for c in calls] == ["upload"]                       # run は呼ばない


def test_wrapper_continues_when_precheck_cannot_check(wrapper):
    r, calls = wrapper("--job", "/data/in/job.toml", pre_rc=3, up_rc=1)
    assert [c[0] for c in calls] == ["upload", "run.sh", "upload"] and "生成は続ける" in r.stderr
    assert r.returncode == 1                                          # run が 0 なら upload の終了コード
    r, calls = wrapper("--job", "/data/in/job.toml", run_rc=1)
    assert r.returncode == 1 and [c[0] for c in calls] == ["upload", "run.sh", "upload"]   # run が NG でも OK のプレートは送る
    r, _ = wrapper("--job")
    assert r.returncode == 2 and "値が要る" in r.stderr
