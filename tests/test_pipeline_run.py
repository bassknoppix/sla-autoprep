"""統合の流れ（run_job / CLI）を、prep と UVtoolsCmd を差し替えて速く通すテスト。後処理は本物（合成 Klipper zip）。

- 検査 OK のプレートだけ zip が出る。NG のプレートは zip を出さず、理由がレポートと標準出力に出る。
- レポートに本数・密度・最小間隔・使った版・後処理の summary が入る。
- 中間ファイルは <out>/work/<job>/ に残り、--clean で消える。日本語の STL 名・ジョブ名が通る。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from sla_autoprep import __main__ as cli  # noqa: E402
from sla_autoprep.pipeline import JobSpec, run_job  # noqa: E402
from sla_autoprep.pipeline import run as runmod  # noqa: E402
from sla_autoprep.pipeline import versions  # noqa: E402
from sla_autoprep.pipeline.convert import ConvertResult  # noqa: E402
from sla_autoprep.pipeline.job import REPO_ROOT  # noqa: E402
from tests.test_postprocess_pipeline import LAYERS, make_zip  # noqa: E402


# ----------------------------------------------------------------------------------------------- 偽の prep / convert

def prep_report(name: str, index: int, ok, reasons: list[str], part: str = "block") -> dict:
    """prep の *_report.json と同じ構造（接触点の座標など大きい配列は最小限）。"""
    return dict(
        generated="2026-10-02 00:00:00", ok=ok, reasons=list(reasons), warnings=["試験用の注意"],
        versions=dict(prusa_slicer="PrusaSlicer-test based on Slic3r", tool="sla_autoprep.prep 0.1.0", rules_file="config/rules.toml",
                      printer_ini=str(REPO_ROOT / "config" / "printer.ini"), print_ini=str(REPO_ROOT / "config" / "print.ini")),
        rules={}, support_rule=dict(bands=[dict(max_age_layers=3, density_per_cm2=100.0), dict(max_age_layers=10, density_per_cm2=80.0),
                                           dict(max_age_layers=-1, density_per_cm2=45.0)],
                                    edge_margin_mm=0.5, min_spacing_mm=0.9, critical_angle_deg=40.0, relax_angles_deg=[0.0]),
        placement_rule=dict(gap_mm=1.0, margin_mm=5.0),
        plate=dict(name=name, index=index, bed_mm=[218.88, 122.88], pixels=[11520, 5120], pixel_mm=[0.019, 0.024],
                   planned_min_gap_mm=1.0, planned_min_margin_mm=5.0,
                   layout=[dict(name=f"{part}#1", part=part, file=f"{part}.stl", x=20.0, y=15.0, rot_deg=0.0, minz=-5.0, points=360),
                           dict(name=f"{part}#2", part=part, file=f"{part}.stl", x=51.0, y=15.0, rot_deg=0.0, minz=-5.0, points=360)]),
        parts=[dict(part=f"{part}.stl", layers=200, layer_height=0.05, islands=1, planned_total=600, required_peak=600,
                    required_peak_layer=0, required_peak_z_mm=-5.0, area_max_cm2=6.0, area_max_layer=0, fallback_points=0,
                    angle_relaxed_points=0, shortfall_max=0, island_table=[dict(id=0)])],
        attempts=[dict(attempt=1, slice_seconds=10.0, verify_seconds=27.0, ok=ok, failed_points=0)],
        verification=None if ok is None else dict(
            measurement=dict(layers_with=300, layers_bodies=200, layer_height=0.05, elevation_measured_mm=5.15, contacts=719,
                             merged_contacts=0, contact_points=[[1.0, 2.0, 3.0]] * 5, empty_layers=[], first_layer_empty=False,
                             body_components=2, min_body_gap_mm=1.007, min_margin_mm=5.016, min_gap_with_supports_mm=0.08,
                             settings={"support_tree_type": "branching"}, seconds=27.0),
            objects=[dict(name=f"{part}#1", part=part, planned=600, measured=600, stood=600, failed=0,
                          islands=[island_row(600, 600, True)]),
                     dict(name=f"{part}#2", part=part, planned=600, measured=599, stood=599, failed=1,
                          islands=[island_row(600, 599, bool(ok))])],
            failed_points={f"{part}#2": [[1.0, 2.0, 3.0]]}, unmatched_contacts=0, planned_total=720, stood_total=719,
            settings_ok=True, settings_diff={}),
        timing=dict(plan_seconds=2.0, plate_seconds=45.0, total_seconds=47.0),
    )


def island_row(planned: int, stood: int, ok: bool) -> dict:
    return dict(island=0, birth_layer=0, birth_z_mm=-5.0, end_layer=199, parents=[], merged_into=None, required_max=600,
                required_max_layer=0, required_max_z_mm=-5.0, area_max_cm2=6.0, area_max_layer=0, layer_height=0.05,
                checkpoints=[dict(label="出現層", layer=0, age=0, area_cm2=6.0, required=600, planned=planned),
                             dict(label="3 層目（年齢 2）", layer=2, age=2, area_cm2=6.0, required=600, planned=planned),
                             dict(label="10 層目（年齢 9）", layer=9, age=9, area_cm2=6.0, required=480, planned=planned)],
                planned=planned, stood=stood, fallback_points=0, angle_relaxed_points=0, shortfall_max=0,
                worst_layer=0, worst_h_mm=0.0, worst_required=600, worst_planned=planned, worst_stood=stood, allowed_diff=60, ok=ok)


def make_fake_prep(plates: list[tuple[object, list[str]]], part: str = "block", calls: list | None = None):
    """plates = [(ok, reasons), ...]。prep と同じファイル（summary、report、sl1、3mf）を work に書く。"""
    def fake_prep(spec: JobSpec, work_base: Path, log):
        if calls is not None:
            calls.append(("prep", spec, work_base))
        summ = []
        for i, (ok, reasons) in enumerate(plates, start=1):
            name = f"{work_base.name}_p{i}"
            base = work_base.with_name(name)
            rep = prep_report(name, i, ok, reasons, part)
            base.with_name(name + "_report.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf8")
            base.with_name(name + "_report.md").write_text("# prep", encoding="utf8")
            base.with_suffix(".3mf").write_bytes(b"3mf")
            base.with_suffix(".sl1").write_bytes(b"sl1")
            summ.append(dict(plate=name, ok=ok, objects=2, reasons=reasons, seconds=45.0))
        work_base.with_name(work_base.name + "_summary.json").write_text(
            json.dumps(dict(generated="x", plates=summ, total_seconds=50.0, prusa_slicer="PrusaSlicer-test based on Slic3r",
                            rules=str(spec.rules)), ensure_ascii=False), encoding="utf8")
        return json.loads(work_base.with_name(work_base.name + "_summary.json").read_text(encoding="utf8"))
    return fake_prep


def make_fake_convert(calls: list | None = None, fail: bool = False):
    def fake_convert(sl1, out_zip, log_path=None):
        if calls is not None:
            calls.append(("convert", Path(sl1), Path(out_zip)))
        if fail:
            raise RuntimeError("UVtoolsCmd が落ちた（試験）")
        assert Path(sl1).is_file()
        make_zip(Path(out_zip), "\n")
        return ConvertResult(output=str(out_zip), seconds=0.1, command=["fake"], log_path=str(log_path or ""), bytes=Path(out_zip).stat().st_size)
    return fake_convert


@pytest.fixture
def pp_toml(tmp_path: Path) -> Path:
    """小さなマスクを使う後処理設定（既定値はそのまま）。"""
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.full((32, 32), 128, np.uint8))
    p = tmp_path / "pp.toml"
    p.write_text(f'[image.mask]\npath = "{mask.name}"\n[run]\nworkers = 2\n', encoding="utf8")
    return p


def make_spec(tmp_path: Path, pp_toml: Path, name: str = "job", stl: str = "block.stl", count: int = 2) -> JobSpec:
    (tmp_path / "in").mkdir(exist_ok=True)
    stl_path = tmp_path / "in" / stl
    stl_path.write_bytes(b"solid\nendsolid\n")
    return JobSpec(name=name, out_dir=tmp_path / "out", parts=[(stl_path, count)], rules=REPO_ROOT / "config" / "rules.toml",
                   postprocess=pp_toml, source=None, workers=2)


# ----------------------------------------------------------------------------------------------- テスト

def test_ok_plate_produces_zip_and_reports(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml)
    calls: list = []
    lines: list[str] = []
    res = run_job(spec, prep=make_fake_prep([(True, [])], calls=calls), convert=make_fake_convert(calls), log=lines.append)
    assert res.ok and res.exit_code == 0 and len(res.plates) == 1
    p = res.plates[0]
    out = tmp_path / "out"
    assert p.ok and p.stage == "done"
    assert Path(p.output_zip) == out / "job_p1.zip" and (out / "job_p1.zip").is_file()
    assert p.output_zip_bytes == (out / "job_p1.zip").stat().st_size > 0
    assert (out / "job_p1_report.md").is_file() and (out / "job_p1_report.json").is_file() and (out / "job_summary.json").is_file()
    # prep は work/<job>/<job> をベースに呼ばれ、変換は work の sl1 → work の _raw.zip
    assert calls[0][0] == "prep" and calls[0][2] == out / "work" / "job" / "job"
    assert calls[1] == ("convert", out / "work" / "job" / "job_p1.sl1", out / "work" / "job" / "job_p1_raw.zip")
    assert (out / "work" / "job" / "job_p1_raw.zip").is_file() and (out / "work" / "job" / "job_p1.3mf").is_file()
    # レポート JSON: 本数・密度・最小間隔・版・後処理 summary
    rep = json.loads((out / "job_p1_report.json").read_text(encoding="utf8"))
    assert rep["plate"]["ok"] is True and rep["plate"]["output_zip"] == str(out / "job_p1.zip")
    assert rep["versions"]["prusa_slicer"] == "PrusaSlicer-test based on Slic3r"
    assert isinstance(rep["versions"]["uvtools"], str) and rep["versions"]["tool"]["sources_sha256"]
    assert rep["versions"]["tool"]["label"].startswith("sla_autoprep ")
    assert set(rep["versions"]["config"]) >= {"rules", "postprocess", "printer_ini", "print_ini", "mask"}
    assert all(v["sha256"] for v in rep["versions"]["config"].values())
    assert rep["prep"]["parts"][0]["required_peak"] == 600 and "island_table" not in rep["prep"]["parts"][0]
    assert rep["prep"]["verification"]["measurement"]["min_body_gap_mm"] == 1.007
    assert "contact_points" not in rep["prep"]["verification"]["measurement"]
    assert rep["prep"]["verification"]["objects"][0]["islands"][0]["planned"] == 600
    assert rep["prep"]["verification"]["planned_total"] == 720 and rep["prep"]["verification"]["failed_points"] == {"block#2": 1}
    assert rep["postprocess"]["layer_count"] == LAYERS and rep["postprocess"]["layer0_segments"] == 8
    assert rep["postprocess"]["image_layers_processed"] == LAYERS - 3 and rep["postprocess"]["split_lines"] > 0
    assert rep["convert"]["output"] == str(out / "work" / "job" / "job_p1_raw.zip")
    assert rep["timing"]["postprocess_seconds"] > 0
    md = (out / "job_p1_report.md").read_text(encoding="utf8")
    for s in ("**OK**", "job_p1.zip", "3 層まで 100、10 層まで 80、以降 45 本/cm²", "本体間 1.01 mm", "PrusaSlicer-test", "分割",
              "| block#1 | 0 | 0（0.00 mm） | - | 600 | 600 | 480 | 6.000（0） | 600（0（0.00 mm）） | 600 | 600 | 0/0/0 | 0（0） | 層 0: 600 / 600 | −60 | OK |",
              "試験用の注意", "sha256"):
        assert s in md, s
    summ = json.loads((out / "job_summary.json").read_text(encoding="utf8"))
    assert summ["ok"] is True and summ["plates"][0]["output_zip"] == str(out / "job_p1.zip") and summ["cleaned"] is False
    assert any("[done] job_p1: OK" in l for l in lines)


def test_ng_plate_has_no_zip_and_reports_reasons(tmp_path: Path, pp_toml: Path, capsys):
    spec = make_spec(tmp_path, pp_toml)
    out = tmp_path / "out"
    out.mkdir()
    (out / "job_p2.zip").write_bytes(b"stale")  # 前回の出力が残っていても NG なら消える
    calls: list = []
    reasons = ["block#2 島0: 層 0（高さ 0.00 mm）で必要 600 本に対し立った点 300 本（計画 600 本、許容差 −60）", "本体間隔 0.80 mm < 1.0 - 2px"]
    res = run_job(spec, prep=make_fake_prep([(True, []), (False, reasons)]), convert=make_fake_convert(calls))
    assert not res.ok and res.exit_code == 1
    assert [p.ok for p in res.plates] == [True, False]
    assert (out / "job_p1.zip").is_file() and not (out / "job_p2.zip").exists()
    assert res.plates[1].stage == "prep_ng" and res.plates[1].reasons == reasons
    assert [c[1].name for c in calls if c[0] == "convert"] == ["job_p1.sl1"]  # NG のプレートは変換しない
    rep = json.loads((out / "job_p2_report.json").read_text(encoding="utf8"))
    assert rep["plate"]["ok"] is False and rep["plate"]["reasons"] == reasons and rep["plate"]["output_zip"] is None
    assert rep["postprocess"] is None and rep["convert"] is None
    assert rep["prep"]["verification"]["objects"][1]["islands"][0]["ok"] is False
    md = (out / "job_p2_report.md").read_text(encoding="utf8")
    assert "**NG**" in md and "zip は出力しない" in md and all(r in md for r in reasons)
    summ = json.loads((out / "job_summary.json").read_text(encoding="utf8"))
    assert summ["ok"] is False and summ["plates"][1]["reasons"] == reasons and summ["plates"][1]["output_zip"] is None
    captured = capsys.readouterr().out
    assert "job_p2: NG" in captured and all(r in captured for r in reasons)


def test_unverified_plate_is_not_output(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml)
    calls: list = []
    res = run_job(spec, prep=make_fake_prep([(None, [])]), convert=make_fake_convert(calls), log=lambda s: None)
    assert not res.ok and res.plates[0].stage == "prep_unverified" and not calls
    assert not (tmp_path / "out" / "job_p1.zip").exists() and "未検査" in res.plates[0].reasons[0]


def test_convert_failure_is_reported(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml)
    res = run_job(spec, prep=make_fake_prep([(True, [])]), convert=make_fake_convert(fail=True), log=lambda s: None)
    assert not res.ok and res.plates[0].stage == "convert_error"
    assert "UVtoolsCmd convert で失敗" in res.plates[0].reasons[0] and not (tmp_path / "out" / "job_p1.zip").exists()
    assert "変換で失敗" in (tmp_path / "out" / "job_p1_report.md").read_text(encoding="utf8")


def test_postprocess_failure_leaves_no_zip(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml)

    def bad_convert(sl1, out_zip, log_path=None):
        Path(out_zip).write_bytes(b"not a zip")  # 後処理が読めない
        return ConvertResult(output=str(out_zip), seconds=0, command=[], log_path="", bytes=9)

    res = run_job(spec, prep=make_fake_prep([(True, [])]), convert=bad_convert, log=lambda s: None)
    assert not res.ok and res.plates[0].stage == "postprocess_error"
    assert not (tmp_path / "out" / "job_p1.zip").exists() and not (tmp_path / "out" / "job_p1.zip.part").exists()


def test_prep_exception_writes_summary_and_no_zip(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml)

    def bad_prep(spec, work_base, log):
        raise RuntimeError("スライス失敗（試験）")

    res = run_job(spec, prep=bad_prep, log=lambda s: None)
    assert not res.ok and res.exit_code == 1 and res.plates == [] and "スライス失敗" in res.error
    summ = json.loads((tmp_path / "out" / "job_summary.json").read_text(encoding="utf8"))
    assert summ["ok"] is False and "スライス失敗" in summ["error"] and summ["plates"] == []
    assert not list((tmp_path / "out").glob("*.zip"))


def test_clean_removes_work(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml)
    res = run_job(spec, clean=True, prep=make_fake_prep([(True, [])]), convert=make_fake_convert(), log=lambda s: None)
    assert res.ok and res.cleaned
    out = tmp_path / "out"
    assert (out / "job_p1.zip").is_file() and not (out / "work").exists()
    rep = json.loads((out / "job_p1_report.json").read_text(encoding="utf8"))
    assert rep["work"]["cleaned"] is True
    assert "--clean で削除済み" in (out / "job_p1_report.md").read_text(encoding="utf8")


def test_japanese_names(tmp_path: Path, pp_toml: Path):
    spec = make_spec(tmp_path, pp_toml, name="ジョブ 01", stl="ブロック.stl")
    res = run_job(spec, prep=make_fake_prep([(True, [])], part="ブロック"), convert=make_fake_convert(), log=lambda s: None)
    assert res.ok
    out = tmp_path / "out"
    assert (out / "ジョブ 01_p1.zip").is_file() and (out / "ジョブ 01_p1_report.md").is_file() and (out / "ジョブ 01_summary.json").is_file()
    assert (out / "work" / "ジョブ 01" / "ジョブ 01_p1_raw.zip").is_file()
    rep = json.loads((out / "ジョブ 01_p1_report.json").read_text(encoding="utf8"))
    assert rep["job"]["parts"][0]["file"].endswith("ブロック.stl") and rep["prep"]["plate"]["layout"][0]["name"] == "ブロック#1"
    assert "ブロック#1" in (out / "ジョブ 01_p1_report.md").read_text(encoding="utf8")


def test_cli_run_with_job_toml_and_direct_args(tmp_path: Path, pp_toml: Path, monkeypatch, capsys):
    """python -m sla_autoprep run --job job.toml / --out out/job a.stl:2 の両方（prep と変換は差し替え）。"""
    monkeypatch.setattr(runmod, "run_prep", make_fake_prep([(True, []), (False, ["理由 X"])]))
    monkeypatch.setattr(runmod, "convert_to_klipper", make_fake_convert())
    d = tmp_path / "in"
    d.mkdir()
    (d / "a.stl").write_bytes(b"solid\nendsolid\n")
    (d / "job.toml").write_text(f'[job]\nname = "j"\npostprocess = "{pp_toml}"\n[[parts]]\nfile = "a.stl"\ncount = 2\n', encoding="utf8")
    rc = cli.main(["run", "--job", str(d / "job.toml")])
    assert rc == 1  # p2 が NG
    out = tmp_path / "out"
    assert (out / "j_p1.zip").is_file() and not (out / "j_p2.zip").exists() and (out / "j_summary.json").is_file()
    assert "理由 X" in capsys.readouterr().out

    monkeypatch.setattr(runmod, "run_prep", make_fake_prep([(True, [])]))
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["run", "--out", "out2/k", "in/a.stl:2", "--postprocess", str(pp_toml), "--clean"])
    assert rc == 0 and (tmp_path / "out2" / "k_p1.zip").is_file() and not (tmp_path / "out2" / "work").exists()

    assert cli.main(["run", "--job", str(d / "job.toml"), "in/a.stl"]) == 2  # 同時指定はエラー
    assert cli.main(["run", "in/a.stl"]) == 2  # --job も --out も無い
    assert cli.main(["run", "--job", str(tmp_path / "none.toml")]) == 2


def test_erode_reaches_prep_and_postprocess(tmp_path: Path, pp_toml: Path, monkeypatch):
    """Erode: --erode / job.erode が無ければ postprocess.toml の値（既定 1）。決めた値を prep（サポートを太らせる）と後処理の両方に渡す。"""
    calls: list = []
    res = run_job(make_spec(tmp_path, pp_toml), prep=make_fake_prep([(True, [])], calls=calls), convert=make_fake_convert(), log=lambda s: None)
    assert res.ok and calls[0][1].erode == 1 and res.plates[0].postprocess["erode"] == dict(px=1, start_layer=3, end_layer=-1)

    calls = []
    spec = make_spec(tmp_path, pp_toml, name="j2")
    spec.erode = 2
    res = run_job(spec, prep=make_fake_prep([(True, [])], calls=calls), convert=make_fake_convert(), log=lambda s: None)
    assert res.ok and calls[0][1].erode == 2 and res.plates[0].postprocess["erode"]["px"] == 2
    assert "- Erode 2 px（層 3〜最終層）" in (tmp_path / "out" / "j2_p1_report.md").read_text(encoding="utf8")

    # 本物の run_prep は prep の CLI に --erode を渡す
    seen: list = []

    def fake_prep_main(argv):
        seen.append(list(argv))
        base = Path(argv[argv.index("--out") + 1])
        base.with_name(base.name + "_summary.json").write_text(json.dumps(dict(plates=[])), encoding="utf8")
        return 0

    import sla_autoprep.prep.__main__ as prep_cli
    monkeypatch.setattr(prep_cli, "main", fake_prep_main)
    (tmp_path / "w").mkdir()
    runmod.run_prep(spec, tmp_path / "w" / "j2", lambda s: None)
    assert seen[0][seen[0].index("--erode") + 1] == "2"


def test_cli_run_erode_flag(tmp_path: Path, pp_toml: Path, monkeypatch):
    got: list = []
    import sla_autoprep.pipeline as pipeline_pkg
    monkeypatch.setattr(pipeline_pkg, "run_job", lambda spec, clean=False: got.append(spec) or runmod.JobResult(spec=spec, ok=True, plates=[], summary_json=None))
    (tmp_path / "a.stl").write_bytes(b"solid\nendsolid\n")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run", "--out", "o/k", "a.stl", "--postprocess", str(pp_toml), "--erode", "2"]) == 0 and got[-1].erode == 2
    assert cli.main(["run", "--out", "o/k", "a.stl", "--postprocess", str(pp_toml)]) == 0 and got[-1].erode is None
    assert cli.main(["run", "--out", "o/k", "a.stl", "--postprocess", str(pp_toml), "--erode", "-1"]) == 2


def test_tool_label():
    """版のラベルは「sla_autoprep <版> (sources <ソースの sha256 の先頭 12 桁>)」。"""
    d = versions.tool_versions(include_files=False)
    assert d["label"] == f"sla_autoprep {d['version']} (sources {d['sources_sha256']})" and len(d["sources_sha256"]) == 12


def test_cli_versions(capsys):
    assert cli.main(["versions"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["tool"]["version"] and d["tool"]["sources_sha256"] and "prusa_slicer" in d and "uvtools" in d


def test_report_handles_inf_and_none(tmp_path: Path):
    from sla_autoprep.pipeline.report import prep_excerpt, write_markdown
    rep = prep_report("x_p1", 1, True, [])
    rep["verification"]["measurement"]["min_body_gap_mm"] = math.inf
    ex = prep_excerpt(rep)
    assert ex["verification"]["measurement"]["empty_layers"] == 0
    doc = dict(generated="t", job=dict(name="x", parts=[dict(file="a.stl", count=1)], source=None),
               plate=dict(name="x_p1", index=1, ok=False, stage="prep_ng", stage_label="検査 NG", output_zip=None, output_zip_bytes=None,
                          reasons=["r"], warnings=[]),
               versions=dict(prusa_slicer=None, uvtools="unknown", tool=dict(label="t"), config={}), prep=ex, convert=None,
               postprocess=None, timing={}, work={})
    write_markdown(tmp_path / "r.md", doc)
    md = (tmp_path / "r.md").read_text(encoding="utf8")
    assert "本体間 - mm" in md and "**NG**" in md
