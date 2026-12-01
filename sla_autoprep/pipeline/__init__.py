"""1 コマンド統合: STL 群＋ジョブ設定 → prep（3MF → SL1 → 検査）→ 検査 OK のプレートだけ
UVtoolsCmd convert（KlipperFile）→ postprocess → <out>/<job>_pk.zip ＋ <job>_pk_report.md/.json。

  python -m sla_autoprep run --job /data/in/job.toml
  python -m sla_autoprep run --out out/job a.stl b.stl:3

Python から: from sla_autoprep.pipeline import load_job, job_from_args, run_job
"""
from .job import JobError, JobSpec, job_from_args, load_job, parse_part_spec
from .run import JobResult, PlateResult, run_job

__all__ = ["JobError", "JobSpec", "JobResult", "PlateResult", "job_from_args", "load_job", "parse_part_spec", "run_job"]
