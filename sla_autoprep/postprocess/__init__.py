"""UVtools の Klipper (Mono) zip を設定ファイル駆動で後処理する。

使い方: python -m sla_autoprep.postprocess --config config/postprocess.toml in.zip out.zip
Python から: from sla_autoprep.postprocess import load_config, run
"""
from .config import ConfigError, PostprocessConfig, effective_erode, load_config, with_erode
from .pipeline import Summary, run

__all__ = ["ConfigError", "PostprocessConfig", "Summary", "load_config", "run"]
