"""Result schema writer: results/<run_id>/{config.yaml, env.json, metrics.json, stages.csv, log.txt}."""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
from pathlib import Path

import yaml

SCHEMA_VERSION = 1
REQUIRED_FILES = ("config.yaml", "env.json", "metrics.json", "stages.csv", "log.txt")
REQUIRED_METRIC_KEYS = ("schema_version", "run_id", "pipeline", "suite", "timing", "throughput", "memory", "energy", "quality", "tokens", "flags")


def make_run_id(pipeline: str, suite: str, short_sha: str | None, now: dt.datetime | None = None) -> str:
    """Unique and sortable: UTC timestamp first."""
    now = now or dt.datetime.now(dt.UTC)
    return f"{now:%Y%m%d-%H%M%S}-{pipeline}-{suite}-{short_sha or 'nogit'}"


class RunWriter:
    def __init__(self, results_root: Path, run_id: str):
        self.dir = Path(results_root) / run_id
        if self.dir.exists():
            raise FileExistsError(f"run dir exists: {self.dir}")
        self.dir.mkdir(parents=True)
        self.run_id = run_id
        self._log_handler = logging.FileHandler(self.dir / "log.txt")
        self._log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(self._log_handler)

    def write_config(self, cfg: dict) -> None:
        (self.dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def write_env(self, env: dict) -> None:
        (self.dir / "env.json").write_text(json.dumps(env, indent=2, sort_keys=True))

    def write_metrics(self, metrics: dict) -> None:
        missing = [k for k in REQUIRED_METRIC_KEYS if k not in metrics]
        if missing:
            raise ValueError(f"metrics missing required keys: {missing}")
        if metrics["schema_version"] != SCHEMA_VERSION:
            raise ValueError("schema_version mismatch")
        (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, default=float))

    def write_stages(self, rows: list[tuple[int, str, float]]) -> None:
        with open(self.dir / "stages.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["iteration", "stage", "seconds"])
            w.writerows(rows)

    def close(self) -> None:
        logging.getLogger().removeHandler(self._log_handler)
        self._log_handler.close()


def load_run(path: Path) -> dict:
    """Load metrics.json (+ env.json if present) from a run directory."""
    path = Path(path)
    m = json.loads((path / "metrics.json").read_text())
    env = path / "env.json"
    m["_env"] = json.loads(env.read_text()) if env.exists() else {}
    m["_dir"] = str(path)
    return m
