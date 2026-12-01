"""Run records written by every command: run_meta.json, metrics.jsonl, run_summary.json."""

from __future__ import annotations

import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    """Recursively convert to JSON-native values; non-finite floats become None."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    Path(path).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=Path(__file__).resolve().parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class RunRecord:
    """Writes run_meta.json at start, appends metrics.jsonl rows, writes run_summary.json at end."""

    def __init__(self, output_root: Path, command: str, config: dict[str, Any],
                 inputs: dict[str, Any] | None = None):
        self.root = Path(output_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.start = time.monotonic()
        self.started = now()
        write_json(self.root / "run_meta.json", {
            "command": command, "argv": sys.argv, "git_sha": _git_sha(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "hostname": socket.gethostname(),
            "python": platform.python_version(), "numpy": np.__version__,
            "start_time": self.started, "config": config, "inputs": inputs or {},
        })

    def log(self, **fields: Any) -> None:
        row = {"wall_time": time.monotonic() - self.start, **fields}
        with (self.root / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def finish(self, status: str, **fields: Any) -> None:
        write_json(self.root / "run_summary.json", {
            "status": status, "start_time": self.started, "end_time": now(),
            "wall_time": time.monotonic() - self.start, **fields})
