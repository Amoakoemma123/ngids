"""Run records (PIPELINE.md, section 1): every result file carries what produced it."""
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

from . import config


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "no-git"


def git_dirty() -> bool:
    try:
        return bool(subprocess.run(["git", "status", "--porcelain", "--", "ngids", "scripts", "configs"],
                                   cwd=config.ROOT, capture_output=True, text=True).stdout.strip())
    except Exception:
        return True


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def save(result: dict, cfg: dict, path: Path) -> Path:
    """Write result + manifest as JSON. Refuses to overwrite an existing record (results are append-only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists; results are append-only")
    rec = {"manifest": {"commit": git_commit(), "dirty": git_dirty(), "config": cfg, "config_hash": config_hash(cfg),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version()},
           "result": result}
    path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return path
