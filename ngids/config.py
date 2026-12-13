"""Project paths and YAML configuration."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load(name: str) -> dict:
    """Load configs/<name>.yaml."""
    with open(CONFIGS / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dataset_path(entry: dict) -> Path:
    p = Path(entry["path"])
    return p if p.is_absolute() else ROOT / p
