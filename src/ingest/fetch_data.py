"""Download and cache public historical awards datasets and read-only baselines.

Why separate data fetching from processing?
In reproducible ML pipelines, keeping raw upstream files immutable inside `data/raw/`
means we can re-run feature engineering or modeling deterministically without network
drift, and we can audit the exact snapshot used for every prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
import yaml


RAW_GITHUB_BASE = "https://raw.githubusercontent.com"


def load_config(config_path: str | Path = "configs/globes_2027.yaml") -> dict[str, Any]:
    """Load a YAML pipeline configuration file."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _download_file(url: str, dest: Path, force: bool = False, timeout: int = 60) -> Path:
    """Download a single URL to `dest` unless already cached (or `force=True`)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def fetch_all_raw_data(
    config: dict[str, Any],
    root_dir: str | Path = ".",
    force: bool = False,
) -> dict[str, Path]:
    """Ensure all required historical CSVs and read-only baseline JSONs exist locally.

    Returns a dictionary mapping logical dataset keys to their local Path.
    """
    root = Path(root_dir)
    raw_dir = root / config["paths"]["raw_dir"]
    baselines_dir = root / config["paths"]["baselines_dir"]

    paths: dict[str, Path] = {}

    # 1. Historical awards database (fluzao/film-awards-db)
    db_src = config["data_sources"]["film_awards_db"]
    for key, rel_path in db_src["files"].items():
        url = f"{RAW_GITHUB_BASE}/{db_src['repo']}/{db_src['branch']}/{rel_path}"
        filename = Path(rel_path).name
        paths[key] = _download_file(url, raw_dir / filename, force=force)

    # 2. Read-only comparison baselines (jnsq4c/golden-globes-2027-swarm)
    # FIREWALL NOTE: These files are NEVER passed into src/features/ or src/models/.
    # They are loaded strictly after ML predictions are generated for side-by-side comparison.
    base_src = config["data_sources"]["swarm_baselines"]
    for key, rel_path in base_src["files"].items():
        url = f"{RAW_GITHUB_BASE}/{base_src['repo']}/{base_src['branch']}/{rel_path}"
        filename = Path(rel_path).name
        paths[key] = _download_file(url, baselines_dir / filename, force=force)

    return paths
