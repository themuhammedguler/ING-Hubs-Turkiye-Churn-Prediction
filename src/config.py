"""Configuration loading and environment-aware path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(cfg).__name__}")
    return cfg


def resolve_data_dir(
    explicit_dir: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Resolve the competition dataset directory across CLI, env, Kaggle, and local setups.

    Priority order:
      1. Explicit `--data-dir` argument
      2. `ING_DATA_DIR` environment variable
      3. Kaggle competition input directory (`/kaggle/input/ing-hubs-turkiye-datathon`)
      4. Local workspace directory (`./ing-hubs-turkiye-datathon`)
    """
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))

    env_dir = os.environ.get("ING_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    paths_cfg = (cfg or {}).get("paths", {})
    kaggle_dir = Path(paths_cfg.get("kaggle_data_dir", "/kaggle/input/ing-hubs-turkiye-datathon"))
    local_dir = Path(paths_cfg.get("local_data_dir", "ing-hubs-turkiye-datathon"))
    repo_local_dir = Path(__file__).resolve().parent.parent / local_dir

    candidates.extend([kaggle_dir, local_dir, repo_local_dir])

    for candidate in candidates:
        if candidate.exists() and (candidate / "customer_history.csv").exists():
            return candidate.resolve()

    # Fallback: recursively scan /kaggle/input (handles /kaggle/input/competitions/... or custom slugs)
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        matches = sorted(kaggle_root.rglob("customer_history.csv"))
        if matches:
            return matches[0].parent.resolve()

    searched = ", ".join(str(c) for c in candidates)
    kaggle_contents = (
        [p.name for p in kaggle_root.iterdir()] if kaggle_root.exists() else []
    )
    raise FileNotFoundError(
        "Competition dataset directory not found. Attach 'ing-hubs-turkiye-datathon' via "
        "Kaggle 'Add Input' or download locally via:\n"
        "  kaggle competitions download -c ing-hubs-turkiye-datathon\n"
        f"Searched locations: {searched}\n"
        f"Contents of /kaggle/input: {kaggle_contents}"
    )
