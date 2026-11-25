"""YAML experiment configuration with dotted-key overrides."""

import copy
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"
DATASET_ENV_VAR = "CT_DATASET_DIR"


def load_config(
    path: Union[str, Path] = DEFAULT_CONFIG_PATH,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a YAML config and apply overrides.

    Precedence (highest first): explicit ``overrides`` (dotted keys such as
    ``"training.lr"``; ``None`` values are ignored so unset CLI flags keep the
    YAML value), the ``CT_DATASET_DIR`` environment variable, then the file.
    """
    with open(path, "r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh) or {}
    cfg = copy.deepcopy(cfg)

    env_dir = os.environ.get(DATASET_ENV_VAR)
    if env_dir:
        cfg.setdefault("data", {})["dataset_dir"] = env_dir

    for dotted_key, value in (overrides or {}).items():
        if value is None:
            continue
        node = cfg
        *parents, leaf = dotted_key.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return cfg


def resolve_path(value: Union[str, Path]) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
