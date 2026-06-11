"""Config loader — reads agent_config.yaml."""

import yaml
from pathlib import Path

_DEFAULT = {
    "agent": {
        "model":                "claude-opus-4-5",
        "max_iterations":       10,
        "confidence_threshold": 0.65,
        "fit_threshold":        0.40,
        "temperature":          0.0,
    }
}


def load_config(path: str = "configs/agent_config.yaml") -> dict:
    cfg_path = Path(path)
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or _DEFAULT
    return _DEFAULT
