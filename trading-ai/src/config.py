import os
from pathlib import Path
from typing import Optional
import yaml

_CONFIG = None


def _load_yaml(path: Path):
    try:
        with open(path, 'r', encoding='utf8') as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def load_config(repo_root: Optional[Path] = None):
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[1]
    cfg = {}
    cfg_path = repo_root / 'config.yaml'
    if cfg_path.exists():
        cfg.update(_load_yaml(cfg_path))

    # env overrides (flat keys)
    env_map = {
        'backoff_max_attempts': ('BACKOFF_MAX_ATTEMPTS', int),
        'backoff_base': ('BACKOFF_BASE', float),
        'log_retention': ('LOG_RETENTION', int),
        'log_dir': ('LOG_DIR', str),
        'log_level': ('LOG_LEVEL', str),
        'webhook_token': ('WEBHOOK_TOKEN', str),
        'health_token': ('HEALTH_TOKEN', str),
    }
    for key, (env_name, cast) in env_map.items():
        v = os.environ.get(env_name)
        if v is not None:
            try:
                cfg[key] = cast(v)
            except Exception:
                cfg[key] = v

    # defaults
    cfg.setdefault('backoff_max_attempts', 4)
    cfg.setdefault('backoff_base', 1.5)
    cfg.setdefault('log_retention', 10)
    cfg.setdefault('log_dir', 'logs')
    cfg.setdefault('log_level', 'INFO')
    cfg.setdefault('webhook_token', os.environ.get('WEBHOOK_TOKEN', 'changeme-token'))
    cfg.setdefault('health_token', os.environ.get('HEALTH_TOKEN', None))

    _CONFIG = cfg
    return _CONFIG


def get_config():
    return load_config()
