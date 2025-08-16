import logging
import logging.handlers
import sys
from pathlib import Path
from .config import get_config


def setup_logging(name=None):
    cfg = get_config()
    log_dir = Path(cfg.get('log_dir', 'logs'))
    log_dir.mkdir(exist_ok=True)
    level = getattr(logging, cfg.get('log_level', 'INFO').upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    # avoid duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    fmt = '%(asctime)s %(levelname)s %(name)s %(message)s'
    formatter = logging.Formatter(fmt)

    # console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # rotating file handler
    fh = logging.handlers.RotatingFileHandler(log_dir / 'app.log', maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf8')
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger
