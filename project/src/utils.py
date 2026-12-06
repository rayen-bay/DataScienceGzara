"""Petits utilitaires communs (logs, seed)."""
import logging
import random
import numpy as np
import config


def get_logger(name: str) -> logging.Logger:
    """Logger simple avec format lisible."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                                         "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Fixe la seed partout où on peut."""
    random.seed(seed)
    np.random.seed(seed)