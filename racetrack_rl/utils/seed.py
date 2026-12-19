"""Random seed utilities."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> int:
    """Seed Python, NumPy and (if installed) PyTorch RNGs."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
    return seed
