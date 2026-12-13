from __future__ import annotations

import numpy as np


def skew(vec: np.ndarray) -> np.ndarray:
    return np.array([[0, -vec[2], vec[1]],
                     [vec[2], 0, -vec[0]],
                     [-vec[1], vec[0], 0]], dtype=np.float64)


def rodrigues(k: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues' rotation: I + sin(t) K + (1 - cos(t)) K^2."""
    return np.eye(3, dtype=np.float64) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)
