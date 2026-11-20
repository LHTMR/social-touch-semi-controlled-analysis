"""Small / large contact split of the single touches of one neuron x contact type."""
from __future__ import annotations

import numpy as np


def small_mask(areas_mm2: np.ndarray, threshold_mm2: float) -> np.ndarray:
    """True for small-contact single touches: area < threshold (349.99 is small, 350 is large). Non-finite or non-positive areas raise."""
    a = np.asarray(areas_mm2, float)
    if a.ndim != 1:
        raise ValueError(f"areas must be 1-D, got shape {a.shape}")
    if not np.isfinite(a).all() or not (a > 0).all():
        raise ValueError("every single touch needs a finite contact area above 0 for the split")
    if not threshold_mm2 > 0:
        raise ValueError(f"split threshold must be positive, got {threshold_mm2!r}")
    return a < threshold_mm2
