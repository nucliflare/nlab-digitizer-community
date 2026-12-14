"""Shared presentation helpers for count-density images."""

from __future__ import annotations

import numpy as np


def transparent_sparse_bins(
    displayed: np.ndarray,
    counts: np.ndarray,
    *,
    maximum_hidden_count: float = 1.0,
) -> np.ndarray:
    """Return a float image with low-occupancy bins marked transparent.

    Pyqtgraph renders NaN image pixels with zero alpha. Signed corrected
    coincidence values use their magnitude for the occupancy threshold.
    """
    image = np.array(displayed, dtype=np.float64, order="C", copy=True)
    bin_counts = np.asarray(counts)
    if image.shape != bin_counts.shape:
        raise ValueError("display image and count matrix must have matching shapes")
    if bin_counts.dtype.kind != "u":
        bin_counts = np.abs(bin_counts)
    image[bin_counts <= maximum_hidden_count] = np.nan
    return image


__all__ = ["transparent_sparse_bins"]
