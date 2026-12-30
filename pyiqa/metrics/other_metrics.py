"""Additional IQA evaluation metrics."""

import numpy as np
from pyiqa.utils.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register()
def calculate_2afc_score(d0, d1, gts, **kwargs):
    """Calculate two-alternative forced-choice (2AFC) accuracy.

    Args:
        d0 (numpy.ndarray): Distortion scores for the first image in each pair.
        d1 (numpy.ndarray): Distortion scores for the second image in each pair.
        gts (numpy.ndarray): Ground-truth labels indicating the preferred image.
        **kwargs: Additional keyword arguments (unused).

    Returns:
        float: Mean 2AFC accuracy.
    """
    scores = (d0 < d1) * (1 - gts) + (d0 > d1) * gts + (d0 == d1) * 0.5
    return np.mean(scores)
