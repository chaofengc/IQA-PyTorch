"""Evaluation metrics for IQA."""

from copy import deepcopy

from pyiqa.utils.registry import METRIC_REGISTRY
from .correlation_coefficient import calculate_srcc, calculate_plcc, calculate_krcc
from .other_metrics import calculate_2afc_score

__all__ = [
    'calculate_srcc',
    'calculate_plcc',
    'calculate_krcc',
    'calculate_2afc_score',
]


def calculate_metric(data, opt):
    """Calculate metric from data and options.

    Args:
        data (list): Positional arguments passed to the metric function,
            such as predicted scores, target scores, and ground truth.
        opt (dict): Configuration. It must contain:
            type (str): Metric type.
    """
    opt = deepcopy(opt)
    metric_type = opt.pop('type')
    metric = METRIC_REGISTRY.get(metric_type)(*data, **opt)
    return metric
