"""Tests for the BAPPS 2AFC scoring and training accuracy."""

import numpy as np
import pytest
import torch

from pyiqa.metrics import calculate_metric
from pyiqa.models.bapps_model import BAPPSModel


def test_bapps_validation_metric():
    """Test that 2AFC validation scoring gives ties half credit."""
    d0 = np.array([0.1, 0.9, 0.4])
    d1 = np.array([0.9, 0.1, 0.4])
    judge = np.array([0.25, 1.0, 0.8])
    score = calculate_metric([d0, d1, judge], {'type': 'calculate_2afc_score'})
    assert score == pytest.approx((0.75 + 1.0 + 0.5) / 3)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_bapps_training_accuracy_uses_half_credit_for_ties(dtype):
    """Test that training accuracy gives ties half credit across dtypes."""
    d0 = torch.tensor([0.1, 0.9, 0.4], dtype=dtype, requires_grad=True)
    d1 = torch.tensor([0.9, 0.1, 0.4], dtype=dtype, requires_grad=True)
    judge = torch.tensor([[0.25], [1.0], [0.8]])
    model = BAPPSModel.__new__(BAPPSModel)
    score = model.compute_accuracy(d0, d1, judge)
    assert score == pytest.approx((0.75 + 1.0 + 0.5) / 3)
