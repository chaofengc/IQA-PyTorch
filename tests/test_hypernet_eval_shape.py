import numpy as np
import pytest
import timm
import torch

from pyiqa.archs.hypernet_arch import HyperNet
from pyiqa.metrics.correlation_coefficient import calculate_plcc, calculate_srcc


@pytest.fixture
def offline_hypernet(monkeypatch):
    real_create_model = timm.create_model

    def _no_download_create_model(model_name, pretrained=True, **kwargs):
        return real_create_model(model_name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, 'create_model', _no_download_create_model)
    return HyperNet(pretrained=False, num_crop=2)


def test_hypernet_eval_output_shape_matches_train_and_metrics(offline_hypernet):
    model = offline_hypernet

    model.train()
    train_out = model(torch.rand(2, 3, 224, 224))
    assert train_out.shape == (2, 1)

    model.eval()
    with torch.no_grad():
        eval_batches = [
            model(torch.rand(2, 3, 256, 256)),
            model(torch.rand(2, 3, 256, 256)),
        ]

    for out in eval_batches:
        assert out.shape == (2, 1)

    # Mirror GeneralIQAModel.nondist_validation aggregation before PLCC/SRCC.
    pred_score = torch.cat(eval_batches, dim=0).squeeze(1).cpu().numpy()
    gt_mos = torch.tensor([[0.2], [0.4], [0.6], [0.8]]).squeeze(1).cpu().numpy()

    assert pred_score.shape == gt_mos.shape == (4,)
    plcc = calculate_plcc(pred_score, gt_mos)
    srcc = calculate_srcc(pred_score, gt_mos)
    assert np.isfinite(plcc) or np.isnan(plcc)
    assert np.isfinite(srcc) or np.isnan(srcc)
