"""Tests for resuming a training run from a saved state."""

import copy

import torch

from pyiqa.models import build_model
from pyiqa.utils import check_resume


def test_resume_restores_network_weights(tmp_path):
    """Test that a resumed model starts from the weights saved at that iteration."""
    opt = {
        'model_type': 'GeneralIQAModel',
        'num_gpu': 0,
        'dist': False,
        'rank': 0,
        'is_train': True,
        'network': {'type': 'CNNIQA', 'pretrained': False},
        'path': {
            'pretrain_network': None,
            'resume_state': None,
            'models': str(tmp_path),
            'training_states': str(tmp_path),
        },
        'train': {
            'optim': {'type': 'SGD', 'lr': 0.1},
            'scheduler': {'type': 'MultiStepLR', 'milestones': [10]},
        },
    }
    model = build_model(copy.deepcopy(opt))
    model.save(epoch=0, current_iter=3)

    opt['path']['resume_state'] = str(tmp_path / '3.state')
    resume_state = torch.load(opt['path']['resume_state'])
    check_resume(opt, resume_state['iter'])
    resumed = build_model(opt)
    resumed.resume_training(resume_state)

    saved_weights = model.net.state_dict()
    for name, weight in resumed.net.state_dict().items():
        assert torch.equal(weight, saved_weights[name]), name
