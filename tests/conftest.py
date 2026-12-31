"""Shared pytest fixtures for the test suite."""

import json
import os
import subprocess
import sys

import pytest
import torch

from .device_utils import preferred_device


@pytest.fixture(scope='module')
def device() -> torch.device:
    """Return the preferred torch device for the test module."""
    return preferred_device()


@pytest.fixture(params=['accelerator', 'cpu'])
def comparison_device(request, device):
    """Return the device used for accelerator/CPU comparison tests."""
    if request.param == 'cpu':
        return torch.device('cpu')
    if device.type == 'cpu':
        pytest.skip('No CUDA or MPS device available')
    return device


@pytest.fixture(params=[None, 'https://hf-mirror.com'], ids=['default', 'mirror'])
def check_model_urls(request):
    """Return a helper that checks default model URLs against an HF endpoint."""
    # Hugging Face reads HF_ENDPOINT at import time.
    env = os.environ.copy()
    endpoint = request.param
    if endpoint is None:
        env.pop('HF_ENDPOINT', None)
    else:
        env['HF_ENDPOINT'] = endpoint

    def check(module, repo, filenames):
        script = (
            'import json\n'
            f'from {module} import default_model_urls\n'
            'print(json.dumps(default_model_urls))'
        )
        output = subprocess.check_output(
            [sys.executable, '-c', script], env=env, text=True
        )
        urls = json.loads(output)
        base = endpoint or 'https://huggingface.co'
        for key, filename in filenames.items():
            assert urls[key] == f'{base}/{repo}/resolve/main/{filename}'

    return check
