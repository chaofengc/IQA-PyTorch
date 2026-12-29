import os
import subprocess
import sys

import pytest
import torch.nn as nn

from pyiqa.archs import nova_arch


@pytest.mark.parametrize('endpoint', [None, 'https://hf-mirror.com'])
def test_default_urls_follow_hf_endpoint(endpoint):
    env = os.environ.copy()
    if endpoint is None:
        env.pop('HF_ENDPOINT', None)
    else:
        env['HF_ENDPOINT'] = endpoint
    expected = endpoint or 'https://huggingface.co'
    script = (
        'from pyiqa.archs.nova_arch import default_model_urls\n'
        f"assert default_model_urls['nvs'] == '{expected}/abhijay/NOVA/resolve/main/NOVA_NVS-d141bf14.pth'\n"
        f"assert default_model_urls['baseline'] == '{expected}/abhijay/NOVA/resolve/main/NOVA_baseline-6496f507.pth'\n"
    )
    subprocess.run([sys.executable, '-c', script], env=env, check=True)


@pytest.mark.parametrize('variant', ['nvs', 'baseline'])
def test_nova_uses_default_url_and_preserves_override(variant, monkeypatch):
    monkeypatch.setattr(nova_arch.timm, 'create_model', lambda *args, **kwargs: nn.Identity())
    paths = []
    monkeypatch.setattr(nova_arch.NOVA, '_load_checkpoint', lambda self, path: paths.append(path))

    nova_arch.NOVA(variant=variant)
    nova_arch.NOVA(variant=variant, pretrained_model_path='/local/checkpoint.pth')
    nova_arch.NOVA(variant=variant, pretrained=False)

    assert paths == [nova_arch.default_model_urls[variant], '/local/checkpoint.pth']
