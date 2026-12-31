"""Exercise the default installation with python -I scripts/check_wheel.py."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch
from PIL import Image

import pyiqa
from pyiqa.archs import ARCH_REGISTRY, _lazy_import_arch
from pyiqa.archs.clip_api import SimpleTokenizer


def main():
    """Verify packaged resources, architecture imports and installed entry points."""
    checkout = Path(__file__).resolve().parents[1]
    assert Path(pyiqa.__file__).resolve().parent != checkout / 'pyiqa', (
        'Run this check against a wheel, outside the editable installation'
    )
    assert pyiqa.get_dataset_info('csiq')['type'] == 'GeneralFRDataset'
    assert SimpleTokenizer().encode('image quality')
    architectures = {
        pyiqa.get_metric_info(n)['architecture'] for n in pyiqa.list_models()
    }
    for arch in sorted(architectures):
        _lazy_import_arch(arch)
        assert arch in ARCH_REGISTRY, f'Could not load {arch} from the wheel'

    target = torch.full((1, 3, 32, 32), 0.1)
    score = pyiqa.create_metric('psnr', device='cpu')(target, torch.zeros_like(target))
    assert abs(score.item() - 20) < 1e-4

    with TemporaryDirectory() as directory:
        root = Path(directory)
        Image.new('RGB', (32, 32), 'white').save(root / 'target.png')
        Image.new('RGB', (32, 32), 'black').save(root / 'ref.png')
        subprocess.run(
            [
                'pyiqa',
                'psnr',
                'entropy',
                '-t',
                'target.png',
                '-r',
                'ref.png',
                '--device',
                'cpu',
                '-o',
                'scores.json',
            ],
            cwd=root,
            check=True,
        )
        result = json.loads((root / 'scores.json').read_text())
        assert result['images'][0]['scores'] == {'psnr': 0.0, 'entropy': 0.0}
        subprocess.run(
            ['pyiqa-gmad', '--help'], cwd=root, check=True, stdout=subprocess.DEVNULL
        )
    print(
        f'Installed wheel passed checks for {len(architectures)} architectures and both CLIs.'
    )


if __name__ == '__main__':
    main()
