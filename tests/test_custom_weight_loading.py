"""Tests for loading locally provided pretrained weights without downloads."""

import sys
import types

import torch
import transformers

import pyiqa
from pyiqa.archs.musiq_arch import MUSIQ
from pyiqa.archs.qrealign import qrealign_compat


def test_cnniqa_pretrained_flag(monkeypatch):
    """The training recipe disables weights, while True selects the default."""
    from pyiqa.archs import cnniqa_arch

    loads = []
    monkeypatch.setattr(
        cnniqa_arch,
        'load_pretrained_network',
        lambda net, path, *args: loads.append(path),
    )
    for pretrained in (False, None):
        cnniqa_arch.CNNIQA(pretrained=pretrained)
    assert not loads

    cnniqa_arch.CNNIQA(pretrained=True)
    cnniqa_arch.CNNIQA(pretrained='koniq10k')
    assert loads == [cnniqa_arch.default_model_urls['koniq10k']] * 2


def test_musiq_ava_loads_local_pretrained_model_path_without_downloading(
    monkeypatch, tmp_path
):
    """Test that MUSIQ AVA loads a local checkpoint without downloading."""
    # Construct a 10-class AVA-shaped MUSIQ state dict completely offline.
    template = MUSIQ(num_class=10, pretrained=False)
    ckpt_path = tmp_path / 'musiq_ava_local.pth'
    torch.save(template.state_dict(), ckpt_path)

    def _fail_if_download(*args, **kwargs):
        raise AssertionError('Unexpected remote weight download')

    monkeypatch.setattr('pyiqa.archs.arch_util.load_file_from_url', _fail_if_download)

    metric = pyiqa.create_metric(
        'musiq-ava', device='cpu', pretrained_model_path=str(ckpt_path)
    )
    assert isinstance(metric.net, MUSIQ)
    assert isinstance(metric.net.head, torch.nn.Sequential)
    assert metric.net.head[0].out_features == 10

    unpretrained = pyiqa.create_metric('musiq-ava', device='cpu', pretrained=False)
    assert isinstance(unpretrained.net.head, torch.nn.Sequential)
    assert unpretrained.net.head[0].out_features == 10
    unpretrained.load_weights(str(ckpt_path), weight_keys=None)

    direct_unpretrained = MUSIQ(pretrained=False)
    assert isinstance(direct_unpretrained.head, torch.nn.Linear)
    assert direct_unpretrained.head.out_features == 1


def test_qrealign_accepts_local_pretrained_model_path(monkeypatch, tmp_path):
    """Test that Q-ReAlign loads processor and model from a local directory."""
    local_dir = tmp_path / 'Q-ReAlign-Mini-0.8B'
    local_dir.mkdir()
    seen_paths = []

    class _DummyTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {'input_ids': [abs(hash(text)) % 1000 + 1]}

    class _DummyProcessor:
        tokenizer = _DummyTokenizer()

    class _DummyModel(torch.nn.Module):
        generation_config = None

    monkeypatch.setattr(qrealign_compat, 'ensure_qwen3_5', lambda: None)
    monkeypatch.setattr(
        qrealign_compat,
        'load_processor',
        lambda repo: seen_paths.append(('processor', repo)) or _DummyProcessor(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        'from_pretrained',
        classmethod(
            lambda cls, repo, **kwargs: seen_paths.append(('model', repo))
            or _DummyModel()
        ),
    )

    metric = pyiqa.create_metric(
        'qrealign', device='cpu', pretrained_model_path=str(local_dir)
    )
    assert seen_paths == [
        ('processor', str(local_dir)),
        ('model', str(local_dir)),
    ]
    assert metric.net.level_ids.shape == (5,)


def test_qalign_accepts_local_pretrained_model_path(monkeypatch, tmp_path):
    """Test that Q-Align loads model and processor from a local directory."""
    local_dir = tmp_path / 'one-align'
    local_dir.mkdir()
    seen_paths = []

    if 'icecream' not in sys.modules:
        fake_ic = types.ModuleType('icecream')
        fake_ic.ic = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, 'icecream', fake_ic)

    from pyiqa.archs import qalign_arch

    class _DummyModel(torch.nn.Module):
        generation_config = None

    monkeypatch.setattr(
        qalign_arch.MPLUGOwl2LlamaForCausalLM,
        'from_pretrained',
        classmethod(
            lambda cls, path, **kwargs: seen_paths.append(('model', path))
            or _DummyModel()
        ),
    )
    monkeypatch.setattr(
        qalign_arch.CLIPImageProcessor,
        'from_pretrained',
        classmethod(
            lambda cls, path, **kwargs: seen_paths.append(('processor', path))
            or object()
        ),
    )

    metric = pyiqa.create_metric(
        'qalign', device='cpu', pretrained_model_path=str(local_dir)
    )
    assert isinstance(metric.net, qalign_arch.QAlign)
    assert seen_paths == [
        ('model', str(local_dir)),
        ('processor', str(local_dir)),
    ]

    # Verify MPLUGOwl2LlamaForCausalLM.__init__ resolves tokenizer/processor from config._name_or_path.
    from pyiqa.archs.q_align import modeling_mplug_owl2
    from pyiqa.archs.q_align.configuration_mplug_owl2 import MPLUGOwl2Config

    inner_seen = []

    class _DummyLlamaTokenizer:
        def __call__(self, words):
            return {'input_ids': [[i + 1] for i, _ in enumerate(words)]}

    monkeypatch.setattr(
        modeling_mplug_owl2,
        'MPLUGOwl2LlamaModel',
        lambda cfg: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        modeling_mplug_owl2.LlamaTokenizer,
        'from_pretrained',
        classmethod(
            lambda cls, path, **kwargs: inner_seen.append(('tokenizer', path))
            or _DummyLlamaTokenizer()
        ),
    )
    monkeypatch.setattr(
        modeling_mplug_owl2.CLIPImageProcessor,
        'from_pretrained',
        classmethod(
            lambda cls, path, **kwargs: inner_seen.append(('image_processor', path))
            or object()
        ),
    )
    monkeypatch.setattr(
        modeling_mplug_owl2.MPLUGOwl2LlamaForCausalLM,
        'post_init',
        lambda self: None,
    )

    cfg = MPLUGOwl2Config(
        _name_or_path=str(local_dir),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        vocab_size=32,
    )
    modeling_mplug_owl2.MPLUGOwl2LlamaForCausalLM(cfg)
    assert inner_seen == [
        ('tokenizer', str(local_dir)),
        ('image_processor', str(local_dir)),
    ]
