"""Regression tests for the benchmark script without downloading model weights."""

import csv
import sys
from pathlib import Path

import pytest
import torch

import benchmark_results


@pytest.mark.parametrize('batch_size', [1, 2, 5])
def test_nan_score_only_excludes_its_own_label(batch_size, monkeypatch, tmp_path):
    """Test that a NaN score is excluded from the mean without dropping its label."""
    scores = torch.tensor([1.0, torch.nan, 3.0, 2.0, 4.0])
    labels = torch.tensor([1.0, 99.0, 2.0, 3.0, 4.0]).view(-1, 1)
    batches = [
        {'img': x, 'mos_label': y}
        for x, y in zip(scores.split(batch_size), labels.split(batch_size))
    ]
    monkeypatch.setattr(benchmark_results, 'build_dataset', lambda opts: batches)
    monkeypatch.setattr(
        benchmark_results, 'build_dataloader', lambda data, opts, num_gpu: data
    )
    # Like NIQE, return a scalar for a batch of one.
    monkeypatch.setattr(
        benchmark_results, 'create_metric', lambda *a, **kw: torch.squeeze
    )
    output = tmp_path / 'scores.csv'
    monkeypatch.chdir(Path(benchmark_results.__file__).parent)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'benchmark_results.py',
            '-m',
            'niqe',
            '-d',
            'csiq',
            '--save_result_path',
            str(output),
        ],
    )

    benchmark_results.main()

    with output.open(newline='') as f:
        rows = list(csv.reader(f))
    assert rows[1] == ['niqe', '0.8/0.8/0.6667']
