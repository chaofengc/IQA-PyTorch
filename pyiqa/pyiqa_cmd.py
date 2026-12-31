"""Command-line evaluation for image and distribution metrics."""

import argparse
import csv
import json
import math
from pathlib import Path
from pprint import pprint

import numpy as np

from pyiqa.api_helpers import create_metric, list_models
from pyiqa.cli_inference import evaluate_images
from pyiqa.default_model_configs import DEFAULT_CONFIGS
from pyiqa.metric_info import get_metric_info
from pyiqa.utils.img_util import image_paths


def _parse_args(argv, demo):
    parser = argparse.ArgumentParser(
        description='Evaluate image quality metrics', allow_abbrev=False
    )
    parser.add_argument('metric', nargs='*', help='One or more metric names')
    parser.add_argument('-m', '--metric_name', help='Single metric name')
    parser.add_argument('-t', '--target', help='Target image or folder')
    parser.add_argument('-r', '--ref', help='Reference image or folder')
    parser.add_argument('--device', help='Inference device, e.g. cpu, cuda or mps')
    parser.add_argument(
        '-v', '--verbose', action='store_true', help='Print per-image scores'
    )
    query = parser.add_mutually_exclusive_group()
    query.add_argument(
        '--info', metavar='METRIC', help='Print default metric information as JSON'
    )
    query.add_argument('-ls', '--list_models', action='store_true', help='List metrics')
    parser.add_argument(
        '--isc_splits', type=int, default=10, help='Inception Score splits'
    )
    parser.add_argument('--fid_mode', default='clean', help='FID resize mode')
    parser.add_argument(
        '--batch-size',
        '--batch_size',
        type=int,
        help='Maximum images per batch (default 1 for image metrics)',
    )
    parser.add_argument(
        '--num-workers',
        '--num_workers',
        type=int,
        help='Image loader processes (default 0 for image metrics)',
    )
    parser.add_argument(
        '--sequential',
        action='store_true',
        help='Load one metric at a time, decoding images again for each',
    )
    parser.add_argument(
        '-o', '--output', type=Path, help='Write results to .csv or .json'
    )
    if demo:
        parser.add_argument('--metric_mode', help=argparse.SUPPRESS)
        parser.add_argument('--save_file', type=Path, help='Legacy filename,score CSV')

    args = parser.parse_args(argv)
    if args.info is not None:
        if args.info not in DEFAULT_CONFIGS:
            parser.error(f'Unknown metric: {args.info}')
        return parser, args
    if args.list_models:
        return parser, args
    if args.metric_name and args.metric:
        parser.error('Choose positional metrics or --metric_name')
    if args.metric_name:
        args.metric = [args.metric_name]
    if demo and not args.metric:
        args.metric = ['psnr']
    if not args.metric or not args.target:
        parser.error('Specify at least one metric and --target')
    if args.isc_splits < 1:
        parser.error('--isc_splits must be positive')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.num_workers is not None and args.num_workers < 0:
        parser.error('--num-workers must be nonnegative')
    if args.output and args.output.suffix.lower() not in ('.json', '.csv'):
        parser.error('--output must end in .json or .csv')
    if demo and args.save_file and (args.output or len(args.metric) != 1):
        parser.error('Use --save_file with a single metric and without --output')
    args.metric = list(dict.fromkeys(args.metric))
    args.paired = set()
    args.distributions = {}
    for name in args.metric:
        if name not in DEFAULT_CONFIGS:
            parser.error(f'Unknown metric: {name}')
        info = get_metric_info(name)
        input_type = info['input_type']
        if input_type == 'image_text':
            parser.error(
                f'{name} requires captions. Use the Python API with caption_list.'
            )
        if input_type == 'comparison':
            parser.error(
                f'{name} returns multiple values. Use the Python API for pair comparisons.'
            )
        if info['supports_batch'] is False and (args.batch_size or 1) > 1:
            parser.error(f'{name} supports one image at a time. Use --batch-size 1.')
        if input_type == 'image_pair':
            args.paired.add(name)
        elif input_type in ('folder', 'folder_pair'):
            args.distributions[name] = input_type
        if not args.ref and input_type in ('image_pair', 'folder_pair'):
            parser.error(f'{name} requires --ref')
    return parser, args


def _distribution_score(name, args):
    model = create_metric(name, device=args.device)
    options = {'verbose': args.verbose}
    for key in ('batch_size', 'num_workers'):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.distributions[name] == 'folder_pair':
        return float(model(args.target, args.ref, mode=args.fid_mode, **options))
    result = model(args.target, splits=args.isc_splits, **options)
    return {key: float(value) for key, value in result.items()}


def _evaluate(args):
    names = [n for n in args.metric if n not in args.distributions]
    targets, refs = [], None
    if names:
        targets, refs = image_paths(args.target, args.ref if args.paired else None)

    summary = {n: _distribution_score(n, args) for n in args.distributions}
    scores = {}
    if names:
        groups = [[n] for n in names] if args.sequential else [names]
        for group in groups:
            models = {n: create_metric(n, device=args.device) for n in group}
            scores.update(
                evaluate_images(
                    models,
                    targets,
                    refs,
                    args.batch_size or 1,
                    args.num_workers or 0,
                    paired=args.paired,
                )
            )
            del models
        summary.update({n: float(np.mean(values)) for n, values in scores.items()})
    return targets, refs, scores, summary


def _number(value):
    return value if math.isfinite(value) else None


def _save(path, targets, refs, scores, summary, paired):
    with path.open('w', encoding='utf-8', newline='') as file:
        if path.suffix.lower() == '.json':
            images = [
                {
                    'target': target,
                    'reference': refs[i] if refs else None,
                    'scores': {
                        name: _number(values[i]) for name, values in scores.items()
                    },
                }
                for i, target in enumerate(targets)
            ]
            totals = {
                name: {k: _number(v) for k, v in value.items()}
                if isinstance(value, dict)
                else _number(value)
                for name, value in summary.items()
            }
            json.dump(
                {'images': images, 'summary': totals}, file, indent=2, allow_nan=False
            )
            return

        writer = csv.writer(file)
        writer.writerow(['metric', 'target', 'reference', 'statistic', 'value'])
        for name, values in scores.items():
            for i, value in enumerate(values):
                writer.writerow(
                    [
                        name,
                        targets[i],
                        refs[i] if name in paired else '',
                        'image',
                        _number(value),
                    ]
                )
        for name, value in summary.items():
            if isinstance(value, dict):
                for key, number in value.items():
                    writer.writerow([name, '', '', key, _number(number)])
            else:
                writer.writerow(
                    [
                        name,
                        '',
                        '',
                        'mean' if name in scores else 'score',
                        _number(value),
                    ]
                )


def main(argv=None, *, demo=False):
    """Evaluate metrics from files or directories, including the legacy demo CLI."""
    parser, args = _parse_args(argv, demo)
    if args.info is not None:
        print(json.dumps(get_metric_info(args.info), indent=2, ensure_ascii=False))
        return
    if args.list_models:
        pprint(list_models(), compact=True)
        return
    try:
        targets, refs, scores, summary = _evaluate(args)
        if args.output:
            _save(args.output, targets, refs, scores, summary, args.paired)
        if demo and args.save_file:
            with args.save_file.open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                name = args.metric[0]
                if name in scores:
                    writer.writerows(
                        (Path(t).name, v) for t, v in zip(targets, scores[name])
                    )
                else:
                    writer.writerow((name, summary[name]))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    if demo and len(scores) == 1 and len(summary) == 1:
        name = args.metric[0]
        for target, score in zip(targets, scores[name]):
            print(f'{name} of {Path(target).name}: {score}')
        print(
            f'Average {name} score of {args.target} with {len(targets)} images is: {summary[name]}'
        )
        return

    results = dict(summary)
    for name, values in scores.items():
        details = {}
        if args.verbose or demo:
            for i, target in enumerate(targets):
                label = f'{target} | {refs[i]}' if name in args.paired else target
                details[label] = values[i]
        results[name] = {**details, 'mean': summary[name]}
    pprint(results)


if __name__ == '__main__':
    main()
