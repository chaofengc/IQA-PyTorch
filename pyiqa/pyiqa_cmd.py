import argparse
from pyiqa.api_helpers import create_metric, list_models
from pyiqa.default_model_configs import DEFAULT_CONFIGS
from pyiqa.utils.img_util import image_paths

from tqdm import tqdm
import numpy as np
from datetime import datetime
from pprint import pprint


def main():
    """Evaluate one or more metrics from image paths or directories."""
    parser = argparse.ArgumentParser(
        description='Test image quality metrics', allow_abbrev=False
    )

    # required input arguments
    parser.add_argument('metric', nargs='*', help='Name(s) of metric(s) to evaluate')
    parser.add_argument(
        '-t', '--target', type=str, help='Path to target image file or folder'
    )
    parser.add_argument(
        '-r',
        '--ref',
        type=str,
        default=None,
        help='Path to reference image file or folder (optional)',
    )

    # metric specific options
    parser.add_argument(
        '--isc_splits',
        type=int,
        default=10,
        help='Number of splits for Inception Score calculation',
    )
    parser.add_argument(
        '--fid_mode',
        type=str,
        default='clean',
        help='Image resize mode for FID: clean, legacy_pytorch, or legacy_tensorflow',
    )

    # common options
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to run metrics on (e.g., cpu, cuda)',
    )
    parser.add_argument(
        '-v', '--verbose', action='store_true', help='Enable verbose output'
    )
    parser.add_argument(
        '-ls', '--list_models', action='store_true', help='List available metric models'
    )

    args = parser.parse_args()

    if args.list_models:
        pprint(list_models(), compact=True)
        return

    if not args.metric or not args.target:
        parser.error('Specify at least one metric and --target')
    for name in args.metric:
        if name not in DEFAULT_CONFIGS:
            parser.error(f'Unknown metric: {name}')
        config = DEFAULT_CONFIGS[name]
        if not args.ref and (
            config.get('metric_mode') == 'FR' or config['metric_opts']['type'] == 'FID'
        ):
            parser.error(f'{name} requires --ref')

    image_metrics = [
        DEFAULT_CONFIGS[name]
        for name in args.metric
        if DEFAULT_CONFIGS[name]['metric_opts']['type'] not in ('FID', 'InceptionScore')
    ]
    if image_metrics:
        needs_pairs = any(config.get('metric_mode') == 'FR' for config in image_metrics)
        try:
            target_list, ref_list = image_paths(
                args.target, args.ref if needs_pairs else None
            )
        except ValueError as exc:
            parser.error(str(exc))

    def get_time():
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    print(f'[{get_time()}] ===> Loading metrics: {args.metric}')
    metric_func_list = {}
    for metric in args.metric:
        metric_func = create_metric(metric, device=args.device)
        metric_func_list[metric] = metric_func
    print(f'[{get_time()}] ===> Metrics loaded: {args.metric}')

    results = {}
    # Distribution metrics consume directories/statistics directly rather than
    # producing one score per corresponding image pair.
    for name in list(metric_func_list):
        if DEFAULT_CONFIGS[name]['metric_opts']['type'] == 'FID':
            metric_func = metric_func_list.pop(name)
            results[name] = metric_func(
                args.target, args.ref, mode=args.fid_mode, verbose=args.verbose
            )
    if 'inception_score' in metric_func_list:
        metric_func = metric_func_list.pop('inception_score')
        result = metric_func(args.target, splits=args.isc_splits, verbose=args.verbose)
        results['inception_score'] = result

    if not metric_func_list:
        pprint(results)
        return

    for metric, func in metric_func_list.items():
        pbar = tqdm(total=len(target_list), unit='image')

        all_results = {}
        if args.ref is None or func.metric_mode == 'NR':
            tmp_result = []
            for target in target_list:
                score = func(target).item()
                tmp_result.append(score)
                if args.verbose:
                    all_results[target] = score

                pbar.update(1)
                pbar.set_description(
                    f'[{get_time()}] Testing {metric} with input {target:>20}'
                )
        else:
            tmp_result = []
            for target, ref in zip(target_list, ref_list):
                score = func(target, ref).item()
                tmp_result.append(score)
                if args.verbose:
                    all_results[f'{target} | {ref}'] = score

                pbar.update(1)
                pbar.set_description(
                    f'[{get_time()}] Testing {metric} with input {target:>20}'
                )

        pbar.close()
        all_results['mean'] = np.mean(tmp_result)
        results[metric] = all_results

    pprint(results)


if __name__ == '__main__':
    main()
