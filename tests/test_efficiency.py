"""Benchmark script measuring per-metric inference time and GPU memory."""

import argparse
import gc
from statistics import mean
from time import perf_counter

import pandas as pd
import torch
from tqdm import tqdm

import pyiqa
from pyiqa.utils import scandir_images


def time_benchmark(device, col_name=None):
    """Time each metric on the sample images and update the results CSV."""
    save_file = './tests/Efficiency_benchmark.csv'
    time_sum = pd.read_csv(save_file, index_col='Method')

    file_list = scandir_images('./tests/test_efficiency_img_dir')
    exclude_filters = [
        'fid',
        'fid_dinov2',
        'inception_score',
        'clipscore',
        'topiq_nr-face',
        'topiq_nr-face-v1',
        'topiq_nr_swin-face',
    ]
    backend = torch.device(device).type

    def synchronize():
        if backend == 'cuda':
            torch.cuda.synchronize(device)
        elif backend == 'mps':
            torch.mps.synchronize()

    use_cuda = backend == 'cuda'
    if not use_cuda:
        exclude_filters += ['qalign', 'qalign_4bit', 'qalign_8bit']
    metric_list = pyiqa.list_models(exclude_filters=exclude_filters)

    pbar = tqdm(metric_list)
    for metric_name in pbar:
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        metric_func = pyiqa.create_metric(metric_name, device=device)

        pbar.set_description(f'Testing {metric_name} on {device}')
        process_time = []
        for img_path in file_list:
            synchronize()
            start_time = perf_counter()
            metric_func(img_path, img_path)
            synchronize()
            process_time.append(perf_counter() - start_time)

        # Exclude the first image as a warm-up.
        time_sum.loc[metric_name, col_name or device] = round(mean(process_time[1:]), 4)
        del metric_func
        if use_cuda:
            peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
            time_sum.loc[metric_name, 'Peak GPU Mem (GB)'] = round(peak_gb, 4)
            torch.cuda.empty_cache()
        gc.collect()

    time_sum = time_sum.sort_values('cuda_v100')
    time_sum.to_csv(save_file)


if __name__ == '__main__':
    if __package__:
        from .device_utils import preferred_device
    else:
        from device_utils import preferred_device

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-d', '--device', type=str, default=preferred_device().type, help='test device.'
    )
    parser.add_argument(
        '-c', '--col_name', type=str, default=None, help='Result column name.'
    )

    args = parser.parse_args()

    time_benchmark(args.device, args.col_name)
