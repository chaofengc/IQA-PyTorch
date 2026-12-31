"""Benchmark script measuring per-metric inference time and GPU memory."""

import argparse
import gc
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
from PIL import Image
import torch
from tqdm import tqdm

import pyiqa
from pyiqa.utils import scandir_images


def prepare_benchmark_images(file_list, output_dir):
    if len(file_list) < 2:
        raise ValueError('At least two benchmark images are required')
    images = []
    for index, path in enumerate(file_list):
        with Image.open(path) as image:
            width, height = image.size
            width -= width % 32
            height -= height % 32
            if not width or not height:
                raise ValueError(f'Benchmark image is smaller than 32 pixels: {path}')
            output_path = Path(output_dir) / f'{index}.png'
            image.convert('RGB').crop((0, 0, width, height)).save(output_path)
            images.append(str(output_path))
    return images


def time_benchmark(device, col_name=None):
    """Time each metric on the sample images and update the results CSV."""
    save_file = './tests/Efficiency_benchmark.csv'
    time_sum = pd.read_csv(save_file, index_col='Method')

    file_list = scandir_images('./tests/test_efficiency_img_dir')
    exclude_filters = [
        'fid',
        'fid_dinov2',
        'sfid',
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
    if backend == 'cpu':
        exclude_filters += ['compare2score', 'maclip']
    metric_list = pyiqa.list_models(exclude_filters=exclude_filters)

    with TemporaryDirectory(prefix='pyiqa-efficiency-') as temp_dir:
        images = prepare_benchmark_images(file_list, temp_dir)
        pbar = tqdm(metric_list)
        for metric_name in pbar:
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            metric_func = pyiqa.create_metric(metric_name, device=device)

            pbar.set_description(f'Testing {metric_name} on {device}')
            process_time = []
            for img_path in images:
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
