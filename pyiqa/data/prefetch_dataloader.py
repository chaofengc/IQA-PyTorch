"""Prefetching data loaders and prefetchers."""

import queue as Queue
import threading
import torch
from torch.utils.data import DataLoader


class PrefetchGenerator(threading.Thread):
    """A general prefetch generator.

    Ref:
    https://stackoverflow.com/questions/7323664/python-generator-pre-fetch

    Args:
        generator: Python generator.
        num_prefetch_queue (int): Number of prefetch queue.
    """

    def __init__(self, generator, num_prefetch_queue):
        """Initialize the prefetch generator and start the background thread.

        Args:
            generator: Python generator to prefetch from.
            num_prefetch_queue (int): Number of prefetch queue.
        """
        threading.Thread.__init__(self)
        self.queue = Queue.Queue(num_prefetch_queue)
        self.generator = generator
        self.daemon = True
        self.start()

    def run(self):
        """Consume the wrapped generator and enqueue items until exhausted."""
        for item in self.generator:
            self.queue.put(item)
        self.queue.put(None)

    def __next__(self):
        """Return the next prefetched item or raise StopIteration when done."""
        next_item = self.queue.get()
        if next_item is None:
            raise StopIteration
        return next_item

    def __iter__(self):
        """Return the iterator itself."""
        return self


class PrefetchDataLoader(DataLoader):
    """Prefetch version of dataloader.

    Ref:
    https://github.com/IgorSusmelj/pytorch-styleguide/issues/5#

    Todo:
    Need to test on single gpu and ddp (multi-gpu). There is a known issue in
    ddp.

    Args:
        num_prefetch_queue (int): Number of prefetch queue.
        kwargs (dict): Other arguments for dataloader.
    """

    def __init__(self, num_prefetch_queue, **kwargs):
        """Initialize the prefetch data loader.

        Args:
            num_prefetch_queue (int): Number of prefetch queue.
            kwargs (dict): Other arguments for dataloader.
        """
        self.num_prefetch_queue = num_prefetch_queue
        super(PrefetchDataLoader, self).__init__(**kwargs)

    def __iter__(self):
        """Return a prefetch generator over the underlying loader batches."""
        return PrefetchGenerator(super().__iter__(), self.num_prefetch_queue)


class CPUPrefetcher:
    """CPU prefetcher.

    Args:
        loader: Dataloader.
    """

    def __init__(self, loader):
        """Initialize the CPU prefetcher.

        Args:
            loader: Dataloader to prefetch from.
        """
        self.ori_loader = loader
        self.loader = iter(loader)

    def next(self):
        """Return the next batch, or None when the loader is exhausted."""
        try:
            return next(self.loader)
        except StopIteration:
            return None

    def reset(self):
        """Reset the iterator to the beginning of the loader."""
        self.loader = iter(self.ori_loader)


class CUDAPrefetcher:
    """CUDA prefetcher.

    Ref:
    https://github.com/NVIDIA/apex/issues/304#

    It may consumes more GPU memory.

    Args:
        loader: Dataloader.
        opt (dict): Options.
    """

    def __init__(self, loader, opt):
        """Initialize the CUDA prefetcher and preload the first batch.

        Args:
            loader: Dataloader to prefetch from.
            opt (dict): Options, including ``num_gpu``.
        """
        self.ori_loader = loader
        self.loader = iter(loader)
        self.opt = opt
        self.stream = torch.cuda.Stream()
        self.device = torch.device('cuda' if opt['num_gpu'] != 0 else 'cpu')
        self.preload()

    def preload(self):
        """Load the next batch onto the configured device asynchronously."""
        try:
            self.batch = next(self.loader)  # self.batch is a dict
        except StopIteration:
            self.batch = None
            return None
        # put tensors to gpu
        with torch.cuda.stream(self.stream):
            for k, v in self.batch.items():
                if torch.is_tensor(v):
                    self.batch[k] = self.batch[k].to(
                        device=self.device, non_blocking=True
                    )

    def next(self):
        """Synchronize the stream and return the current batch while preloading."""
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.batch
        self.preload()
        return batch

    def reset(self):
        """Reset the iterator to the beginning of the loader and preload."""
        self.loader = iter(self.ori_loader)
        self.preload()
