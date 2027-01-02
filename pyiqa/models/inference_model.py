"""Callable inference wrapper for configured image quality assessment metrics."""

import torch

from pyiqa.default_model_configs import DEFAULT_CONFIGS
from pyiqa.metric_info import resolve_input_type

from pyiqa.archs import build_network
from pyiqa.utils.img_util import imread2tensor

from pyiqa.losses.loss_util import reduce_loss, weight_reduce_loss
from pyiqa.archs.arch_util import load_pretrained_network


class InferenceModel(torch.nn.Module):
    """Callable inference wrapper around a configured FR or NR IQA network.

    Image paths are decoded to RGB tensors; tensor inputs must have shape
    ``(N, C, H, W)`` and values in ``[0, 1]`` unless range checking is disabled.
    Full-reference metrics receive ``target`` followed by ``ref``. Gradient
    propagation is disabled unless the wrapper is created with ``as_loss=True``.
    """

    def __init__(
        self,
        metric_name,
        as_loss=False,
        loss_weight=None,
        loss_reduction='mean',
        device=None,
        seed=123,
        check_input_range=True,
        **kwargs,  # Other metric options
    ):
        """Initialize a metric using its default configuration and overrides.

        Args:
            metric_name (str): Key in ``DEFAULT_CONFIGS``.
            as_loss (bool): Enable gradients and apply loss reduction.
            loss_weight (float or Tensor, optional): A scalar multiplier applied
                after reduction or a tensor of element-wise weights.
            loss_reduction (str): How to reduce the loss (``'none'``, ``'mean'``,
                or ``'sum'``).
            device (str or torch.device, optional): Inference device.
            seed (int): Seed used by stochastic metric implementations.
            check_input_range (bool): Validate ordinary inputs against ``[0, 1]``.
            **kwargs: Architecture options overriding this metric's defaults.
        """
        super(InferenceModel, self).__init__()

        if metric_name not in DEFAULT_CONFIGS:
            raise KeyError(f'Unknown metric: {metric_name}')

        self.metric_name = metric_name
        metric_cfg = DEFAULT_CONFIGS[metric_name]

        self.lower_better = metric_cfg.get('lower_better', False)
        self.score_range = metric_cfg.get('score_range')
        mode_override = kwargs.pop('metric_mode', None)
        self.metric_mode = metric_cfg.get('metric_mode') or mode_override
        if self.metric_mode is None:
            raise ValueError(f'`metric_mode` must be provided for metric: {metric_name}')

        net_opts = {**metric_cfg['metric_opts'], **kwargs}
        self.input_type = resolve_input_type(net_opts['type'], self.metric_mode)

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        self.as_loss = as_loss
        self.loss_weight = loss_weight
        self.loss_reduction = loss_reduction
        if net_opts['type'] == 'Compare2Score':
            self.as_loss = True
            self.loss_reduction = 'none'
        # disable input range check when used as loss
        self.check_input_range = check_input_range if not self.as_loss else False

        self.net = build_network(net_opts)
        self.net = self.net.to(self.device)
        self.net.eval()

        self.seed = seed

        # Follows `.to()` so that inputs are sent to the current device, without adding
        # a trainable parameter or a state dict entry.
        self.register_buffer(
            'dummy_param', torch.empty(0, device=self.device), persistent=False
        )
        self.eps = 1e-6

    def load_weights(self, weights_path, weight_keys='params'):
        """Load pretrained weights into the wrapped network.

        Args:
            weights_path (str): Local checkpoint path or supported URL.
            weight_keys (str or None): Checkpoint key containing model weights;
                use ``None`` when the checkpoint itself is a state dictionary.
        """
        load_pretrained_network(self.net, weights_path, weight_keys=weight_keys)

    def is_valid_input(self, x):
        """Validate a batched image tensor's type, shape, channels, and range."""
        if x is not None:
            assert isinstance(x, torch.Tensor), 'Input must be a torch.Tensor'
            assert x.dim() == 4, 'Input must be 4D tensor (B, C, H, W)'
            assert x.shape[1] in [1, 3], 'Input must be RGB or gray image'

            if self.check_input_range:
                assert x.min() > -self.eps and x.max() < 1 + self.eps, (
                    f'Input must be normalized to [0, 1], but got min={x.min():.4f}, max={x.max():.4f}'
                )

    def _to_batched_tensor(self, img):
        """Convert an image path to a one-image RGB batch; leave tensors intact."""
        if torch.is_tensor(img):
            return img
        return imread2tensor(img, rgb=True).unsqueeze(0)

    def _image_tensor(self, image, device):
        """Decode and validate one image argument before device transfer."""
        image = self._to_batched_tensor(image)
        self.is_valid_input(image)
        return image.to(device)

    def _forward_metric(self, target, ref, **kwargs):
        """Keep collection paths intact and decode only required image inputs."""
        device = self.dummy_param.device
        if self.input_type == 'folder_pair':
            # FID can use dataset statistics instead of a second folder.
            return self.net(target, ref, device=device, **kwargs)
        if self.input_type == 'folder':
            return self.net(target, device=device, **kwargs)

        target = self._image_tensor(target, device)
        if self.input_type in ('image_pair', 'comparison'):
            assert ref is not None, 'Please specify reference image for Full Reference metric'
            return self.net(target, self._image_tensor(ref, device), **kwargs)
        return self.net(target, **kwargs)

    def forward(self, target, ref=None, **kwargs):
        """Score images or collections according to ``self.input_type``.

        Args:
            target: Image path, ``(N, C, H, W)`` tensor or collection directory.
            ref: Reference image for a full-reference metric, second image
                for a comparison, or reference folder for a distribution metric.
            **kwargs: Network arguments such as ``caption_list`` for CLIPScore
                or ``dataset_name`` for precomputed FID statistics.

        Returns:
            Image metrics generally return one tensor score per sample.
            FGResQ comparisons return two qualities, a rank and its probability.
            FID returns a distance and Inception Score returns a dictionary.
            Loss mode applies the requested weighting and reduction to scores.
        """
        # Keep metric inference reproducible, including models with CUDA kernels
        # whose default benchmark selection may otherwise vary between runs.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            with torch.set_grad_enabled(self.as_loss):
                output = self._forward_metric(target, ref, **kwargs)

            if self.as_loss:
                if isinstance(output, tuple):
                    output = output[0]
                if isinstance(self.loss_weight, (int, float)):
                    return self.loss_weight * reduce_loss(output, self.loss_reduction)
                return weight_reduce_loss(output, self.loss_weight, self.loss_reduction)
            return output
