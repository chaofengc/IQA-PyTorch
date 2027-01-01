"""Capabilities for default metric configurations, independent of model weights."""

from copy import deepcopy

from .default_model_configs import DEFAULT_CONFIGS

# Input gradients refer to the first image with as_loss=True. Keep support
# explicit so an unreviewed architecture never silently becomes a loss.
_BATCHED_WITH_GRADIENTS = {
    'AHIQ',
    'ARNIQA',
    'BRISQUE',
    'CFANet',
    'CKDN',
    'CLIPIQA',
    'CLIPScore',
    'CNNIQA',
    'CW_SSIM',
    'DBCNN',
    'DISTS',
    'DMM',
    'DSS',
    'DeepDC',
    'FGResQ',
    'FSIM',
    'GMSD',
    'HaarPSI',
    'HyperNet',
    'ILNIQE',
    'IW_SSIM',
    'JLD',
    'LARIQA',
    'LAIONAes',
    'LIQE',
    'LPIPS',
    'MAD',
    'MANIQA',
    'MDSI',
    'MS_GMSD',
    'MS_SSIM',
    'MS_SWD_learned',
    'MUSIQ',
    'MetaIQA',
    'NIMA',
    'NIQE',
    'NLPD',
    'NOVA',
    'PAQ2PIQ',
    'PSNR',
    'PSNR_HVS',
    'PieAPP',
    'QualiCLIP',
    'SRSIM',
    'SSIM',
    'STLPIPS',
    'TReS',
    'UNIQUE',
    'UQI',
    'URanker',
    'VIF',
    'VIFp',
    'VSI',
    'WaDIQaM',
    'ZSIQA',
}
_BATCHED_WITHOUT_GRADIENTS = {
    'BLIINDS2',
    'DIIVINE',
    'Entropy',
    'NRQM',
    'PI',
    'PIQE',
    'QReAlign',
    'ScoreLens',
    'SSEQ',
}
_SINGLE_IMAGE = {'AFINE', 'Compare2Score', 'MACLIP', 'QAlign'}

# Lower bounds on both spatial dimensions, in pixels, before any overrides.
_MIN_SIZE = {
    'BLIINDS2': 4,
    'DIIVINE': 60,
    'DSS': 8,
    'IW_SSIM': 176,
    'JLD': 14,
    'LIQE': 224,
    'MACLIP': 224,
    'MS_GMSD': 8,
    'MS_SSIM': 161,
    'NIQE': 96,
    'PSNR': 1,
    'PSNR_HVS': 8,
    'PieAPP': 64,
    'SRSIM': 16,
    'SSIM': 11,
    'UQI': 8,
    'VIFp': 41,
    'WaDIQaM': 33,  # Evaluation patch loops exclude the final position.
}

_INPUT_TYPES = {
    'FID': 'folder_pair',
    'InceptionScore': 'folder',
    'CLIPScore': 'image_text',
}
INPUT_TYPES = (
    'image',
    'image_pair',
    'image_text',
    'comparison',
    'folder',
    'folder_pair',
)

_NOTES = {
    'AFINE': 'Height and width must be multiples of 32.',
    'BRISQUE': 'Gradients through rounded features are approximate.',
    'CLIPScore': 'Pass one caption per image using caption_list.',
    'DMM': 'Gradients flow through the distorted image. Near-repeated singular directions are pooled.',
    'DeepDC': 'Gradients flow through the distorted image only.',
    'FID': 'Compare two distributions. File names and counts may differ.',
    'ILNIQE': 'RGB only. Gradients can be large.',
    'InceptionScore': 'Returns the mean and standard deviation across splits.',
    'JLD': 'Center crop to a multiple of 14.',
    'MACLIP': 'Requires CUDA. Returns one aggregate score.',
    'NIQE': 'Requires complete 96 × 96 blocks. Some images yield undefined scores.',
    'NOVA': 'Reference views may differ in size and alignment.',
    'PIQE': 'Pixel rounding blocks useful input gradients.',
    'QAlign': 'Requires CUDA for the default inference path.',
    'QReAlign': 'Processes each image in the batch separately.',
    'ScoreLens': 'Set domain="koniq" for quality or domain="ava" for aesthetics.',
    'ZSIQA': 'Sides below 224 are upsampled. Set `distance` to l2, cos, skld, jsd, wsd or swd.',
}


def resolve_input_type(architecture, metric_mode):
    """Return the input type for an architecture and its configured mode.

    A metric alias can have any name. The architecture determines whether
    inputs are folders, captioned images or a pair for comparison. Other
    networks use the usual full-reference or no-reference image interface.
    """
    if architecture in _INPUT_TYPES:
        return _INPUT_TYPES[architecture]
    if metric_mode == 'FR':
        return 'comparison' if architecture == 'FGResQ' else 'image_pair'
    if metric_mode == 'NR':
        return 'image'
    raise ValueError(f'Unsupported metric mode: {metric_mode}')


def metric_capabilities(name):
    """Resolve architecture defaults and exceptions for individual variants."""
    config = DEFAULT_CONFIGS[name]
    opts = config['metric_opts']
    arch = opts['type']
    input_type = resolve_input_type(arch, config['metric_mode'])
    note = _NOTES.get(arch, '')
    batch = gradients = None
    if arch in _BATCHED_WITH_GRADIENTS or arch in _BATCHED_WITHOUT_GRADIENTS:
        batch = True
        gradients = arch in _BATCHED_WITH_GRADIENTS
    elif arch in _SINGLE_IMAGE:
        batch = False
        if arch != 'MACLIP':
            gradients = False
    elif input_type in ('folder', 'folder_pair'):
        gradients = False

    if arch == 'CFANet' and 'gfiqa' in opts.get('model_name', ''):
        batch = gradients = False
        note = 'Default face alignment requires one image and disables gradients.'
    elif input_type == 'comparison':
        gradients = False
        note = 'Returns two quality scores, a discrete rank and its probability.'
    elif name == 'ms_gmsdc':
        note = 'RGB only.'

    return {
        'input_type': input_type,
        'differentiable': gradients,
        'supports_batch': batch,
        'min_size': _MIN_SIZE.get(arch),
        'notes': note,
    }


def get_metric_info(metric_name):
    """Return a JSON-compatible snapshot without loading weights or building a model.

    The result includes the default architecture options, score direction and
    approximate range. ``differentiable`` describes target-image gradients with
    ``as_loss=True``. ``supports_batch`` means multiple samples per image call.
    ``min_size`` is a lower bound for each side in pixels. A value of ``None``
    indicates an unknown or inapplicable capability. Overrides can change these
    properties. Unknown names raise ``KeyError``.
    """
    if metric_name not in DEFAULT_CONFIGS:
        raise KeyError(f'Unknown metric: {metric_name}')
    config = DEFAULT_CONFIGS[metric_name]
    return {
        'name': metric_name,
        'architecture': config['metric_opts']['type'],
        'metric_mode': config['metric_mode'],
        'lower_better': config.get('lower_better', False),
        'score_range': config.get('score_range'),
        'metric_opts': deepcopy(config['metric_opts']),
        **metric_capabilities(metric_name),
    }
