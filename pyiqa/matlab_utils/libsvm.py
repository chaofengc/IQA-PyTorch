"""Inference for LIVE's MATLAB LIBSVM RBF classifiers and regressors."""

from itertools import combinations
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn

from pyiqa.utils.download_util import load_file_from_url


def load_mat_model(path, url, filename, member):
    """Accept either a local .mat file or the author's release archive."""
    path = path or load_file_from_url(url, file_name=filename)
    if str(path).endswith('.mat'):
        return loadmat(path, simplify_cells=True)
    with ZipFile(path) as archive:
        with archive.open(member) as f:
            return loadmat(f, simplify_cells=True)


def _couple(pairwise):
    """Wu-Lin-Weng pairwise probability coupling with LIBSVM stopping rule."""
    k = pairwise.size(1)
    q = torch.diag_embed(pairwise.square().sum(1)) - pairwise * pairwise.transpose(1, 2)
    p = pairwise.new_full((len(q), k), 1 / k)
    eye = torch.eye(k, device=q.device, dtype=q.dtype)
    for _ in range(max(100, k)):
        qp = (q @ p.unsqueeze(-1)).squeeze(-1)
        error = (qp * p).sum(1, True) - qp
        active = error.abs().amax(1, True) >= 0.005 / k
        if not active.any():
            break
        for i in range(k):
            delta = ((qp * p).sum(1) - qp[:, i]) / q[:, i, i]
            delta = delta[:, None] * active
            p = (p + delta * eye[i]) / (1 + delta)
            qp = (qp + delta * q[:, i]) / (1 + delta)
    return p


class DistortionSVM(nn.Module):
    """Five distortion probabilities weight five distortion-specific regressors."""

    def __init__(self, classifier, regressors):
        """Initialize the distortion-aware SVM from LIBSVM model parameters.

        Args:
            classifier (dict): Loaded LIBSVM classifier parameters.
            regressors (list[dict]): Loaded distortion-specific regressor parameters.
        """
        super().__init__()
        models = [classifier, *regressors]

        def buffer(name, values):
            self.register_buffer(
                name, torch.as_tensor(np.asarray(values), dtype=torch.float32)
            )

        sv = [m['SVs'].toarray() for m in models]
        buffer('vectors', np.concatenate(sv))
        buffer(
            'gamma', [m['Parameters'][3] for m in models for _ in range(m['totalSV'])]
        )
        # Expand LIBSVM's compact one-vs-one representation once at load time.
        labels = classifier['nSV']
        offsets = np.cumsum([0, *labels])
        pairs = list(combinations(range(len(labels)), 2))
        coef = np.zeros((len(pairs) + len(regressors), len(self.vectors)))
        for row, (i, j) in enumerate(pairs):
            for label, column in [(i, j - 1), (j, i)]:
                sl = slice(offsets[label], offsets[label + 1])
                coef[row, sl] = classifier['sv_coef'][sl, column]
        start = offsets[-1]
        for row, m in enumerate(regressors, len(pairs)):
            end = start + m['totalSV']
            coef[row, start:end] = m['sv_coef']
            start = end
        buffer('coef', coef)
        buffer('rho', np.r_[classifier['rho'], [m['rho'] for m in regressors]])
        buffer('prob_a', classifier['ProbA'])
        buffer('prob_b', classifier['ProbB'])
        self.lengths = [m['totalSV'] for m in models]
        self.register_buffer('indices', torch.tensor(pairs).T.contiguous())

    def forward(self, features):
        """Predict quality scores from SVM kernel features.

        Args:
            features (torch.Tensor): Features of shape B x 6 x D for
                distortion-specific kernels, or B x 1 x D for shared scaling.

        Returns:
            torch.Tensor: Predicted quality scores of shape (B,).
        """
        # features is B x 6 x D (classifier first), or B x 1 x D for shared scaling.
        if features.size(1) == 1:
            dist = (features - self.vectors).square().sum(-1)
        else:
            dist = torch.cat(
                [
                    (f[:, None] - sv).square().sum(-1)
                    for f, sv in zip(
                        features.unbind(1), self.vectors.split(self.lengths)
                    )
                ],
                1,
            )
        predictions = (-dist * self.gamma).exp() @ self.coef.T - self.rho
        decisions, quality = predictions.split(
            [len(self.prob_a), len(self.lengths) - 1], 1
        )
        prob = torch.sigmoid(-decisions * self.prob_a - self.prob_b).clamp(
            1e-7, 1 - 1e-7
        )
        pairs = prob.new_zeros(len(prob), quality.size(1), quality.size(1))
        i, j = self.indices
        pairs[:, i, j] = prob
        pairs[:, j, i] = 1 - prob
        return (_couple(pairs) * quality).sum(1)
