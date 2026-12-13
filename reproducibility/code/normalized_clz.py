"""Pooled local linear CLZ estimates with the paper's normalized moments."""
from __future__ import annotations

import numpy as np

from optimized_clz_fit import observed_beta
from scb_core import LocalLinear, WindowSums


def normalized_clz_fit(model, grid, h):
    """Return (beta, standard error, residuals) for equation (E.1).

    Each visit has the same weight in the coefficient and residual fits.
    Raw kernel moments use 1/N and K_h. Their sandwich already contains
    the inverse design density, so no separate density estimate enters.
    """
    if not np.isfinite(h) or h <= 0:
        raise ValueError("The fitting bandwidth must be finite and positive.")
    N, p = len(model.t), model.p
    if np.all(model.w == model.n / N):
        pooled = model
    else:
        pooled = LocalLinear(model.sid, model.t, model.x, model.y, weighting="observation")
    beta = pooled.fit(grid, h).beta
    residual = pooled.y - np.sum(pooled.x * observed_beta(pooled, h), axis=1)

    # Evaluate both symmetric matrices from the same local window.
    i, j = np.triu_indices(p)
    xx = pooled.x[:, i] * pooled.x[:, j]
    marks = np.concatenate([xx, xx * residual[:, None] ** 2], axis=1)
    moments = WindowSums(pooled.t, marks, 2).moment(grid, h, 0) / N
    omega, lam = np.empty((2, len(grid), p, p))
    omega[:, i, j] = omega[:, j, i] = moments[:, :len(i)]
    lam[:, i, j] = lam[:, j, i] = moments[:, len(i):]
    inv = np.linalg.inv(omega)
    # The Epanechnikov kernel has squared L2 norm 3/5.
    variance = np.diagonal(inv @ lam @ inv, axis1=1, axis2=2) * .6 / (N * h)
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise FloatingPointError("Invalid normalized CLZ variance")
    if not np.isfinite(beta).all() or not np.isfinite(residual).all():
        raise FloatingPointError("Invalid pooled CLZ fit")
    return beta, np.sqrt(variance), residual
