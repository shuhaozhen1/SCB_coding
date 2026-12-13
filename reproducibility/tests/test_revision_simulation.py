"""Independent checks of the normalized comparator and scalar evaluation sample."""
import numpy as np

import study
from normalized_clz import normalized_clz_fit
from scb_core import LocalLinear, bandwidth


def test_pooled_normalized_sandwich_at_unequal_visit_counts():
    rng = np.random.default_rng(957)
    sid = np.repeat(np.arange(80), np.tile([2, 4, 6, 8], 20))
    t = rng.uniform(size=len(sid))
    x = np.column_stack((np.ones_like(t), rng.normal(size=len(t))))
    y = t + x[:, 1] * t + rng.normal(size=len(t))
    model = LocalLinear(sid, t, x, y)
    grid = np.linspace(0, 1, 11)
    h = .31
    beta, se, residual = normalized_clz_fit(model, grid, h)

    # Direct dense kernel fits independently check both residuals and pooling.
    def weights(u):
        return .75 * np.maximum(1 - u ** 2, 0)

    def fit(s):
        u = (t - s) / h
        z = np.column_stack((x, u[:, None] * x))
        lhs = z.T * weights(u)
        return np.linalg.solve(lhs @ z, lhs @ y)[:2]

    expected_residual = y - np.sum(x * np.array([fit(s) for s in t]), axis=1)
    np.testing.assert_allclose(beta, np.array([fit(s) for s in grid]), atol=1e-10)
    np.testing.assert_allclose(residual, expected_residual, atol=1e-10)
    for j, s in enumerate(grid):
        w = weights((t - s) / h)
        inv = np.linalg.inv((x.T * w) @ x)
        middle = (x.T * (w * expected_residual ** 2)) @ x
        np.testing.assert_allclose(se[j] ** 2, .6 * np.diag(inv @ middle @ inv),
                                   rtol=1e-9, atol=1e-12)


def test_independent_scalar_evaluation_stream():
    row = study.one(("scalar", 200, 5, "normal", 0))
    assert row["stage"] == 3
    model, xi, ref_rng = study.generate_vcm(200, 5, 1, "normal", 0, stage=3)
    h = bandwidth(model.counts)
    fit = study.multiplier_band(model, study.GRID, h, B=2000, components=[0], multipliers=xi)
    _, se, q, knots = study.cai_hu(model, study.GRID, ref_rng, 2000)
    assert row["proposed"][0]["scale"] == 1
    assert row["comparator"]["J"] == knots
    np.testing.assert_allclose(row["proposed"][0]["aw"], 2 * fit["q"] * fit["se"].mean())
    np.testing.assert_allclose(row["comparator"]["aw"], 2 * q * se.mean())
