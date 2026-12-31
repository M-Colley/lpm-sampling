"""Compare the sorted search with a full distance matrix."""

import os
import sys

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")

if SRC not in sys.path:
    sys.path.insert(0, SRC)

from lpm_sampling import spatial_balance  # noqa: E402


def test_line_keeps_selection_order_for_ties_and_duplicates():
    rng = np.random.default_rng(42)
    points = 1e9 + np.arange(1027) % 512
    selected = rng.permutation(np.arange(0, len(points), 4))
    weights = rng.random(len(points))
    for sample in (selected, np.isin(np.arange(len(points)), selected)):
        indices = np.flatnonzero(sample) if sample.dtype == bool else sample
        owners = np.square(points[:, None] - points[indices]).argmin(axis=1)
        for chunk in (512, 4096):
            totals = np.zeros(len(indices))
            for a in range(0, len(points), chunk):
                block = slice(a, a + chunk)
                totals += np.bincount(owners[block], weights[block], minlength=len(indices))
            expected = np.mean((totals - 1.0) ** 2)
            assert spatial_balance(weights, points, sample, chunk=chunk) == expected


def test_line_detects_rounded_ties_on_the_same_side():
    # The last site is geometrically closest to 1e20. All squared distances
    # round to the same value, so the first selected site must win.
    points = np.r_[np.arange(128.0), np.full(384, 1e20)]
    weights = np.zeros(len(points))
    weights[[0, -1]] = 1.0
    assert spatial_balance(weights, points, np.arange(128)) == 1.0


def test_strict_overflow_checks_distant_sites():
    # Neighbour distances are safe, but squaring the full range overflows.
    points = np.linspace(0, 2e154, 512)
    weights = np.full(512, 0.25)
    selected = np.arange(0, 512, 4)
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        spatial_balance(weights, points, selected)


def test_dense_owners_accumulate_all_axes():
    rng = np.random.default_rng(42)
    weights = rng.random(133)
    selected = rng.permutation(133)[:11]
    for dimensions in (0, 1, 2, 3, 5):
        x = rng.normal(size=(len(weights), dimensions))
        distances = np.square(x[:, None] - x[selected]).sum(axis=2)
        owners = distances.argmin(axis=1)
        totals = np.bincount(owners, weights, minlength=len(selected))
        assert spatial_balance(weights, x, selected) == np.mean((totals - 1.0) ** 2)
