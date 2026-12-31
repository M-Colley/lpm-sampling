"""Spatial balance diagnostics and a spatially unaware baseline design."""

from __future__ import annotations

import numpy as np

__all__ = ["spatial_balance", "systematic_pps"]


def systematic_pps(pi, rng=None, return_mask=False):
    """Randomised systematic pps sampling -- the spatially *unaware* baseline.

    Permutes the units at random, walks the cumulative sum of pi and takes the
    units straddling ``u, u+1, ..., u+n-1`` for ``u ~ Uniform(0, 1)``.  Gives
    exactly n units and respects the inclusion probabilities, but ignores the
    coordinates entirely -- which is exactly what LPM is meant to improve on.
    """
    if rng is None:
        rng = np.random.default_rng()
    p = np.asarray(pi, dtype=float).ravel()
    N = p.size
    n = int(round(p.sum()))
    order = rng.permutation(N)
    cum = np.cumsum(p[order])
    marks = rng.random() + np.arange(n, dtype=float)
    picks = order[np.searchsorted(cum, marks, side="right")]
    mask = np.zeros(N, dtype=bool)
    mask[picks] = True
    if return_mask:
        return mask
    return np.flatnonzero(mask)


# --------------------------------------------------------------------------
# spatial balance
# --------------------------------------------------------------------------


def _owners_dense(block, selected):
    """Accumulate squared differences one axis at a time."""
    if block.shape[1] == 0:
        return np.zeros(len(block), dtype=np.intp)
    # Subtract before squaring to preserve small distances far from the origin.
    # Use the first axis as the accumulator and skip the scratch array in 1-D.
    d2 = np.subtract.outer(block[:, 0], selected[:, 0])
    np.square(d2, out=d2)
    if block.shape[1] > 1:
        delta = np.empty_like(d2)
        for axis in range(1, block.shape[1]):
            np.subtract.outer(block[:, axis], selected[:, axis], out=delta)
            np.square(delta, out=delta)
            d2 += delta
    return np.argmin(d2, axis=1)


def _can_skip_distances():
    """Keep full comparisons for strict errors and custom NumPy handlers."""
    errors = np.geterr()
    return errors["over"] in ("warn", "ignore") and errors["under"] == "ignore"


def _owners_1d(x, sites, first):
    """Find the nearest site, breaking ties in selection order as argmin does."""
    i = np.searchsorted(sites, x)
    left = np.square(x - sites[i - 1])
    right = np.square(x - sites[i])
    best = np.minimum(left, right)

    # Rounding can put several sites on the same side at the same distance.
    # Distances are monotone on each side. Check one further site to detect
    # such ties, then use the full comparison for the affected block.
    if np.any(np.square(x - sites[i - 2]) == best) or np.any(np.square(x - sites[i + 1]) == best):
        return None
    a, b = first[i - 1], first[i]
    return np.where(left == right, np.minimum(a, b), np.where(left < right, a, b))


def spatial_balance(pi, coords, selected, *, chunk=4096):
    """Voronoi spatial balance B (Stevens & Olsen); lower is better.

    Every unit of the frame is assigned to its nearest SELECTED unit.  For each
    selected unit i, ``v_i`` is the sum of the inclusion probabilities of the
    units assigned to it.  A perfectly balanced sample has every ``v_i == 1``
    (each selected unit "represents" exactly one unit's worth of probability),
    so::

        B = mean_i (v_i - 1)^2

    Parameters
    ----------
    pi : array_like, shape (N,)
    coords : array_like, shape (N, d) or (N,)
    selected : array_like
        Indices of the selected units, or a boolean mask of length N.
    chunk : int
        Rows of the frame processed per block, to bound memory at O(chunk * n).

    Returns
    -------
    float
        B, or ``nan`` if nothing is selected.
    """
    p = np.asarray(pi, dtype=float).ravel()
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords.reshape(-1, 1)
    sel = np.asarray(selected)
    if sel.dtype == bool:
        sel = np.flatnonzero(sel)
    sel = sel.astype(np.intp).ravel()
    if sel.size == 0:
        return float("nan")

    S = coords[sel]
    # Sorting pays off for large 1-D samples and sufficiently large blocks.
    sites = None
    if (
        coords.shape[1] == 1
        and sel.size >= 128
        and min(chunk, len(coords)) >= 512
        and _can_skip_distances()
        and np.isfinite(S).all()
    ):
        sites, first = np.unique(S[:, 0], return_index=True)
        # Two sentinels per side let edge rows use the same four lookups.
        sites = np.concatenate(([-np.inf, -np.inf], sites, [np.inf, np.inf]))
        first = np.concatenate(([0, 0], first, [0, 0]))
    v = np.zeros(sel.size, dtype=float)
    for a in range(0, coords.shape[0], chunk):
        end = a + chunk
        block = coords[a:end]
        owner = None
        if sites is not None and np.isfinite(block).all():
            owner = _owners_1d(block[:, 0], sites, first)
        if owner is None:
            owner = _owners_dense(block, S)
        v += np.bincount(owner, weights=p[a:end], minlength=sel.size)
    return float(np.mean((v - 1.0) ** 2))
