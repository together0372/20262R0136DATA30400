"""Lossless storage for retrieved candidates only. Model dimensions stay fixed."""

import numpy as np

# Empty cross-encoder slot and three unused attribute groups on this dataset.
EMPTY_COLUMNS = (81, 115, 119, 121)
ACTIVE = np.delete(np.arange(185), EMPTY_COLUMNS)


def shortlist(p, y):
    """Retain only the first 18 eligible IDs used by the four sampling bands."""
    train = y[2000:]
    assert len(p) == len(train)
    valid = np.isin(p, train) & (p != train[:, None])
    if valid.sum(1).min() < 18:
        raise ValueError("A training query has too few negatives")
    order = np.argsort(~valid, axis=1, kind="stable")[:, :18]
    return np.take_along_axis(p, order, 1).astype(np.uint16)


def encode(p, pair, dense, history):
    valid = p >= 0
    if np.any(pair[:, :, EMPTY_COLUMNS]):
        raise ValueError("A reserved feature is nonzero")
    if any(np.any(a[~valid]) for a in (pair, dense, history)):
        raise ValueError("Nonzero features on a padding slot")
    return dict(
        pair=np.ascontiguousarray(pair[valid][:, ACTIVE]),
        dense=dense[valid],
        history=history[valid],
    )


def restore(p, z):
    valid = p >= 0
    pair = np.zeros((*p.shape, 185), np.float32)
    dense = np.zeros(p.shape, np.float32)
    history = np.zeros((*p.shape, 69), np.float32)
    values = np.zeros((int(valid.sum()), 185), np.float32)
    values[:, ACTIVE] = z["pair"]
    pair[valid] = values
    dense[valid] = z["dense"]
    history[valid] = z["history"]
    return pair, dense, history
