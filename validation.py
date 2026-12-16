import numpy as np

from .metrics import mse
from .preprocessing import MyScaler


def my_kfold(n_samples, n_splits=5, shuffle=True, random_state=42):
    if not 2 <= n_splits <= n_samples:
        raise ValueError("2 <= n_splits <= n_samples")
    indices = np.arange(n_samples)
    if shuffle:
        indices = np.random.RandomState(random_state).permutation(indices)
    sizes = np.full(n_splits, n_samples // n_splits)
    sizes[: n_samples % n_splits] += 1
    start = 0
    for size in sizes:
        valid = np.sort(indices[start : start + size])
        train = np.setdiff1d(np.arange(n_samples), valid, assume_unique=True)
        yield train, valid
        start += size


def my_leave_one_out(n_samples):
    if n_samples < 2:
        raise ValueError("At least two samples are required")
    indices = np.arange(n_samples)
    for i in indices:
        yield indices[indices != i], np.array([i])


def cross_validate(X, y, splits, model_factory):
    X, y = np.asarray(X), np.asarray(y)
    oof = np.full(len(y), np.nan)
    seen = np.zeros(len(y), dtype=int)
    scores = []
    for train, valid in splits:
        scaler = MyScaler().fit(X[train])
        model = model_factory().fit(scaler.transform(X[train]), y[train])
        prediction = model.predict(scaler.transform(X[valid]))
        oof[valid] = prediction
        seen[valid] += 1
        scores.append(mse(y[valid], prediction))
    if not np.all(seen == 1):
        raise ValueError("Each sample must appear in validation exactly once")
    return np.asarray(scores), oof


def loo_press(X, y):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    design = np.column_stack([np.ones(len(X)), MyScaler().fit_transform(X)])
    U, singular, _ = np.linalg.svd(design, full_matrices=False)
    rank = singular > singular.max() * max(design.shape) * np.finfo(float).eps
    Q = U[:, rank]
    residual = y - Q @ (Q.T @ y)
    leverage = np.sum(Q**2, axis=1)
    if np.any(1 - leverage < 1e-10):
        raise ValueError("PRESS is undefined for unit leverage")
    return np.mean((residual / (1 - leverage)) ** 2)
