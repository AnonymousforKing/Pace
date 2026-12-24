"""Pace feature extraction and source-only cross-fitted score models."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logit
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def summaries(seconds):
    # Each row has most recent seconds first, optional right-padding zero.
    assert seconds.ndim == 2 and min((seconds > 0).sum(1)) >= 4
    n = (seconds > 0).sum(1)
    valid = seconds[:, 1:] > 0
    d = seconds[:, :-1] - seconds[:, 1:]
    assert (d[valid] > 0).all()
    a = np.where(valid, d, np.nan)
    u = np.log1p(a)
    span = np.nansum(a, 1)
    mean = span / (n - 1)
    sd = np.nanstd(a, 1)
    sorted_d = np.sort(a, axis=1)
    same = np.sum(sorted_d[:, 1:] == sorted_d[:, :-1], 1)
    fields = [
        np.log1p(span),
        np.nanmin(u, 1),
        np.nanmax(u, 1),
        np.nanmean(u, 1),
        np.nanstd(u, 1),
        np.nanmedian(u, 1),
        np.nanmedian(np.abs(u - np.nanmedian(u, 1)[:, None]), 1),
        sd / (mean + sd),
        same / (n - 1),
        np.sum((d % 60 == 0) & valid, 1) / (n - 1),
        np.sum(a <= 30, 1) / (n - 1),
    ]
    for period in (60, 3600, 86400):
        R = np.abs((np.exp(2j * np.pi * (seconds % period) / period) * (seconds > 0)).sum(1)) / n
        fields.append((n * R**2 - 1) / (n - 1))
    return np.column_stack(fields)


def cheap(t4):
    assert t4.shape[1] == 4
    return np.column_stack([summaries(t4), np.log1p(-np.diff(t4, axis=1))])


def rich(t):
    x = cheap(t[:, :4])
    n = (t > 0).sum(1)
    a = summaries(t)
    return np.column_stack([x, n, a])


def clip(x):
    return np.clip(x, 1e-5, 1 - 1e-5)


def estimator(seed, kind):
    C = RandomForestClassifier if kind == "RF" else ExtraTreesClassifier
    return C(
        n_estimators=128,
        min_samples_leaf=4,
        bootstrap=True,
        oob_score=True,
        max_features="sqrt",
        random_state=seed,
        n_jobs=1,
    )


def hb(seed):
    return HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=8,
        min_samples_leaf=20,
        learning_rate=0.06,
        l2_regularization=1,
        early_stopping=False,
        random_state=seed,
    )


def model(kind, seed):
    return hb(seed) if kind == "HB" else estimator(seed, kind)


def full(t, a):
    ok = t > 0
    d = -np.diff(t, axis=1)
    features = [((t % p == 0) & ok).sum(1) / ok.sum(1) for p in [10, 60, 300, 3600]]
    features += [((d % p == 0) & ok[:, 1:]).sum(1) / (ok.sum(1) - 1) for p in [10, 300, 3600]]
    features += [((d <= 120) & ok[:, 1:]).sum(1) / (ok.sum(1) - 1)]
    h = rich(t)
    return np.c_[a, h], np.column_stack([h] + features)


def join(t):
    n = (t > 0).sum(1)
    gap = np.log1p(np.maximum(0, -np.diff(t[:, :5], axis=1)))
    jump = np.where(n > 4, np.abs(gap[:, 3] - np.median(gap[:, :3], axis=1)), 0.0)
    return np.c_[np.log(n), jump]


def visible(t, a):
    return np.c_[a, cheap(t[:, :4])]


def score(m, x):
    return clip(m.predict_proba(x)[:, 1])


def fit_logistic(x, y):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", tol=1e-8)
    ).fit(x, y)


def probability(m, x):
    return m.predict_proba(x)[:, 1]


def seconds(t):
    """Coerce rows of 4 to 20 distinct, newest-first Unix seconds. Right pad with zero."""
    a = np.asarray(t)
    if a.ndim != 2 or not 4 <= a.shape[1] <= 20 or not len(a):
        raise ValueError("Expected a nonempty matrix with 4 to 20 columns")
    if not np.isfinite(a).all() or np.any(a < 0) or np.any(a != a.astype(np.int64)):
        raise ValueError("Use whole nonnegative seconds")
    a = a.astype(np.int64, copy=False)
    if np.any(a[:, 3] <= 0) or np.any((a[:, 1:] > 0) & (a[:, 1:] >= a[:, :-1])):
        raise ValueError(
            "Need four distinct recent seconds and strictly older history with trailing zeros"
        )
    return np.pad(a, ((0, 0), (0, 20 - a.shape[1]))) if a.shape[1] < 20 else a


def profiles(x, n, kind):
    if kind == "RF":
        return np.empty((n, 0))
    x = np.asarray(x, dtype=float)
    if x.shape != (n, 3) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Profile requires n x 3 finite log1p counts")
    return x


def views(t, a):
    # Three visible base scores and two additional full-history scores.
    return (visible(t, a), *full(t[:, :4], a), *full(t, a))


def stack_inputs(base, extra=None):
    z = logit(clip(base))
    return z if extra is None else np.c_[z, extra]


def stacks(base, extra, y):
    z = stack_inputs(base, extra)
    return (fit_logistic(z[:, [0, 1, 2]], y), fit_logistic(z[:, list(range(7))], y))


def predict(stack, z):
    return clip(probability(stack, z))


@dataclass
class Scorer:
    kind: str
    models: tuple
    free: object
    paid: object
    reference: tuple | None

    def before(self, h, x=None):
        """Score one queue using just the four visible seconds and optional profile."""
        h = np.asarray(h)
        if h.ndim != 2 or h.shape[1] != 4:
            raise ValueError("before() accepts exactly four visible columns")
        h = seconds(h)[:, :4]
        a = profiles(x, len(h), self.kind)
        features = (visible(h, a), *full(h, a))
        raw = np.column_stack([score(m, z) for m, z in zip(self.models[:3], features)])
        return predict(self.free, stack_inputs(raw)), raw

    def after(self, t, x, p, raw):
        """Score the requested rows only. A row without a fifth timestamp keeps p."""
        if len(t) == 0:
            return np.empty(0)
        t = seconds(t)
        a = profiles(x, len(t), self.kind)
        paid = np.column_stack([score(m, z) for m, z in zip(self.models[3:], full(t, a))])
        q = predict(self.paid, stack_inputs(np.c_[raw, paid], join(t)))
        return np.where(t[:, 4] > 0, q, p)


def train(t, y, x=None, *, kind="RF", seed=14465, reference=False):
    """Fit on a labeled source. reference=True adds nested cross-fitting for stopping."""
    if kind not in ("RF", "ET", "HB"):
        raise ValueError("kind must be RF, ET or HB")
    t = seconds(t)
    y = np.asarray(y)
    if (
        y.shape != (len(t),)
        or not np.isin(y, [0, 1]).all()
        or min(np.sum(y == v) for v in (0, 1)) < 3
    ):
        raise ValueError("Supply one binary label per source row and at least three rows per class")
    y = y.astype(np.int64)
    a = profiles(x, len(t), kind)
    z = views(t, a)
    extra = join(t)
    families = (kind, kind, "HB", kind, "HB")
    offsets = (0, 1, 2, 1, 2)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed + 9000).split(z[0], y))
    base = np.empty((len(t), 5))
    for j, (u, v) in enumerate(folds):
        for i, (family, features) in enumerate(zip(families, z)):
            learner = model(family, seed + 10000 + 10 * j + offsets[i]).fit(features[u], y[u])
            base[v, i] = score(learner, features[v])
    free, paid = stacks(base, extra, y)
    models = tuple(
        model(family, seed + offset).fit(features, y)
        for family, offset, features in zip(families, offsets, z)
    )
    ref = None
    if reference:
        # Each held-out fold is absent from both levels of its reference predictions.
        block = np.empty(len(t), int)
        teachers = np.full((3, len(t), 5), np.nan)
        for j, (u, v) in enumerate(folds):
            block[v] = j
            for i, (family, features) in enumerate(zip(families, z)):
                learner = model(family, seed + 30000 + 10 * j + i).fit(features[v], y[v])
                teachers[j, u, i] = score(learner, features[u])
        p = np.empty(len(t))
        q = np.empty(len(t))
        for j, (u, v) in enumerate(folds):
            peer = 3 - j - block[u]
            sf, sp = stacks(teachers[peer, u], extra[u], y[u])
            w = stack_inputs(base[v], extra[v])
            p[v] = predict(sf, w[:, [0, 1, 2]])
            q[v] = predict(sp, w[:, list(range(7))])
        ref = (z[0], p, np.where(t[:, 4] > 0, q, p), y)
    return Scorer(kind, models, free, paid, ref)
