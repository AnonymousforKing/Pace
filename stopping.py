"""Optional Timing prefix selection from held-out source predictions, before lookup."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from planning import order


def inputs(x, p):
    o = order(p)
    k = round(0.05 * len(p))
    a = np.zeros(len(p), bool)
    a[o[:k]] = True
    rival = np.where(a, o[k], o[k - 1])
    return np.c_[x, p, p[rival], p - p[rival], a], a, rival


def simulate(ref, x, p, seed):
    X, P, Q, Y = ref
    sc = StandardScaler().fit(X)

    def coord(z, v):
        return np.c_[np.clip(sc.transform(z), -4, 4) / np.sqrt(17), logit(v)]

    near = cKDTree(coord(X, P)).query(coord(x, p), k=64, workers=1)[1]
    pick = np.random.default_rng(seed).integers(0, 64, (128, len(x)))
    ids = near[np.arange(len(x)), pick]
    change = (logit(Q) - logit(P))[ids]
    reply = np.where(change == 0, p[None, :], expit(logit(p)[None, :] + change))
    return reply, Y[ids]


def fit_value(reference):
    """Source fit of the Timing prefix value model."""
    x, p, q, y = reference
    X, a, r = inputs(x, p)
    move = ((q > p[r]) | ((q == p[r]) & (np.arange(len(p)) < r))).astype(int) - a
    return ExtraTreesRegressor(
        n_estimators=128,
        min_samples_leaf=4,
        max_features="sqrt",
        bootstrap=True,
        n_jobs=1,
        random_state=34279,
    ).fit(X, move * (y - p[r]))


def prefix(reference, x, p, priority, cap, *, tree=None, seed=94117):
    """Select a Pace prefix at price .01. Uses fixed scoring and no target outcomes."""
    sizes = [round(len(p) * z / 100) for z in (0, 1, 2, 5) if z <= cap]
    if tree is not None:
        values = tree.predict(inputs(x, p)[0]) - 0.01
        gains = np.r_[0.0, np.cumsum(values[priority])][sizes]
    else:
        if len(reference[0]) < 64:
            raise ValueError("The simulation needs at least 64 source rows")
        reply, label = simulate(reference, x, p, seed)
        k = round(0.05 * len(p))
        original = label[:, order(p)[:k]].sum(1)
        gains = [0.0]
        for m in sizes[1:]:
            v = np.broadcast_to(p, reply.shape).copy()
            s = priority[:m]
            v[:, s] = reply[:, s]
            b = np.argsort(-v, kind="stable", axis=1)[:, :k]
            hits = np.take_along_axis(label, b, axis=1).sum(1)
            gains.append(float((hits - original).mean() - 0.01 * m))
    return sizes[int(np.argmax(gains))]
