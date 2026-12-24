# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy==1.26.2", "scipy==1.15.2", "scikit-learn==1.2.2",
#   "joblib==1.2.0", "threadpoolctl==3.5.0"
# ]
# ///
"""Pace — choosing top-K refresh batches under snapshot access limits.

Run with Python 3.11. With uv, the dependency list above is automatic.
    uv run pace.py
    uv run pace.py train.npz queue.npz --kind RF --source RT --blocks
    uv run pace.py train.npz queue.npz --kind ET --source CR --depth 1
Alternatively, install the dependencies in a Python 3.11 environment.
    python -m pip install numpy==1.26.2 scipy==1.15.2 scikit-learn==1.2.2 joblib==1.2.0 threadpoolctl==3.5.0
    python pace.py

With no arguments the script runs a generated test. Supply two NumPy archives for
your own run. Each needs t, an n x 4..20 matrix of newest-first distinct
Unix seconds with trailing zeros. The first four are visible. The source
also needs a binary vector y. Profile (ET/HB) requires either counts, raw columns
[followers, following, statuses], or x, their precomputed log1p values.
Use --source FD for FediData, CR for Cresci 2017 or RT for the retweet source.
Row order breaks ties. Target labels are never read. Each JSON line contains
zero-based input row indices and scores. No results or checkpoints are saved.

For live use, call scorers.train and refresh. The lookup callback accepts
only selected row indices and returns up to 16 older timestamps per row.
The Python API takes log1p counts in x. Floating-point builds can affect
near-tied priorities. Fixed scoring is used for both optional stopping rules.
"""
import argparse
import json
import os

if __name__ == "__main__":
    for key in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np
import planning
import scorers
import stopping


def refresh(
    model,
    h,
    read,
    x=None,
    *,
    cap=10,
    r=None,
    retention=None,
    short=False,
    stop="fixed",
    simulation_seed=94117,
    tree=None
):
    """Select before lookup, then merge only the retained rows and replies.

    h contains exactly the four visible timestamps. x holds logged counts.
    r caps raw suffix rows. retention caps untouched alternatives.
    short trades fixed volume for the longest feasible initial prefix.
    """
    h = np.asarray(h)
    if h.ndim != 2 or h.shape[1] != 4 or len(h) < 11:
        raise ValueError("A queue needs at least 11 rows and four visible seconds per row")
    if cap not in (1, 2, 5, 10):
        raise ValueError("Use a ceiling of 1, 2, 5 or 10 percent")
    if stop not in ("fixed", "et", "simulation"):
        raise ValueError("Unknown stopping rule")
    h = scorers.seconds(h)[:, :4]
    a = scorers.profiles(x, len(h), model.kind)
    p, raw = model.before(h, a)
    return _acquire(
        model, h, a, p, raw, read, cap, r, retention, short, stop, simulation_seed, tree
    )


def _acquire(model, h, a, p, raw, read, cap, r, retention, short, stop, seed, tree):
    followers = None if model.kind == "RF" else a[:, 0]
    priority, quota, _ = planning.priorities(h, p, followers)
    m = round(len(p) * min(cap, quota) / 100)
    if stop != "fixed":
        if model.kind != "RF" or model.reference is None:
            raise ValueError("Timing stopping needs RF and train(..., reference=True)")
        if stop == "et" and tree is None:
            tree = stopping.fit_value(model.reference)
        m = stopping.prefix(
            model.reference,
            scorers.cheap(h),
            p,
            priority,
            cap,
            tree=tree if stop == "et" else None,
            seed=seed,
        )
    batch = planning.plan(p, priority, m, r=r, h=retention, short=short)
    ids = np.asarray(batch.requests, dtype=np.int64)
    if not len(ids):
        return batch, batch.finish([])
    # Materialize only the request payload before the history callback.
    times, profile, prior, base = h[ids], a[ids], p[ids], raw[ids]
    older = np.asarray(read(ids.copy()))
    if older.ndim != 2 or older.shape[0] != len(ids) or older.shape[1] > 16:
        raise ValueError("History must have one row per request and at most 16 columns")
    replies = model.after(np.column_stack((times, older)), profile, prior, base)
    return batch, batch.finish(replies)


def blocks(latest):
    """Six time-ordered blocks. Exclude the rounded earliest fifth in each."""
    for block in np.array_split(np.argsort(latest, kind="stable"), 6):
        yield np.sort(block[round(len(block) / 5) :])


def load(path, kind, training):
    with np.load(path, allow_pickle=False) as data:
        times = data["t"]
        if times.ndim != 2 or not 4 <= times.shape[1] <= 20:
            raise ValueError("t must have 4 to 20 columns")
        x = None
        if kind != "RF":
            if "counts" in data:
                x = np.log1p(np.maximum(data["counts"].astype(float), 0))
            else:
                x = data["x"]
        return times, scorers.profiles(x, len(times), kind), data["y"] if training else None


def source_seed(kind, source):
    if kind == "RF":
        return 14465 + int(source == "RT")
    if source == "RT":
        raise ValueError("RT has no profile features")
    return 104001 + int(source == "CR")


def run(args):
    t, x, y = load(args.train, args.kind, True)
    times, a, _ = load(args.target, args.kind, False)
    seed = source_seed(args.kind, args.source) if args.seed is None else args.seed
    model = scorers.train(t, y, x, kind=args.kind, seed=seed, reference=args.stop != "fixed")
    tree = stopping.fit_value(model.reference) if args.stop == "et" else None
    # The original protocol scores the visible snapshot before slicing queues.
    visible = scorers.seconds(times[:, :4])[:, :4]
    p, raw = model.before(visible, a)
    queues = blocks(visible[:, 0]) if args.blocks else [np.arange(len(times))]
    for j, b in enumerate(queues):
        if len(b) < 11:
            raise ValueError("Each current queue needs at least 11 rows")
        simulation_seed = [94117, ("FD", "CR", "RT").index(args.source), j]

        def read(ids):
            return times[b[ids], 4:]

        batch, top = _acquire(
            model,
            visible[b],
            a[b],
            p[b],
            raw[b],
            read,
            args.cap,
            args.depth,
            args.retain,
            args.short,
            args.stop,
            simulation_seed,
            tree,
        )
        print(
            json.dumps(
                dict(
                    block=j,
                    requests=[int(b[i]) for i in batch.requests],
                    suffix_reads=batch.suffix_reads,
                    alternatives=batch.alternatives,
                    top_k=[[int(b[i]), v] for i, v in top],
                )
            )
        )


def smoke():
    """Run training and acquisition on generated inputs and verify against full sorting."""
    rng = np.random.default_rng(237075)

    def events(n):
        gaps = rng.integers(1, 7200, (n, 20))
        t = 1700000000 - np.cumsum(gaps, axis=1)
        t[:, 4:][np.arange(16) >= rng.integers(0, 17, (n, 1))] = 0
        return t

    t = events(144)
    y = rng.permutation(np.arange(len(t)) % 2)
    q = events(80)
    x = np.log1p(rng.integers(0, 5000, (len(t), 3)))
    a = np.log1p(rng.integers(0, 5000, (len(q), 3)))
    for kind in ("RF", "ET", "HB"):
        model = scorers.train(
            t, y, x, kind=kind, seed=source_seed(kind, "FD"), reference=kind == "RF"
        )
        p, raw = model.before(q[:, :4], a)
        truth = model.after(q, a, p, raw)
        if not np.array_equal(p[q[:, 4] == 0], truth[q[:, 4] == 0]):
            raise RuntimeError("Missing-history fallback failed")
        modes = ["fixed", "et", "simulation"] if kind == "RF" else ["fixed"]
        for mode in modes:
            for r, limit, short in [(None, None, False), (1, 1, False), (0, 0, True)]:
                calls = []

                def read(ids):
                    calls.extend(ids.tolist())
                    return q[ids, 4:]

                batch, top = refresh(
                    model, q[:, :4], read, a, r=r, retention=limit, short=short, stop=mode
                )
                updated = p.copy()
                updated[calls] = truth[calls]
                gold = planning.order(updated)[: round(0.05 * len(p))]
                if (
                    tuple(calls) != batch.requests
                    or [i for i, v in top] != gold.tolist()
                    or not np.allclose([v for i, v in top], updated[gold], atol=1e-12, rtol=0)
                ):
                    raise RuntimeError("Refresh and full ordering disagree")
        print("PASS", kind, "source fit, selective history access and exact top-K")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("train", nargs="?")
    parser.add_argument("target", nargs="?")
    parser.add_argument(
        "--kind", choices=("RF", "ET", "HB"), default="RF", help="RF for Timing, ET/HB for Profile"
    )
    parser.add_argument(
        "--source", choices=("FD", "CR", "RT"), default="FD", help="source seed convention"
    )
    parser.add_argument("--seed", type=int, help="override training seed")
    parser.add_argument(
        "--cap", choices=(1, 2, 5, 10), type=int, default=10, help="request ceiling in percent"
    )
    parser.add_argument("--depth", type=int, help="raw suffix read limit")
    parser.add_argument("--retain", type=int, help="maximum number of retained alternatives")
    parser.add_argument("--short", action="store_true", help="stop at the first infeasible request")
    parser.add_argument(
        "--blocks", action="store_true", help="use six current queues as in the study"
    )
    parser.add_argument(
        "--stop", choices=("fixed", "et", "simulation"), default="fixed", help="Timing prefix rule"
    )
    args = parser.parse_args()
    if args.train is None and args.target is None:
        return smoke()
    if not args.train or not args.target:
        parser.error("Supply both the labeled source and target")
    if args.kind != "RF" and args.stop != "fixed":
        parser.error("Optional stopping is defined for Timing only")
    run(args)


if __name__ == "__main__":
    main()
