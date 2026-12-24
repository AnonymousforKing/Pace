"""Pace priority in queue coordinates and batch planning in visible rank coordinates."""
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
import numpy as np
from scipy.stats import rankdata


def rank(x):
    return rankdata(x, method="average") / len(x)


def order(v):
    return np.argsort(-v, kind="stable")


def cadence(h):
    assert h.ndim == 2 and h.shape[1] == 4 and np.all(h[:, 3] > 0)
    d = -np.diff(h, axis=1)
    assert np.all(d > 0)
    log_gaps = np.log1p(d)
    same = -np.min(abs(log_gaps - np.roll(log_gaps, 1, axis=1)), 1)
    grid = np.mean(d % 60 == 0, 1)
    minute = np.mean(h % 60 < 3, 1)
    # Keep the two arrays a fixed distance apart. With adjacent buffers,
    # NumPy can switch complex absolute-value kernels and split phase ties.
    workspace = np.empty((2, len(h)), dtype=np.complex128)
    phase = workspace[0].view(np.float64)[: len(h)]
    np.exp(2j * np.pi * (h % 60) / 60).mean(axis=1, out=workspace[1])
    np.abs(workspace[1], out=phase)
    return ((rank(same) + rank(grid) + rank(minute)) / 3 + rank(phase)) / 2, np.median(d)


def priorities(h, p, followers=None):
    n = len(p)
    k = round(0.05 * n)
    assert len(h) == n and 0 < k < n and np.isfinite(p).all()
    idx = order(p)
    a = np.zeros(n, bool)
    a[idx[:k]] = True
    threshold = np.where(a, p[idx[k]], p[idx[k - 1]])
    near = rank(-abs(p - threshold))
    cue, speed = cadence(h)
    if followers is not None:
        assert len(followers) == n and np.isfinite(followers).all()
        cue = rank(-followers)
        z = cue + near
        out = order(z)
        return np.r_[idx[:k], out[~a[out]]], 10, cue
    weight = 4 if speed <= 600 else 0.5
    signed = np.where(a, 1 - cue, cue)
    z = signed + weight * near
    return order(z), 5, cue


def greedy(order, k, m, h, r):
    """Independent two-quota greedy reference for a single depth."""
    if m == 0:
        return set()
    yes = set()
    used = inside = 0
    for i in order:
        if i < k and inside == h:
            continue
        if i < k + r and used == r:
            continue
        yes.add(i)
        used += i < k + r
        inside += i < k
        if len(yes) == m:
            return yes
    raise ValueError("no feasible batch")


def shorten(order, k, m, h, r):
    yes = set()
    total = inside = 0
    for i in order[:m]:
        if i < k and inside == h or i < k + r and total == r:
            break
        inside += i < k
        total += i < k + r
        yes.add(i)
    return yes


def depth(S, k):
    d = sum(i < k for i in S)
    a = d
    b = 0
    while a:
        a -= int(k + b not in S)
        b += 1
    return b, d


def compact(order, k, m):
    z = []
    tail = 0
    for i in order:
        if i < k + m:
            z.append(int(i))
        elif tail < m:
            z.append(int(i))
            tail += 1
    return z


def sweep(order, k, m, h):
    """Positions 0..k-1 are incumbents. Yield (r, removed, inserted) for successive edits.
    The first record holds the starting set instead of an insertion. All orders are strict.
    Input may omit deep suffix items below the first m priorities beyond k+m.
    """
    h = min(h, k, m)
    chosen = set()
    pool = []  # best unchosen safe keys, by priority
    unsafe = []  # selected prefix keys, worst priority first
    priority = {}
    count = 0
    for j, i in enumerate(order):
        if i < k:
            if count == h:
                continue
            count += 1
        if i < k + m:
            priority[i] = j
        if len(chosen) < m:
            chosen.add(i)
            if i < k + m:
                unsafe.append((-j, i))
        elif i >= k + m and len(pool) < m:
            pool.append((j, i))
    assert len(chosen) == m
    heapify(unsafe)
    heapify(pool)
    yield m, None, frozenset(chosen)
    for r in range(m - 1, -1, -1):
        i = k + r
        if i not in chosen:
            heappush(pool, (priority[i], i))
        while unsafe and unsafe[0][1] >= i:
            heappop(unsafe)
        # Lazy heap size includes selected keys that have become safe. Maintain the
        # exact count via K plus a moving boundary, independent of the heap.
        if r == m - 1:
            load = sum(v < k + m for v in chosen)
        load -= int(i in chosen)
        drop = add = None
        if load > r:
            assert load == r + 1
            _, drop = heappop(unsafe)
            _, add = heappop(pool)
            chosen.remove(drop)
            chosen.add(add)
            load -= 1
        yield r, drop, add


def list_sweep(order, k, m, h):
    """Identical exchange schedule using sorted Python lists. O(m) worst-case shifts per edit."""
    from bisect import insort

    h = min(h, k, m)
    count = 0
    selected = set()
    pos = {}
    left = []
    right = []
    for j, i in enumerate(order):
        if i < k:
            if count == h:
                continue
            count += 1
        if i < k + m:
            pos[i] = j
        if len(selected) < m:
            selected.add(i)
            if i < k + m:
                left.append(j)
        elif i >= k + m and len(right) < m:
            right.append(j)
    right.reverse()
    # left stores priority positions in increasing order, right in decreasing
    # preference as negative positions, so the best eligible key is last.
    right = [-j for j in right]
    yield m, None, frozenset(selected)
    for r in range(m - 1, -1, -1):
        v = k + r
        if v in selected:
            left.remove(pos[v])
        else:
            insort(right, -pos[v])
        out = add = None
        if len(left) > r:
            out = order[left.pop()]
            add = order[-right.pop()]
            selected.remove(out)
            selected.add(add)
        yield r, out, add


@dataclass(frozen=True)
class Plan:
    """Handoff state. Each retained row is a (row index, score) pair."""

    requests: tuple
    survivors: tuple
    suffix_reads: int
    alternatives: int

    def finish(self, replies):
        """Merge the returned scores in request order, without any snapshot access."""
        replies = np.asarray(replies, dtype=float)
        if replies.shape != (len(self.requests),) or not np.isfinite(replies).all():
            raise ValueError("Return exactly one finite score per request")
        updated = zip(self.requests, replies.tolist())
        ranked = sorted([*self.survivors, *updated], key=lambda row: (-row[1], row[0]))
        return ranked[: len(self.survivors)]


def reserve(ranked_rows, k, requests, r):
    """Read a cursor up to the kth untouched row. All requested rows are skipped."""
    requested = set(requests)
    keep = []
    for index, (key, value) in enumerate(ranked_rows):
        if index >= k + r:
            raise ValueError("Insufficient depth")
        if key not in requested:
            keep.append((int(key), float(value)))
            if len(keep) == k:
                break
    else:
        raise ValueError("Fewer than k untouched rows")
    return tuple(keep), index + 1 - k


def plan(p, priority, m, *, r=None, h=None, short=False):
    """Plan once before reading any history. All row numbers refer to queue input order."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    k = round(0.05 * n)
    if not 0 < k < n or p.shape != (n,) or not np.isfinite(p).all():
        raise ValueError("Need a finite score vector with at least 11 rows")
    priority = np.asarray(priority)
    if (
        priority.shape != (n,)
        or priority.dtype.kind not in "iu"
        or not np.array_equal(np.sort(priority), np.arange(n))
    ):
        raise ValueError("Priority must be a permutation of queue row numbers")
    r = m if r is None else r
    h = m if h is None else h
    if not all(isinstance(v, (int, np.integer)) and v >= 0 for v in (r, h, m)) or k + m > n:
        raise ValueError("Invalid batch size or read/retention bound")
    r, h = min(r, m), min(h, m)
    visible = order(p)
    ranks = np.empty(n, dtype=int)
    ranks[visible] = np.arange(n)
    by_rank = ranks[priority].tolist()
    selected = (shorten if short else greedy)(by_rank, k, m, h, r)
    requests = tuple(int(visible[i]) for i in by_rank if i in selected)
    cursor = ((key, p[key]) for key in visible[: k + r])
    survivors, reads = reserve(cursor, k, requests, r)
    expected, d = depth(selected, k)
    if reads != expected or d > h:
        raise RuntimeError("Handoff violates the selected batch constraints")
    return Plan(requests, survivors, reads, d)
