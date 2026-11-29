"""Simulate clonal evolution of copy-number profiles on a random tree.

The goal is a *controlled test bed*: because we generate the tree ourselves, we
know the true answer and can measure how well a method recovers it.

Simplifications (see README): bins are independent, events are random segment
gains/losses plus occasional focal high-level amplifications, there are no
whole-genome doublings, and the noise model is a simple Gaussian.
"""
import numpy as np


def random_tree(n_leaves, rng, mean_branch=1.0):
    """Random rooted binary tree built by merging random pairs.

    Nodes 0..n_leaves-1 are leaves, higher ids are internal nodes, the root has
    the largest id. Returns (children, branch_len, root) where children maps an
    internal node to its two children and branch_len[v] is the length of the
    branch above node v (0 for the root).
    """
    active = list(range(n_leaves))
    children = {}
    next_id = n_leaves
    while len(active) > 1:
        a, b = rng.choice(len(active), size=2, replace=False)
        ca, cb = active[a], active[b]
        for idx in sorted((a, b), reverse=True):
            active.pop(idx)
        children[next_id] = (ca, cb)
        active.append(next_id)
        next_id += 1
    root = next_id - 1
    branch_len = rng.exponential(mean_branch, size=root + 1)
    branch_len[root] = 0.0
    return children, branch_len, root


def leaf_sets(children, n_leaves):
    """Leaf set (clade) of every internal node."""
    clades = {}
    def rec(v):
        if v < n_leaves:
            return frozenset([v])
        a, b = children[v]
        s = rec(a) | rec(b)
        clades[v] = s
        return s
    root = max(children)
    rec(root)
    return clades


def apply_events(cn, n_events, rng, n_chr, bins_per_chr, p_amp=0.1, max_cn=20):
    """Return a copy of cn with n_events random segment gains/losses/amplifications."""
    cn = cn.copy()
    for _ in range(n_events):
        chrom = rng.integers(n_chr)
        base = chrom * bins_per_chr
        if rng.random() < p_amp:  # focal high-level amplification
            length = rng.integers(1, 4)
            start = rng.integers(0, bins_per_chr - length + 1)
            cn[base + start: base + start + length] += rng.integers(5, 15)
        else:  # broader gain or loss
            length = rng.integers(2, bins_per_chr + 1)
            start = rng.integers(0, bins_per_chr - length + 1)
            cn[base + start: base + start + length] += rng.choice([-1, 1])
    return np.clip(cn, 0, max_cn)


def simulate_clones(n_leaves, rng, n_chr=10, bins_per_chr=40, event_rate=2.0):
    """Simulate copy-number profiles for n_leaves clones.

    Returns a dict with: cn (n_leaves x n_bins, integer), children, branch_len,
    clades (true clades of internal nodes), n_leaves.
    """
    children, branch_len, root = random_tree(n_leaves, rng)
    n_bins = n_chr * bins_per_chr
    node_cn = {root: np.full(n_bins, 2, dtype=int)}  # diploid root
    for v in range(root, n_leaves - 1, -1):  # internal nodes, root first
        for child in children[v]:
            n_events = 1 + rng.poisson(event_rate * branch_len[child])
            node_cn[child] = apply_events(node_cn[v], n_events, rng, n_chr, bins_per_chr)
    cn = np.vstack([node_cn[i] for i in range(n_leaves)])
    return {"cn": cn, "children": children, "branch_len": branch_len,
            "clades": leaf_sets(children, n_leaves), "n_leaves": n_leaves}


def add_noise(cn, sigma, rng):
    """Observed profile = true CN + Gaussian noise whose size grows with sqrt(CN).

    A crude stand-in for binned low-pass sequencing noise.
    """
    scale = sigma * np.sqrt(np.maximum(cn, 0.5))
    return cn + rng.normal(0.0, 1.0, size=cn.shape) * scale


def sample_cells(sim, cells_per_clone, sigma, rng):
    """Sample noisy single-cell-like profiles from each clone. Returns (X, labels)."""
    X, labels = [], []
    for clone in range(sim["n_leaves"]):
        profile = sim["cn"][clone]
        X.append(add_noise(np.tile(profile, (cells_per_clone, 1)), sigma, rng))
        labels += [clone] * cells_per_clone
    return np.vstack(X), np.array(labels)
