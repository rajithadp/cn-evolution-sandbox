"""Distance-based tree reconstruction and a simple tree-comparison metric."""
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def l1_distance_matrix(X):
    """Pairwise Manhattan distance between rows (a proxy for the number of CN events)."""
    n = len(X)
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = np.abs(X - X[i]).sum(axis=1)
    return D


def upgma_clades(D):
    """UPGMA (average linkage). Returns the leaf set of every merge."""
    n = len(D)
    Z = linkage(squareform(D, checks=False), method="average")
    members = {i: frozenset([i]) for i in range(n)}
    clades = []
    for k, (a, b, _, _) in enumerate(Z):
        members[n + k] = members[int(a)] | members[int(b)]
        clades.append(members[n + k])
    return clades


def neighbor_joining_clades(D):
    """Neighbour joining (Saitou and Nei). Returns the leaf set of every merge."""
    n = len(D)
    dist = {i: {j: float(D[i][j]) for j in range(n) if j != i} for i in range(n)}
    members = {i: frozenset([i]) for i in range(n)}
    clades, next_id = [], n
    while len(dist) > 2:
        m = len(dist)
        r = {i: sum(dist[i].values()) for i in dist}
        best = None
        for i in dist:
            for j in dist[i]:
                if i < j:
                    q = (m - 2) * dist[i][j] - r[i] - r[j]
                    if best is None or q < best[0]:
                        best = (q, i, j)
        _, i, j = best
        u, next_id = next_id, next_id + 1
        dist[u] = {}
        for k in list(dist):
            if k in (i, j, u):
                continue
            d = 0.5 * (dist[i][k] + dist[j][k] - dist[i][j])
            dist[u][k] = d
            dist[k][u] = d
        for x in (i, j):
            for k in list(dist[x]):
                if k in dist:
                    dist[k].pop(x, None)
            del dist[x]
        members[u] = members[i] | members[j]
        clades.append(members[u])
    a = next(iter(dist))
    clades.append(members[a])  # the last two nodes are joined by one edge
    return clades


def splits(clades, n):
    """Non-trivial splits of an (unrooted) tree, normalised so leaf 0 is never in the set."""
    out = set()
    everything = frozenset(range(n))
    for c in clades:
        if 2 <= len(c) <= n - 2:
            out.add(c if 0 not in c else everything - c)
    return out


def rf_distance(true_clades, inferred_clades, n):
    """Normalised Robinson-Foulds distance in [0, 1]; 0 means identical topologies."""
    a, b = splits(true_clades, n), splits(inferred_clades, n)
    return len(a ^ b) / (2 * (n - 3))


def shuffled_baseline(true_clades, n, rng):
    """True topology with leaf labels randomly permuted: what 'no information' looks like."""
    perm = rng.permutation(n)
    return [frozenset(int(perm[i]) for i in c) for c in true_clades]


def patristic_distances(children, branch_len, n_leaves):
    """Leaf-to-leaf distances along the true tree (used for tests)."""
    root = max(children)
    depth = {root: 0.0}
    stack = [root]
    while stack:
        v = stack.pop()
        for c in children.get(v, ()):
            depth[c] = depth[v] + branch_len[c]
            stack.append(c)
    D = np.zeros((n_leaves, n_leaves))
    def leaves(v):
        return [v] if v < n_leaves else leaves(children[v][0]) + leaves(children[v][1])
    for v, (a, b) in children.items():
        for i in leaves(a):
            for j in leaves(b):
                D[i, j] = D[j, i] = depth[i] + depth[j] - 2 * depth[v]
    return D
