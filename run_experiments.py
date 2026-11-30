"""Run both experiments and write figures and CSV files to ./results.

Experiment 1: how well do UPGMA and neighbour joining recover the true clone tree
              from noisy copy-number profiles?
Experiment 2: do learned embeddings separate noisy single cells into their clones
              better than raw profiles or PCA?
"""
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Maximum iterations.*")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cnsim.simulate import simulate_clones, add_noise, sample_cells
from cnsim.trees import (l1_distance_matrix, upgma_clades, neighbor_joining_clades,
                         rf_distance, shuffled_baseline)
from cnsim.embed import pca_embed, autoencoder_embed, cluster_ari
from extension.torch_ae import torch_ae_embed
from extension.torch_ae import torch_ae_embed

OUT = "results"
os.makedirs(OUT, exist_ok=True)
NOISE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def experiment_trees(n_leaves=16, reps=20):
    rows = []
    for sigma in NOISE:
        for rep in range(reps):
            rng = np.random.default_rng(1000 * rep + int(sigma * 10))
            sim = simulate_clones(n_leaves, rng)
            X = add_noise(sim["cn"], sigma, rng)
            D = l1_distance_matrix(X)
            truth = list(sim["clades"].values())
            rows.append(dict(noise=sigma, rep=rep,
                             UPGMA=rf_distance(truth, upgma_clades(D), n_leaves),
                             NJ=rf_distance(truth, neighbor_joining_clades(D), n_leaves),
                             shuffled=rf_distance(truth, shuffled_baseline(truth, n_leaves, rng), n_leaves)))
    return pd.DataFrame(rows)


def experiment_embeddings(n_leaves=8, cells=40, reps=8, k=8):
    rows = []
    for sigma in NOISE:
        for rep in range(reps):
            rng = np.random.default_rng(7000 + 100 * rep + int(sigma * 10))
            sim = simulate_clones(n_leaves, rng, n_chr=10, bins_per_chr=20)
            X, labels = sample_cells(sim, cells, sigma, rng)
            rows.append(dict(noise=sigma, rep=rep,
                             raw=cluster_ari(X, labels, n_leaves),
                             PCA=cluster_ari(pca_embed(X, k), labels, n_leaves),
                             autoencoder=cluster_ari(autoencoder_embed(X, k), labels, n_leaves),
                             torch_ae=cluster_ari(torch_ae_embed(X, k, seed=0), labels, n_leaves)))
    return pd.DataFrame(rows)


def _four_point_violation(D):
    """Relative four-point violation for all quadruples.

    For each quadruple, sort the three sums s = d(i,j)+d(k,l), d(i,k)+d(j,l),
    d(i,l)+d(j,k) and return (s_max - s_mid) / s_max. This is 0 for a perfectly
    additive (tree) metric and scale-free, so it is comparable across noise levels.
    """
    from itertools import combinations
    n = D.shape[0]
    rel = []
    for i, j, k, l in combinations(range(n), 4):
        s = sorted([D[i, j] + D[k, l],
                    D[i, k] + D[j, l],
                    D[i, l] + D[j, k]])
        if s[2] > 0:
            rel.append((s[2] - s[1]) / s[2])
    return np.array(rel)


def experiment_additivity(n_leaves=16, reps=5):
    rows = []
    for sigma in NOISE:
        for rep in range(reps):
            rng = np.random.default_rng(3000 + 100 * rep + int(sigma * 10))
            sim = simulate_clones(n_leaves, rng)
            X = add_noise(sim["cn"], sigma, rng)
            D = l1_distance_matrix(X)
            rel = _four_point_violation(D)
            iu = np.triu_indices(D.shape[0], k=1)
            rows.append(dict(noise=sigma, rep=rep,
                             median_rel_violation=float(np.median(rel)),
                             p95_rel_violation=float(np.percentile(rel, 95)),
                             mean_pairwise_l1=float(D[iu].mean())))
    return pd.DataFrame(rows)


def plot(df, methods, ylabel, title, path):
    g = df.groupby("noise")[methods].agg(["mean", "std"])
    plt.figure(figsize=(6, 4))
    for m in methods:
        plt.errorbar(g.index, g[m]["mean"], yerr=g[m]["std"], marker="o", capsize=3, label=m)
    plt.xlabel("noise level (sigma)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    t = experiment_trees()
    t.to_csv(f"{OUT}/tree_reconstruction.csv", index=False)
    plot(t, ["UPGMA", "NJ", "shuffled"], "normalised RF distance (lower is better)",
         "Tree reconstruction from noisy CN profiles", f"{OUT}/tree_reconstruction.png")
    print(t.groupby("noise")[["UPGMA", "NJ", "shuffled"]].mean().round(3))

    a = experiment_additivity()
    a.to_csv(f"{OUT}/additivity.csv", index=False)
    print(a.groupby("noise")[["median_rel_violation", "p95_rel_violation", "mean_pairwise_l1"]].mean().round(3))

    e = experiment_embeddings()
    e.to_csv(f"{OUT}/embeddings.csv", index=False)
    plot(e, ["raw", "PCA", "autoencoder", "torch_ae"], "adjusted Rand index (higher is better)",
         "Clone recovery from noisy cells", f"{OUT}/embeddings.png")
    print(e.groupby("noise")[["raw", "PCA", "autoencoder", "torch_ae"]].mean().round(3))
