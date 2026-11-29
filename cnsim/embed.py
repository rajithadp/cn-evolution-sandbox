"""Embeddings of copy-number profiles and a clustering-based evaluation."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def pca_embed(X, k, seed=0):
    return PCA(n_components=k, random_state=seed).fit_transform(StandardScaler().fit_transform(X))


def autoencoder_embed(X, k, hidden=64, seed=0, max_iter=1000):
    """Small bottleneck autoencoder (scikit-learn MLP trained to reconstruct its input).

    Layers: input -> hidden -> k (bottleneck) -> hidden -> output. We return the
    activations of the bottleneck layer. A PyTorch version is left as an extension.
    """
    Xs = StandardScaler().fit_transform(X)
    mlp = MLPRegressor(hidden_layer_sizes=(hidden, k, hidden), activation="relu",
                       max_iter=max_iter, random_state=seed)
    mlp.fit(Xs, Xs)
    relu = lambda a: np.maximum(a, 0)
    h1 = relu(Xs @ mlp.coefs_[0] + mlp.intercepts_[0])
    return relu(h1 @ mlp.coefs_[1] + mlp.intercepts_[1])


def cluster_ari(Z, labels, k, seed=0):
    """K-means on an embedding; adjusted Rand index against the true clone labels."""
    pred = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
    return adjusted_rand_score(labels, pred)
