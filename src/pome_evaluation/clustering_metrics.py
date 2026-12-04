"""Clustering metrics of the unsupervised analyses (moved unchanged from the former legacy
clustering script, removed 2026-12-04)."""

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import _safe_indexing, check_X_y


def normalized_cluster_entropy(labels, base=2):
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    H = -np.sum(probs * np.log(probs) / np.log(base))
    k = len(counts)
    return H / np.log(k) * np.log(base) if k > 1 else 0.0


def davies_bouldin_score_custom(X, labels, metric='euclidean', **kwds):
    """Davies-Bouldin index with a configurable distance metric (sklearn's is Euclidean)."""
    X, labels = check_X_y(X, labels)
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    n_samples, n_features = X.shape
    n_labels = len(le.classes_)

    intra_dists = np.zeros(n_labels)
    centroids = np.zeros((n_labels, n_features))

    for k in range(n_labels):
        cluster_k = _safe_indexing(X, np.where(labels == k)[0])
        centroid = np.mean(cluster_k, axis=0)
        centroids[k] = centroid
        # mean distance of the cluster's points to its centroid
        intra_dists[k] = np.mean(
            pairwise_distances(cluster_k, [centroid], metric=metric, **kwds)
        )

    centroid_distances = pairwise_distances(centroids, metric=metric, **kwds)

    if np.allclose(intra_dists, 0) or np.allclose(centroid_distances, 0):
        return 0.0

    # inf on the diagonal ignores self-comparison in the max() step
    np.fill_diagonal(centroid_distances, np.inf)

    combined_intra_dists = intra_dists[:, None] + intra_dists
    scores = np.max(combined_intra_dists / centroid_distances, axis=1)

    return np.mean(scores)
