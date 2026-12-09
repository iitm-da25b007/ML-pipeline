"""Metrics"""

import os
import sys
import numpy as np

# Dynamically resolve project directories
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Ensure src directory is in sys.path
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def compute_f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes binary F1 score."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes macro-averaged F1 score across all present classes."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1_list = []
    for c in classes:
        yt_c = (y_true == c).astype(int)
        yp_c = (y_pred == c).astype(int)
        f1_list.append(compute_f1_score(yt_c, yp_c))
    return float(np.mean(f1_list))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_silhouette_score(
    X: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 1000,
    max_samples: int = 10000,
    random_state: int = 42,
) -> float:
    """
    Computes Silhouette Score optimized for low-end hardware and large datasets.

    Memory Complexity: O(batch_size * N) instead of O(N^2 * D)
    """
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or n_samples <= len(unique_labels):
        return 0.0

    # Subsample if dataset is too large for rapid assessment
    if max_samples is not None and n_samples > max_samples:
        np.random.seed(random_state)
        subsample_idx = np.random.choice(n_samples, size=max_samples, replace=False)
        X = X[subsample_idx]
        labels = labels[subsample_idx]
        n_samples = max_samples

    # Pre-calculate cluster masks and counts
    cluster_masks = {lbl: (labels == lbl) for lbl in unique_labels}
    cluster_counts = {lbl: np.sum(cluster_masks[lbl]) for lbl in unique_labels}

    # Pre-compute squared norms for vector distance computation: ||A-B||^2=||A||^2+||B||^2-2<A,B>
    X_norms_sq = np.sum(X**2, axis=1, keepdims=True)

    a = np.zeros(n_samples, dtype=np.float64)
    b = np.full(n_samples, np.inf, dtype=np.float64)

    # Process sample distances in memory-friendly batches
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        X_batch = X[start_idx:end_idx]
        labels_batch = labels[start_idx:end_idx]
        X_batch_norms_sq = X_norms_sq[start_idx:end_idx]

        # Fast Euclidean distance matrix for batch: shape (batch_size, n_samples)
        dot_product = X_batch @ X.T
        dist_sq = X_batch_norms_sq + X_norms_sq.T - 2 * dot_product
        dist_batch = np.sqrt(np.maximum(dist_sq, 0.0))

        for i_rel in range(end_idx - start_idx):
            i_global = start_idx + i_rel
            own_label = labels_batch[i_rel]
            dists_i = dist_batch[i_rel]

            # Intra-cluster mean distance a(i)
            own_mask = cluster_masks[own_label]
            own_count = cluster_counts[own_label]
            if own_count > 1:
                a[i_global] = np.sum(dists_i[own_mask]) / (own_count - 1)
            else:
                a[i_global] = 0.0

            # Inter-cluster min mean distance b(i)
            for other_label in unique_labels:
                if other_label == own_label:
                    continue
                other_mask = cluster_masks[other_label]
                other_count = cluster_counts[other_label]
                mean_dist_other = np.sum(dists_i[other_mask]) / other_count
                if mean_dist_other < b[i_global]:
                    b[i_global] = mean_dist_other

    denom = np.maximum(a, b)
    denom[denom == 0] = 1.0  # Avoid division by zero
    sil_samples = (b - a) / denom

    return float(np.mean(sil_samples))
