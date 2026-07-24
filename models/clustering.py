"""
Clustering Module
-----------------
Implements the Elbow Method, K-Means fitting, cluster quality evaluation,
and centroid inverse-transformation back to original feature space.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ---------------------------------------------------------------------------
# Elbow Method
# ---------------------------------------------------------------------------

def calculate_elbow(
    data: pd.DataFrame,
    max_k: int = 10,
    random_state: int = 42,
) -> tuple:
    """
    Computes Within-Cluster Sum of Squares (WCSS / inertia) for K = 1 … max_k.

    Parameters:
        data         (pd.DataFrame | np.ndarray): Preprocessed/scaled data.
        max_k        (int): Maximum number of clusters to evaluate.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: (list[int] k_values, list[float] wcss_scores)
    """
    # Guard: can't have more clusters than data points
    actual_max = min(max_k, len(data))
    k_values = list(range(1, actual_max + 1))
    wcss: list = []

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(data)
        wcss.append(float(km.inertia_))

    return k_values, wcss


def find_elbow_point(k_values: list, wcss: list) -> int:
    """
    Uses the 'kneedle' heuristic (maximum perpendicular distance from the
    straight line connecting the first and last WCSS point) to suggest the
    optimal K automatically.

    Parameters:
        k_values (list): Cluster counts evaluated.
        wcss     (list): Corresponding WCSS scores.

    Returns:
        int: Suggested optimal K.
    """
    if len(k_values) < 3:
        return k_values[-1]

    # Normalise coordinates so we can measure perpendicular distances
    x = np.array(k_values, dtype=float)
    y = np.array(wcss, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-9)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-9)

    # Vector from first to last point
    vec = np.array([x_norm[-1] - x_norm[0], y_norm[-1] - y_norm[0]])
    vec_norm = np.linalg.norm(vec)

    # Perpendicular distance from each point to the line
    distances = []
    for xi, yi in zip(x_norm, y_norm):
        pt_vec = np.array([xi - x_norm[0], yi - y_norm[0]])
        cross = abs(vec[0] * pt_vec[1] - vec[1] * pt_vec[0])
        distances.append(cross / (vec_norm + 1e-9))

    elbow_idx = int(np.argmax(distances))
    return k_values[elbow_idx]


# ---------------------------------------------------------------------------
# K-Means Fitting
# ---------------------------------------------------------------------------

def perform_kmeans(
    data: pd.DataFrame,
    k: int,
    random_state: int = 42,
) -> tuple:
    """
    Fits a K-Means model and returns the model with cluster label assignments.

    Parameters:
        data         (pd.DataFrame | np.ndarray): Scaled/preprocessed data.
        k            (int): Number of clusters.
        random_state (int): Reproducibility seed.

    Returns:
        tuple: (KMeans model, np.ndarray of labels)
    """
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(data)
    return km, labels


# ---------------------------------------------------------------------------
# Cluster Evaluation
# ---------------------------------------------------------------------------

def evaluate_clustering(data, labels: np.ndarray) -> dict:
    """
    Computes Silhouette Score and Davies-Bouldin Index for fitted clusters.

    Parameters:
        data   (pd.DataFrame | np.ndarray): Scaled data.
        labels (np.ndarray): Assigned cluster labels.

    Returns:
        dict: {'silhouette': float, 'db_index': float}
    """
    n_unique = len(np.unique(labels))
    n_samples = len(data) if hasattr(data, "__len__") else data.shape[0]

    if n_unique < 2 or n_unique >= n_samples:
        return {"silhouette": 0.0, "db_index": 0.0}

    return {
        "silhouette": float(silhouette_score(data, labels)),
        "db_index":   float(davies_bouldin_score(data, labels)),
    }


# ---------------------------------------------------------------------------
# Centroid Inverse Transformation
# ---------------------------------------------------------------------------

def get_centroids_original_scale(
    kmeans_model: KMeans,
    selected_features: list,
    scaler_info: dict,
) -> pd.DataFrame:
    """
    Converts the scaled K-Means cluster centroids back to the original
    feature space for interpretable display.

    Parameters:
        kmeans_model      (KMeans): Fitted KMeans estimator.
        selected_features (list):  Feature names in order.
        scaler_info       (dict):  Output dict from ``preprocess_features``.

    Returns:
        pd.DataFrame: Centroids with one row per cluster, columns = features.
    """
    centroids_scaled = kmeans_model.cluster_centers_
    centroids_df = pd.DataFrame(centroids_scaled, columns=selected_features)

    scaler = scaler_info.get("scaler")
    scaled_cols = scaler_info.get("scaled_columns", [])

    # ── Inverse-scale numeric columns ────────────────────────────────────
    if scaler is not None and scaled_cols:
        try:
            unscaled = scaler.inverse_transform(centroids_df[scaled_cols].values)
            centroids_df[scaled_cols] = unscaled
        except Exception:
            pass  # Fall back to scaled centroids on shape mismatch

    # ── Decode label-encoded columns ─────────────────────────────────────
    for col, encoder in scaler_info.get("encoders", {}).items():
        if col in centroids_df.columns:
            rounded = np.clip(
                np.round(centroids_df[col].values).astype(int),
                0,
                len(encoder.classes_) - 1,
            )
            centroids_df[col] = encoder.inverse_transform(rounded)

    return centroids_df
