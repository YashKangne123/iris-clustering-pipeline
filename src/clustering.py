import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from .config import NUMERIC_FEATURE_COLS, RANDOM_SEED


def prepare_clustering_features(df: pd.DataFrame):
    """
    Extracts purely numeric measurement features, excluding identifiers and metadata,
    and applies z-score standardization.
    """
    X = df[NUMERIC_FEATURE_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled, scaler


def evaluate_kmeans_candidates(X_scaled: np.ndarray, k_range=range(2, 9), random_state=RANDOM_SEED):
    """
    Calculates Inertia (Elbow method) and Silhouette Scores across various cluster counts.
    """
    results = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        ch_score = calinski_harabasz_score(X_scaled, labels)
        results.append({
            "k": k,
            "inertia": kmeans.inertia_,
            "silhouette": sil,
            "calinski_harabasz": ch_score,
            "model": kmeans,
            "labels": labels
        })
    return pd.DataFrame(results)


def run_clustering_algorithms(X_scaled: np.ndarray, optimal_k: int = 3, random_state: int = RANDOM_SEED):
    """
    Executes K-Means, Agglomerative (Hierarchical), and DBSCAN clustering models.
    """
    # 1. K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=random_state, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)
    kmeans_sil = silhouette_score(X_scaled, kmeans_labels)

    # 2. Agglomerative (Hierarchical) with Ward linkage
    agg = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)
    agg_sil = silhouette_score(X_scaled, agg_labels)

    # 3. DBSCAN (Density-Based)
    dbscan = DBSCAN(eps=0.8, min_samples=4)
    dbscan_labels = dbscan.fit_predict(X_scaled)
    # DBSCAN silhouette only if >1 cluster and noise doesn't dominate
    valid_mask = dbscan_labels != -1
    if len(set(dbscan_labels[valid_mask])) > 1:
        dbscan_sil = silhouette_score(X_scaled[valid_mask], dbscan_labels[valid_mask])
    else:
        dbscan_sil = -1.0

    models_summary = {
        "K-Means": {"model": kmeans, "labels": kmeans_labels, "silhouette": kmeans_sil, "clusters": optimal_k},
        "Agglomerative": {"model": agg, "labels": agg_labels, "silhouette": agg_sil, "clusters": optimal_k},
        "DBSCAN": {"model": dbscan, "labels": dbscan_labels, "silhouette": dbscan_sil, "clusters": len(set(dbscan_labels))}
    }

    return models_summary
