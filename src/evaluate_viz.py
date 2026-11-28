import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from .config import OUTPUT_DIR, NUMERIC_FEATURE_COLS


def plot_elbow_and_silhouette(eval_df: pd.DataFrame, save_path=None):
    """
    Plots the Elbow (Inertia) curve and Silhouette Score curve side-by-side.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if save_path is None:
        save_path = OUTPUT_DIR / "elbow_silhouette_analysis.png"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Inertia / Elbow Plot
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", color="#1f77b4", linewidth=2)
    axes[0].set_title("Elbow Method (Inertia vs. k)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Silhouette Score Plot
    axes[1].plot(eval_df["k"], eval_df["silhouette"], marker="s", color="#2ca02c", linewidth=2)
    axes[1].set_title("Silhouette Score vs. k", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Viz] Saved Elbow & Silhouette plot to: {save_path}")


def plot_pca_clusters(X_scaled: np.ndarray, labels: np.ndarray, title="K-Means Clusters (PCA 2D)", save_name="pca_clusters.png"):
    """
    Reduces scaled features to 2 principal components and produces an annotated scatter plot.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = OUTPUT_DIR / save_name

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_ * 100

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": [f"Cluster {c}" if c != -1 else "Noise" for c in labels]
    })

    plt.figure(figsize=(9, 6))
    palette = sns.color_palette("Set2", len(pca_df["Cluster"].unique()))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette=palette,
        style="Cluster",
        s=80,
        alpha=0.9
    )

    plt.title(
        f"{title}\n(PC1: {var_exp[0]:.1f}% var, PC2: {var_exp[1]:.1f}% var)",
        fontsize=13,
        fontweight="bold"
    )
    plt.xlabel(f"Principal Component 1 ({var_exp[0]:.1f}%)")
    plt.ylabel(f"Principal Component 2 ({var_exp[1]:.1f}%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Viz] Saved PCA Cluster projection plot to: {save_path}")


def generate_cluster_profiles(df_clean: pd.DataFrame, labels: np.ndarray, cluster_col_name="Cluster") -> pd.DataFrame:
    """
    Computes mean and median values of measurements per cluster for domain interpretation.
    """
    df_profile = df_clean.copy()
    df_profile[cluster_col_name] = labels

    profiles = df_profile.groupby(cluster_col_name)[NUMERIC_FEATURE_COLS].agg(["count", "mean", "median", "std"]).round(2)
    return profiles
