import os
import argparse
import pandas as pd
from pathlib import Path

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    OUTPUT_DIR,
    MISSINGNESS_DROP_THRESHOLD,
    RANDOM_SEED,
)
from src.audit import run_data_audit
from src.cleaner import clean_dirty_iris
from src.clustering import (
    prepare_clustering_features,
    evaluate_kmeans_candidates,
    run_clustering_algorithms,
)
from src.evaluate_viz import (
    plot_elbow_and_silhouette,
    plot_pca_clusters,
    generate_cluster_profiles,
)


def main(data_path: str = None):
    print("=" * 70)
    print("STARTING END-TO-END UNSUPERVISED CLUSTERING PIPELINE")
    print("=" * 70)

    # 1. Load Data
    input_file = Path(data_path) if data_path else RAW_DATA_PATH
    if not input_file.exists():
        raise FileNotFoundError(f"Data file not found at: {input_file}")

    print(f"Loading raw data from: {input_file}")
    df_raw = pd.read_csv(input_file)

    # 2. Audit
    audit_results = run_data_audit(df_raw, drop_threshold=MISSINGNESS_DROP_THRESHOLD)

    # 3. Clean and Preprocess
    print("\n" + "=" * 60)
    print("STEP 2: DATA CLEANING & RECTIFICATION")
    print("=" * 60)
    df_clean = clean_dirty_iris(df_raw)

    # Save cleaned data
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned dataset saved to: {PROCESSED_DATA_PATH}")

    # 4. Feature Extraction & Scaling
    print("\n" + "=" * 60)
    print("STEP 3: FEATURE EXTRACTION & STANDARDIZATION")
    print("=" * 60)
    X, X_scaled, scaler = prepare_clustering_features(df_clean)
    print(f"Clustering feature matrix shape: {X_scaled.shape}")
    print("Excluded identifier ('plant_record_id') and non-measurement columns.")

    # 5. K-Means Parameter Evaluation (Elbow & Silhouette)
    print("\n" + "=" * 60)
    print("STEP 4: HYPERPARAMETER SEARCH (ELBOW & SILHOUETTE)")
    print("=" * 60)
    eval_df = evaluate_kmeans_candidates(X_scaled, k_range=range(2, 9), random_state=RANDOM_SEED)
    print(eval_df[["k", "inertia", "silhouette", "calinski_harabasz"]].to_string(index=False))

    plot_elbow_and_silhouette(eval_df)

    # 6. Multi-Algorithm Benchmarking
    print("\n" + "=" * 60)
    print("STEP 5: MULTI-ALGORITHM BENCHMARKING (K-MEANS, AGGLOMERATIVE, DBSCAN)")
    print("=" * 60)
    optimal_k = 3
    models_summary = run_clustering_algorithms(X_scaled, optimal_k=optimal_k, random_state=RANDOM_SEED)

    for model_name, info in models_summary.items():
        print(f"  • {model_name:<16} | Clusters: {info['clusters']} | Silhouette Score: {info['silhouette']:.4f}")

    # 7. Visualizations & Cluster Profiling
    print("\n" + "=" * 60)
    print("STEP 6: PCA PROJECTION & CLUSTER PROFILING")
    print("=" * 60)
    best_labels = models_summary["K-Means"]["labels"]
    plot_pca_clusters(X_scaled, best_labels, title="K-Means (k=3) Cluster Assignments (PCA 2D)")

    profiles = generate_cluster_profiles(df_clean, best_labels, cluster_col_name="Cluster_KMeans")
    print("\nCluster Statistical Profiles (Mean & Median Measurements):")
    print(profiles)

    # Save final clustered dataset
    df_clean["Cluster_KMeans"] = best_labels
    df_clean["Cluster_Agglomerative"] = models_summary["Agglomerative"]["labels"]
    df_clean["Cluster_DBSCAN"] = models_summary["DBSCAN"]["labels"]
    
    final_output_path = OUTPUT_DIR / "iris_with_cluster_labels.csv"
    df_clean.to_csv(final_output_path, index=False)
    print(f"\nFinal clustered dataset saved to: {final_output_path}")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End Iris Clustering Pipeline")
    parser.add_argument("--data-path", type=str, default=None, help="Path to raw dataset CSV")
    args = parser.parse_args()
    main(args.data_path)
