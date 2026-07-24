"""
Modular Test Script
-------------------
Runs verification tests against the preprocessing, clustering, and profiling modules
to ensure programmatic correctness before launching the dashboard interface.
"""

import os
import sys

# Add root folder to sys.path so we can import from utils/models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.preprocessing import load_data, preprocess_features, get_numeric_columns
from models.clustering import calculate_elbow, perform_kmeans, evaluate_clustering, get_centroids_original_scale
from utils.report_generator import generate_cluster_profiles, get_report_as_markdown


def run_tests():
    print("=" * 60)
    print(" RUNNING INTEGRATION & SANITY TESTS FOR CUSTOMER SEGMENTATION ")
    print("=" * 60)
    
    # 1. Test Data Loading
    dataset_path = os.path.join("dataset", "Mall_Customers.csv")
    print(f"[*] Step 1: Loading dataset from '{dataset_path}'...")
    if not os.path.exists(dataset_path):
        print(f"[!] Error: Test dataset file '{dataset_path}' is missing.")
        sys.exit(1)
        
    df = load_data(dataset_path)
    print(f"[+] Loaded successfully! Dimensions: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 2. Test Preprocessing
    print("\n[*] Step 2: Running preprocessing...")
    features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    scaled_df, clean_df, scaler_info = preprocess_features(
        df, selected_features=features, scaling_method="StandardScaler"
    )
    
    assert scaled_df.shape[0] == len(df), "Row counts mismatch in scaled_df"
    assert clean_df.shape[0] == len(df), "Row counts mismatch in clean_df"
    assert len(scaler_info["scaled_columns"]) == 3, "Failed to scale numerical columns"
    print("[+] Preprocessing successful! Scaled and clean dataframes verified.")
    
    # 3. Test Elbow Calculations
    print("\n[*] Step 3: Calculating Elbow Curve (K=1 to 5)...")
    k_vals, wcss = calculate_elbow(scaled_df, max_k=5)
    assert len(k_vals) == 5, "Should evaluate 5 clusters"
    assert len(wcss) == 5, "Should record 5 inertia values"
    print(f"[+] Elbow calculation successful! WCSS for K=5: {wcss[-1]:.2f}")
    
    # 4. Test K-Means Clustering execution
    print("\n[*] Step 4: Running K-Means clustering with K=5...")
    kmeans_model, labels = perform_kmeans(scaled_df, k=5)
    assert len(labels) == len(df), "Labels length mismatch"
    assert len(set(labels)) == 5, "Cluster label count mismatch"
    print("[+] K-Means model fitted successfully!")
    
    # 5. Test Evaluation Metrics
    print("\n[*] Step 5: Evaluating clustering quality...")
    metrics = evaluate_clustering(scaled_df, labels)
    print(f"[+] Silhouette Score: {metrics['silhouette']:.4f}")
    print(f"[+] Davies-Bouldin Index: {metrics['db_index']:.4f}")
    assert 0.0 < metrics['silhouette'] <= 1.0, "Invalid Silhouette score bounds"
    
    # 6. Test Centroids extraction
    print("\n[*] Step 6: Mapping centroids to original scale...")
    centroids_orig = get_centroids_original_scale(kmeans_model, features, scaler_info)
    assert centroids_orig.shape == (5, 3), "Centroids shape mismatch"
    print("[+] Centroids in original scale:")
    print(centroids_orig)
    
    # 7. Test Persona Profiling
    print("\n[*] Step 7: Generating cluster profiles & text reports...")
    clean_with_labels = clean_df.copy()
    clean_with_labels["Segment"] = labels
    profiles = generate_cluster_profiles(clean_with_labels, features, "Segment")
    
    assert len(profiles) == 5, "Profiles counts mismatch"
    print("[+] Generated personas:")
    for label, info in profiles.items():
        print(f"  - Segment {label}: {info['profile_name']}")
        
    # Generate MD report
    report_md = get_report_as_markdown(profiles, metrics, "Mall Customers (Test)")
    assert "Customer Segmentation" in report_md, "Invalid report title in markdown"
    print("[+] Markdown report generated successfully!")
    
    print("\n" + "=" * 60)
    print(" ALL TESTS PASSED SUCCESSFULLY! ")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
