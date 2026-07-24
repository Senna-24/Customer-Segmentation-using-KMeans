"""
CustSeg — Customer Segmentation Engine
=======================================
Main Streamlit application integrating preprocessing, K-Means clustering,
interactive visualization, and a statistics dashboard into a
professional multi-page wizard interface.
"""

import os
import sys
import importlib
import streamlit as st
import pandas as pd
import numpy as np

# Force reload backend modules to pick up file changes without server restart
for module_name in list(sys.modules.keys()):
    if module_name.startswith("utils.") or module_name.startswith("models."):
        importlib.reload(sys.modules[module_name])

# ── Custom module imports ────────────────────────────────────────────────────
from utils.utils import (
    set_page_config,
    load_custom_css,
    render_page_header,
    render_kpi_card,
    render_step_card,
    render_wizard_progress
)
from utils.preprocessing import (
    load_data,
    get_numeric_columns,
    get_categorical_columns,
    get_column_dtypes_summary,
    preprocess_features,
)
from models.clustering import (
    calculate_elbow,
    find_elbow_point,
    perform_kmeans,
    evaluate_clustering,
    get_centroids_original_scale,
)
from utils.visualization import (
    plot_elbow_curve,
    plot_clusters_2d,
    plot_clusters_3d,
    plot_feature_distributions,
    plot_cluster_sizes,
    plot_correlation_heatmap,
    plot_radar_chart,
    plot_segment_means,
    plot_gender_distribution,
    plot_gender_by_segment,
)
from utils.report_generator import generate_cluster_profiles

# ── Page config & CSS (must be first Streamlit calls) ───────────────────────
set_page_config()
load_custom_css()

# ============================================================
# SESSION STATE INITIALISATION
# ============================================================

_DEFAULTS: dict = {
    "current_step":     0,
    "raw_df":           None,
    "dataset_name":     "",
    "selected_features": [],
    "scaled_df":        None,
    "clean_df":         None,
    "scaler_info":      {},
    "selected_k":       5,
    "elbow_run":        False,
    "k_values":         [],
    "wcss":             [],
    "suggested_k":      None,
    "kmeans_model":     None,
    "labels":           None,
    "clustered_df":     None,
    "profiles":         {},
    "metrics":          {},
}

for key, val in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

def _reset_state():
    for key, val in _DEFAULTS.items():
        if key != "current_step":
            st.session_state[key] = val

def _reset_clustering():
    for key in ("kmeans_model", "labels", "clustered_df", "profiles", "metrics"):
        st.session_state[key] = _DEFAULTS[key]

def _reset_from_preprocessing():
    for key in (
        "scaled_df", "clean_df", "scaler_info",
        "elbow_run", "k_values", "wcss", "suggested_k",
        "kmeans_model", "labels", "clustered_df", "profiles", "metrics",
    ):
        st.session_state[key] = _DEFAULTS[key]

def go_to(step):
    st.session_state.current_step = step


# ============================================================
# FIXED HEADER BAR
# ============================================================

st.markdown("""
<style>
/* Remove the default streamlit header */
header[data-testid="stHeader"] {
    display: none !important;
}
/* Push content down so it's not hidden behind the fixed header */
.stApp .block-container {
    padding-top: 100px !important;
}

.custom-full-header {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 72px;
    background: #ffffff;
    z-index: 999999;
    display: flex;
    align-items: center;
    padding: 0 3rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    border-bottom: 1px solid #f1f5f9;
}
</style>

<div class="custom-full-header">
    <span style="font-family: 'Outfit', sans-serif; font-size: 1.8rem; font-weight: 800; color: #3B82F6; letter-spacing: 1px;">CustSeg</span>
</div>
""", unsafe_allow_html=True)


current_step = st.session_state.current_step


# ============================================================
# STEP 0 — LANDING PAGE
# ============================================================

if current_step == 0:
    st.markdown("<div style='height: 4rem;'></div>", unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 3, 1])
    with col_c:
        st.markdown("""
        <div style='text-align: center; margin-bottom: 1rem;'>
            <h1 style='font-family: Outfit, sans-serif; font-size: 3.0rem; font-weight: 800;
                        color: #0f172a;
                        margin: 0 0 0.5rem 0; line-height: 1.2;'>
                Customer Segmentation Engine
            </h1>
            <p style='font-size: 1.15rem; color: #0f172a; max-width: 520px; margin: 0 auto 0.5rem;
                       line-height: 1.6;'>
                Upload your customer dataset and let our engine automatically
                segment your audience using K-Means clustering — with interactive
                charts, persona profiles, and exportable results.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        st.markdown("""
        <style>
        /* Hide the default Streamlit file uploader label (we provide our own centered one) */
        [data-testid="stFileUploader"] label {
            display: none !important;
        }
        
        /* Remove the background/border of the dropzone container */
        [data-testid="stFileUploaderDropzone"] {
            background-color: transparent !important;
            border: none !important;
            padding: 0 !important;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        /* Make the "Browse files" button big and change its text */
        [data-testid="stFileUploaderDropzone"] button {
            background: #ffffff !important;
            color: transparent !important; /* Hide original text/icon */
            border: none !important;
            padding: 1rem 3rem !important;
            border-radius: 8px !important;
            width: auto !important;
            min-width: 280px;
            min-height: 56px;
            margin: 0 auto !important;
            transition: all 0.3s ease !important;
            box-shadow: inset 0 0 0 2px #60A5FA, 0 4px 6px rgba(96, 165, 250, 0.1) !important;
            position: relative;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }
        
        /* Inject our custom icon and text */
        [data-testid="stFileUploaderDropzone"] button::before {
            content: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='%2360A5FA' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='17 8 12 3 7 8'/%3E%3Cline x1='12' y1='3' x2='12' y2='15'/%3E%3C/svg%3E");
            position: absolute;
            left: 32px;
            top: 50%;
            transform: translateY(-40%); /* Optical alignment */
            pointer-events: none;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "Upload Document";
            color: #60A5FA !important;
            font-size: 1.2rem !important;
            font-weight: bold !important;
            display: inline-block;
            margin-left: 20px;
            pointer-events: none;
        }
        
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #60A5FA !important;
            box-shadow: 0 6px 12px rgba(96, 165, 250, 0.25) !important;
            transform: none !important;
        }
        
        [data-testid="stFileUploaderDropzone"] button:hover::after {
            color: #ffffff !important;
        }
        
        [data-testid="stFileUploaderDropzone"] button:hover::before {
            content: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='17 8 12 3 7 8'/%3E%3Cline x1='12' y1='3' x2='12' y2='15'/%3E%3C/svg%3E");
        }

        /* Aggressively hide the default "200MB per file..." text */
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] small {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] div[data-testid="stMarkdownContainer"] {
            display: none !important;
        }

        /* Inject our custom text below the button */
        [data-testid="stFileUploaderDropzone"]::after {
            content: "Max File Size: 200mb \\A Supported Formats: CSV, XLSX, XLS, PDF";
            display: block;
            margin-top: 1rem;
            color: #64748B;
            font-size: 0.9rem;
            text-align: center;
            white-space: pre-wrap;
            line-height: 1.5;
        }
        </style>
        """, unsafe_allow_html=True)

        st.markdown("<h3 style='text-align: center; font-size: 1.2rem; color: #1E293B; margin-bottom: 1rem;'>Upload your dataset to get started</h3>", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Upload your dataset to get started",
            type=["csv", "xlsx", "xls", "pdf"],
            label_visibility="collapsed"
        )
        
        # When a file is uploaded, conditionally inject CSS to stack the button
        # under the file name and update its text, keeping the same premium styling.
        if uploaded is not None:
            st.markdown("""
            <style>
            /* Aggressively prevent any scrollbars from appearing by forcing auto height and hiding overflow */
            [data-testid="stFileUploader"], 
            [data-testid="stFileUploader"] section,
            [data-testid="stFileUploaderDropzone"] {
                overflow: hidden !important;
                height: auto !important;
                max-height: none !important;
            }
            
            /* Completely nuke scrollbars from all file uploader elements */
            [data-testid="stFileUploader"] *::-webkit-scrollbar {
                display: none !important;
                width: 0 !important;
                height: 0 !important;
            }
            [data-testid="stFileUploader"] * {
                -ms-overflow-style: none !important;
                scrollbar-width: none !important;
            }

            /* Force the flex container to wrap so the button drops below the file name */
            [data-testid="stFileUploaderDropzone"] {
                flex-wrap: wrap !important;
                padding: 1rem !important;
            }
            
            /* Style the button as a sleek, wide pill below the file info */
            [data-testid="stFileUploaderDropzone"] button {
                width: 100% !important;
                min-width: 100% !important;
                min-height: 44px !important;
                height: 44px !important;
                margin: 0.5rem 0 0 0 !important; /* Only margin-top */
                padding: 0 !important;
                font-size: 0 !important; /* Nuke native text space */
                box-sizing: border-box !important;
            }
            
            /* Hide the icon to keep it clean */
            [data-testid="stFileUploaderDropzone"] button::before {
                display: none !important;
            }
            
            /* Update the text and center it perfectly by absolutely positioning it */
            [data-testid="stFileUploaderDropzone"] button::after {
                content: "Upload another document" !important;
                color: white !important;
                font-size: 0.85rem !important;
                white-space: nowrap !important;
                position: absolute !important;
                left: 50% !important;
                top: 50% !important;
                transform: translate(-50%, -50%) !important;
                margin-left: 0 !important;
            }
            
            /* Hide the subtext (Max File Size) when a file is uploaded */
            [data-testid="stFileUploaderDropzone"]::after {
                display: none !important;
            }
            </style>
            """, unsafe_allow_html=True)

        df_loaded = None
        current_name = ""
        if uploaded is not None:
            try:
                df_loaded    = load_data(uploaded)
                current_name = uploaded.name
            except Exception as exc:
                st.error(f"❌ Error parsing file: {exc}")

        if df_loaded is not None:
            if st.session_state.dataset_name != current_name:
                _reset_state()
                st.session_state.raw_df       = df_loaded
                st.session_state.dataset_name = current_name

        if st.session_state.raw_df is not None:
            st.success(
                f"✅ Loaded **{st.session_state.dataset_name}** — "
                f"{st.session_state.raw_df.shape[0]:,} rows, "
                f"{st.session_state.raw_df.shape[1]} columns"
            )
            st.button(
                "Continue to Preprocessing & EDA →",
                on_click=go_to, args=(1,),
                type="primary",
                width='stretch',
            )


# ============================================================
# STEP 1 — PREPROCESSING & EDA  (required before anything else)
# ============================================================

elif current_step == 1:
    render_page_header(
        "Data Preprocessing & EDA",
        "Clean your features, select clustering indicators, and explore distributions"
    )

    if st.session_state.raw_df is None:
        st.warning("⚠️ No dataset loaded. Please go back and upload a dataset.")
        st.button("← Back to Home", on_click=go_to, args=(0,), type="primary")
        st.stop()

    df = st.session_state.raw_df

    cfg_col, stat_col = st.columns([1, 1], gap="large")

    with cfg_col:
        st.subheader("⚙️ Feature Configuration")

        selected = st.multiselect(
            "Select features for clustering:",
            options=df.columns.tolist(),
            default=st.session_state.selected_features,
            help="Only columns selected here will be used in K-Means."
        )

        scaling_method = st.selectbox(
            "Scaling method:",
            ["StandardScaler", "MinMaxScaler", "None"],
            help="StandardScaler is recommended for K-Means."
        )

        missing_strategy = st.selectbox(
            "Missing value imputation:",
            ["median", "mean", "zero"],
        )

        preprocess_btn = st.button(
            "🔧 Run Preprocessing Pipeline",
            type="primary",
            disabled=len(selected) < 2,
        )

        if preprocess_btn:
            with st.spinner("Preprocessing data…"):
                scaled_df, clean_df, scaler_info = preprocess_features(
                    df, selected, scaling_method, missing_strategy
                )
                st.session_state.selected_features = selected
                st.session_state.scaled_df   = scaled_df
                st.session_state.clean_df    = clean_df
                st.session_state.scaler_info = scaler_info
            st.success("✅ Preprocessing complete!")

    with stat_col:
        st.subheader("📋 Dataset Quality Summary")
        summary_df = get_column_dtypes_summary(df)
        st.dataframe(summary_df, width='stretch')
        total_nulls = df.isnull().sum().sum()
        st.markdown(f"**Total Nulls:** `{total_nulls}`")

        if st.session_state.scaled_df is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            st.button(
                "Continue — Choose an Analysis Tool →",
                on_click=go_to, args=(2,),
                type="primary",
                width='stretch',
            )

    st.markdown("---")
    st.subheader("🔬 Exploratory Data Analysis")

    eda_c1, eda_c2 = st.columns([1, 1], gap="large")
    numeric_cols = get_numeric_columns(df)

    with eda_c1:
        st.markdown("#### Feature Correlation Heatmap")
        if len(numeric_cols) >= 2:
            fig_corr = plot_correlation_heatmap(df, numeric_cols)
            st.plotly_chart(fig_corr, width='stretch')
        else:
            st.info("No numeric columns found for correlation analysis.")

    with eda_c2:
        st.markdown("#### Descriptive Statistics")
        st.dataframe(df.describe().transpose().round(3), width='stretch')
        cat_cols = get_categorical_columns(df)
        if cat_cols:
            st.markdown("#### Categorical Summary")
            for col in cat_cols:
                st.markdown(f"**{col}**: {dict(df[col].value_counts())}")

    gender_col = next((c for c in df.columns if c.strip().lower() in ("gender", "sex", "genre")), None)
    if gender_col:
        st.markdown("---")
        st.subheader("⚧ Gender Distribution")
        fig_gender_pie = plot_gender_distribution(df, gender_col)
        st.plotly_chart(fig_gender_pie, width='stretch')

    st.markdown("---")
    st.button("← Back to Home", on_click=go_to, args=(0,), type="primary")


# ============================================================
# STEP 2 — ANALYSIS HUB  (choose your tool)
# ============================================================

elif current_step == 2:
    render_page_header(
        "Analysis Hub",
        "Your data is preprocessed and ready. Choose a tool below to continue."
    )

    if st.session_state.scaled_df is None:
        st.warning("⚠️ Please complete preprocessing first.")
        st.button("← Back to Preprocessing", on_click=go_to, args=(1,), type="primary")
        st.stop()

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        render_step_card(1, "Elbow Optimizer",
                         "Determine the ideal number of clusters (K) using the Elbow method and WCSS analysis.")
        st.button("Open Elbow Optimizer →", on_click=go_to, args=(3,),
                  type="primary", width='stretch', key="hub_elbow")

    with c2:
        render_step_card(2, "K-Means Clustering",
                         "Fit a K-Means model, inspect segment maps, and evaluate clustering quality metrics.")
        st.button("Open Clustering →", on_click=go_to, args=(4,),
                  type="primary", width='stretch', key="hub_cluster")

    with c3:
        render_step_card(3, "Analytics Dashboard",
                         "Explore customer personas, radar charts, gender breakdowns, and download enriched data.")
        st.button("Open Analytics →", on_click=go_to, args=(5,),
                  type="primary", width='stretch', key="hub_analytics")

    st.markdown("---")
    st.button("← Back to Preprocessing", on_click=go_to, args=(1,), type="primary")


# ============================================================
# STEP 3 — ELBOW OPTIMIZER
# ============================================================

elif current_step == 3:
    render_page_header(
        "Elbow Method Optimizer",
        "Analyse WCSS variance to determine the optimal number of clusters (K)"
    )

    if st.session_state.scaled_df is None:
        st.warning("⚠️ Preprocessed data not found.")
        st.button("← Back", on_click=go_to, args=(2,), type="primary")
        st.stop()

    run_col, plot_col = st.columns([1, 2], gap="large")

    with run_col:
        st.subheader("⚙️ Optimizer Settings")
        max_k = st.slider("Evaluate K from 1 to:", min_value=5, max_value=20, value=10)
        run_elbow = st.button("🚀 Calculate Elbow Curve", type="primary")

        if run_elbow or (st.session_state.elbow_run and len(st.session_state.k_values) > 0):
            if run_elbow:
                with st.spinner("Running K-Means iterations…"):
                    k_vals, wcss_scores = calculate_elbow(st.session_state.scaled_df, max_k)
                    suggested = find_elbow_point(k_vals, wcss_scores)
                    st.session_state.k_values    = k_vals
                    st.session_state.wcss        = wcss_scores
                    st.session_state.suggested_k = suggested
                    st.session_state.elbow_run   = True
                    _reset_clustering()
                st.success("✅ Elbow curve computed!")

            if st.session_state.suggested_k:
                st.info(f"🔍 **Auto-detected elbow**: K = **{st.session_state.suggested_k}**")

        st.markdown("---")
        st.subheader("🎚️ Select Model K")
        max_slider_k = max(st.session_state.k_values) if st.session_state.k_values else 10
        new_k = st.slider("Number of clusters (K):", 2, max_slider_k, st.session_state.selected_k)

        if new_k != st.session_state.selected_k:
            st.session_state.selected_k = new_k
            _reset_clustering()

        st.success(f"**Active K = {st.session_state.selected_k}**")

    with plot_col:
        if st.session_state.elbow_run and st.session_state.k_values:
            fig_elbow = plot_elbow_curve(
                st.session_state.k_values,
                st.session_state.wcss,
                selected_k=st.session_state.selected_k,
                suggested_k=st.session_state.suggested_k,
            )
            st.plotly_chart(fig_elbow, width='stretch')
        else:
            st.info("▸ Click **'Calculate Elbow Curve'** to generate the optimisation plot.")

    st.markdown("---")
    st.button("← Back to Analysis Hub", on_click=go_to, args=(2,), type="primary")


# ============================================================
# STEP 4 — K-MEANS CLUSTERING
# ============================================================

elif current_step == 4:
    render_page_header(
        "K-Means Fitting & Segment Profiles",
        "Fit the clustering model, evaluate quality, and explore visual segment maps"
    )

    if st.session_state.scaled_df is None:
        st.warning("⚠️ Preprocessed data not found.")
        st.button("← Back", on_click=go_to, args=(2,), type="primary")
        st.stop()

    scaled_data   = st.session_state.scaled_df
    clean_feats   = st.session_state.clean_df
    raw_df        = st.session_state.raw_df
    selected_k    = st.session_state.selected_k
    selected_feats = st.session_state.selected_features
    scaler_info   = st.session_state.scaler_info

    ctrl_c, metric_c = st.columns([1, 2], gap="large")

    with ctrl_c:
        st.subheader("🎛️ Model Controls")
        st.markdown(f"**Configured K**: `{selected_k}`")
        refit_btn = st.button(f"→ Fit K-Means (K={selected_k})", type="primary")

        if refit_btn or st.session_state.kmeans_model is None:
            with st.spinner(f"Fitting K-Means with K={selected_k}…"):
                model, labels = perform_kmeans(scaled_data, selected_k)
                metrics = evaluate_clustering(scaled_data, labels)
                clustered_df = raw_df.copy()
                clustered_df["Segment"] = labels
                clean_with_labels = clean_feats.copy()
                clean_with_labels["Segment"] = labels
                profiles = generate_cluster_profiles(clean_with_labels, selected_feats, "Segment")

                st.session_state.kmeans_model = model
                st.session_state.labels       = labels
                st.session_state.clustered_df = clustered_df
                st.session_state.metrics      = metrics
                st.session_state.profiles     = profiles
            st.success(f"✅ Clustered {len(raw_df)} customers into **{selected_k}** segments!")

    with metric_c:
        if st.session_state.kmeans_model is not None:
            st.subheader("📐 Model Quality Metrics")
            m_c1, m_c2 = st.columns(2)
            sil = st.session_state.metrics.get("silhouette", 0.0)
            dbi = st.session_state.metrics.get("db_index", 0.0)
            with m_c1:
                render_kpi_card("Silhouette Coefficient", f"{sil:.4f}", "↑ Higher is better", icon="📏")
            with m_c2:
                render_kpi_card("Davies-Bouldin Index", f"{dbi:.4f}", "↓ Lower is better", icon="🎯")

    if st.session_state.kmeans_model is not None:
        st.markdown("---")
        st.subheader("📊 Segment Visualisation")
        settings_c, chart_c = st.columns([1, 3], gap="large")

        with settings_c:
            x_var = st.selectbox("X-Axis:", selected_feats, index=0, key="x_vis")
            y_var = st.selectbox("Y-Axis:", selected_feats, index=min(1, len(selected_feats) - 1), key="y_vis")
            use_3d = False
            z_var = None
            if len(selected_feats) >= 3:
                use_3d = st.checkbox("Enable 3D view", value=True)
                if use_3d:
                    z_var = st.selectbox("Z-Axis:", selected_feats, index=min(2, len(selected_feats) - 1), key="z_vis")

            centroids_raw = get_centroids_original_scale(st.session_state.kmeans_model, selected_feats, scaler_info)

        with chart_c:
            if z_var is not None:
                fig_scatter = plot_clusters_3d(st.session_state.clustered_df, x_var, y_var, z_var, "Segment", centroids_raw)
            else:
                fig_scatter = plot_clusters_2d(st.session_state.clustered_df, x_var, y_var, "Segment", centroids_raw)
            st.plotly_chart(fig_scatter, width='stretch')

        st.markdown("---")
        st.subheader("📦 Feature Distributions by Segment")
        numeric_selected = [f for f in selected_feats if pd.api.types.is_numeric_dtype(st.session_state.clustered_df[f])]
        if numeric_selected:
            fig_dist = plot_feature_distributions(st.session_state.clustered_df, numeric_selected, "Segment")
            st.plotly_chart(fig_dist, width='stretch')

    st.markdown("---")
    st.button("← Back to Analysis Hub", on_click=go_to, args=(2,), type="primary")


# ============================================================
# STEP 5 — SEGMENT ANALYTICS DASHBOARD
# ============================================================

elif current_step == 5:
    render_page_header(
        "Segment Analytics Dashboard",
        "Examine customer personas, compare segments, and export enriched datasets"
    )

    if st.session_state.clustered_df is None:
        st.warning("⚠️ No clustering results found. Please run K-Means Clustering first.")
        st.button("← Back to Analysis Hub", on_click=go_to, args=(2,), type="primary")
        st.stop()

    clustered_df   = st.session_state.clustered_df
    profiles       = st.session_state.profiles
    metrics        = st.session_state.metrics
    selected_feats = st.session_state.selected_features

    st.subheader("📌 Platform Summary")
    k1, k2, k3, k4 = st.columns(4)
    with k1: render_kpi_card("Total Customers", f"{len(clustered_df):,}", "Total records processed", icon="👥")
    with k2: render_kpi_card("Clusters (K)", str(st.session_state.selected_k), "Number of segments", icon="🎯")
    with k3: render_kpi_card("Silhouette Score", f"{metrics.get('silhouette', 0):.4f}", "Cluster separation quality", icon="📏")
    with k4: render_kpi_card("Davies-Bouldin", f"{metrics.get('db_index', 0):.4f}", "Inter-cluster overlap", icon="🔬")

    st.markdown("---")
    chart_c1, chart_c2 = st.columns([1, 1], gap="large")

    with chart_c1:
        st.subheader("👥 Segment Size Distribution")
        fig_sizes = plot_cluster_sizes(clustered_df, "Segment")
        st.plotly_chart(fig_sizes, width='stretch')

    with chart_c2:
        numeric_selected = [f for f in selected_feats if pd.api.types.is_numeric_dtype(clustered_df[f])]
        cluster_means = clustered_df.groupby("Segment")[numeric_selected].mean()
        st.subheader("📊 Mean Feature Values by Segment")
        fig_means = plot_segment_means(cluster_means)
        st.plotly_chart(fig_means, width='stretch')

    st.markdown("---")
    if len(numeric_selected) >= 3:
        st.subheader("🕸️ Segment Radar Profile Comparison")
        fig_radar = plot_radar_chart(profiles, numeric_selected)
        st.plotly_chart(fig_radar, width='stretch')

    gender_col_dash = next((c for c in clustered_df.columns if c.strip().lower() in ("gender", "sex", "genre")), None)
    if gender_col_dash:
        st.markdown("---")
        st.subheader("⚧ Gender Split by Segment")
        fig_gender_seg = plot_gender_by_segment(clustered_df, "Segment", gender_col_dash)
        st.plotly_chart(fig_gender_seg, width='stretch')

    st.markdown("---")
    st.subheader("🎭 Customer Segment Personas")

    for label, info in profiles.items():
        with st.expander(
            f"{info['emoji']}  **{info['profile_name']}**  — "
            f"{info['size']} customers ({info['percentage']:.1f}%)",
            expanded=(label == 0),
        ):
            c_desc, c_recs = st.columns([1, 1], gap="large")
            with c_desc:
                st.markdown("**📖 Persona Overview**")
                st.markdown(info["narrative"])
            with c_recs:
                st.markdown("**💡 Marketing Recommendations**")
                for rec in info["recommendations"]:
                    st.markdown(f"- {rec}")

    st.markdown("---")
    st.subheader("🗂️ Clustered Dataset Preview")
    st.dataframe(clustered_df.sort_values("Segment").reset_index(drop=True), width='stretch', height=300)

    st.markdown("---")
    from utils.utils import create_download_button
    st.markdown("<div class='download-card'>", unsafe_allow_html=True)
    st.markdown("<h4>Download Results</h4>", unsafe_allow_html=True)
    st.markdown("<p>Export your clustered dataset for use in CRM systems.</p>", unsafe_allow_html=True)
    create_download_button(clustered_df)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.button("← Back to Analysis Hub", on_click=go_to, args=(2,), type="primary")
