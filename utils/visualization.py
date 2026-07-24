"""
Visualization Module (Plotly)
--------------------
Builds styled Plotly charts for the Customer Segmentation dashboard:
  - Elbow curve
  - 2-D and 3-D cluster scatter plots
  - Per-feature boxplot distributions
  - Cluster size bar chart with percentage labels
  - Numeric correlation heatmap
  - Radar / spider chart for segment profiles
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Premium colour palettes for up to 10 clusters
_CLUSTER_PALETTE = [
    "#6366F1",  # indigo
    "#F97316",  # orange
    "#10B981",  # emerald
    "#EF4444",  # red
    "#F59E0B",  # amber
    "#8B5CF6",  # violet
    "#06B6D4",  # cyan
    "#EC4899",  # pink
    "#14B8A6",  # teal
    "#84CC16",  # lime
]

def _get_palette(n: int) -> list:
    """Returns n colours from the premium palette, cycling if n > 10."""
    return [_CLUSTER_PALETTE[i % len(_CLUSTER_PALETTE)] for i in range(n)]

def _apply_plotly_layout(fig, title: str, xaxis_title: str = None, yaxis_title: str = None):
    fig.update_layout(
        title={'text': f"<b>{title}</b>", 'font': {'size': 18, 'color': '#0F172A'}},
        plot_bgcolor="#FAFBFC",
        paper_bgcolor="white",
        font=dict(family="Inter, sans-serif", color="#4B5563"),
        xaxis=dict(title=xaxis_title, showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1"),
        yaxis=dict(title=yaxis_title, showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1"),
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#E2E8F0", borderwidth=1)
    )

def plot_elbow_curve(k_values: list, wcss: list, selected_k: int = None, suggested_k: int = None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=k_values, y=wcss,
        mode='lines+markers',
        name='WCSS',
        line=dict(color="#6366F1", width=3),
        marker=dict(size=10, color="white", line=dict(width=2, color="#6366F1")),
        fill='tozeroy', fillcolor="rgba(99, 102, 241, 0.08)"
    ))
    if suggested_k is not None and suggested_k in k_values:
        idx = k_values.index(suggested_k)
        fig.add_trace(go.Scatter(
            x=[suggested_k], y=[wcss[idx]], mode='markers',
            name=f'Suggested Elbow (K={suggested_k})',
            marker=dict(size=14, color="#F97316", line=dict(width=2, color="white"))
        ))
    if selected_k is not None and selected_k in k_values:
        idx = k_values.index(selected_k)
        fig.add_trace(go.Scatter(
            x=[selected_k], y=[wcss[idx]], mode='markers',
            name=f'Selected K = {selected_k}',
            marker=dict(size=18, color="#EF4444", symbol='star', line=dict(width=2, color="white"))
        ))
    _apply_plotly_layout(fig, "Elbow Curve — Within-Cluster Sum of Squares (WCSS)", "Number of Clusters (K)", "Inertia / WCSS")
    return fig

def plot_clusters_2d(df: pd.DataFrame, x_col: str, y_col: str, label_col: str, centroids: pd.DataFrame = None):
    df_plot = df.copy()
    df_plot[label_col] = df_plot[label_col].astype(str)
    
    unique_labels = sorted(df_plot[label_col].unique())
    palette = _get_palette(len(unique_labels))
    color_discrete_map = {lbl: palette[i] for i, lbl in enumerate(unique_labels)}

    fig = px.scatter(df_plot, x=x_col, y=y_col, color=label_col, color_discrete_map=color_discrete_map,
                     hover_data=df_plot.columns, opacity=0.8)
    
    if centroids is not None and x_col in centroids.columns and y_col in centroids.columns:
        fig.add_trace(go.Scatter(
            x=centroids[x_col], y=centroids[y_col], mode='markers',
            name='Centroids', marker=dict(size=15, color="#1E293B", symbol='x', line=dict(width=2, color="white"))
        ))
    _apply_plotly_layout(fig, f"Customer Segments — {x_col} vs {y_col}", x_col, y_col)
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color='white')))
    return fig

def plot_clusters_3d(df: pd.DataFrame, x_col: str, y_col: str, z_col: str, label_col: str, centroids: pd.DataFrame = None):
    df_plot = df.copy()
    df_plot[label_col] = df_plot[label_col].astype(str)
    unique_labels = sorted(df_plot[label_col].unique())
    palette = _get_palette(len(unique_labels))
    color_discrete_map = {lbl: palette[i] for i, lbl in enumerate(unique_labels)}

    fig = px.scatter_3d(df_plot, x=x_col, y=y_col, z=z_col, color=label_col, color_discrete_map=color_discrete_map, opacity=0.8)
    
    if centroids is not None and all(c in centroids.columns for c in [x_col, y_col, z_col]):
        fig.add_trace(go.Scatter3d(
            x=centroids[x_col], y=centroids[y_col], z=centroids[z_col], mode='markers',
            name='Centroids', marker=dict(size=8, color="#1E293B", symbol='x', line=dict(width=2, color="white"))
        ))
    
    fig.update_layout(
        title={'text': f"<b>3-D Segment Map — {x_col} · {y_col} · {z_col}</b>", 'font': {'size': 18, 'color': '#0F172A'}},
        scene=dict(
            xaxis_title=x_col, yaxis_title=y_col, zaxis_title=z_col,
            xaxis=dict(backgroundcolor="#FAFBFC"), yaxis=dict(backgroundcolor="#FAFBFC"), zaxis=dict(backgroundcolor="#FAFBFC")
        ),
        margin=dict(l=0, r=0, b=0, t=60)
    )
    return fig

def plot_feature_distributions(df: pd.DataFrame, features: list, label_col: str):
    if not features:
        return go.Figure().update_layout(title="No features selected")
    
    df_plot = df.copy()
    df_plot[label_col] = df_plot[label_col].astype(str)
    
    if len(features) == 1:
        fig = px.box(df_plot, x=label_col, y=features[0], color=label_col, color_discrete_sequence=_get_palette(len(df_plot[label_col].unique())))
    else:
        df_melt = df_plot.melt(id_vars=[label_col], value_vars=features, var_name="Feature", value_name="Value")
        fig = px.box(df_melt, x=label_col, y="Value", color=label_col, facet_col="Feature", facet_col_wrap=3,
                     color_discrete_sequence=_get_palette(len(df_plot[label_col].unique())))
        fig.update_yaxes(matches=None) 
    
    _apply_plotly_layout(fig, "Feature Distributions by Segment")
    return fig

def plot_cluster_sizes(df: pd.DataFrame, label_col: str):
    counts = df[label_col].value_counts().sort_index().reset_index()
    counts.columns = [label_col, 'Count']
    counts[label_col] = counts[label_col].astype(str)
    counts['Percentage'] = (counts['Count'] / counts['Count'].sum()) * 100
    
    fig = px.bar(counts, x=label_col, y='Count', text=counts.apply(lambda row: f"{row['Count']} ({row['Percentage']:.1f}%)", axis=1),
                 color=label_col, color_discrete_sequence=_get_palette(len(counts)))
    fig.update_traces(textposition='outside')
    _apply_plotly_layout(fig, "Customer Count per Segment", "Segment ID", "Number of Customers")
    fig.update_layout(showlegend=False)
    return fig

def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: list):
    if len(numeric_cols) < 2:
        return go.Figure().update_layout(title="Requires 2+ numeric columns")
    
    corr = df[numeric_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    _apply_plotly_layout(fig, "Numeric Feature Correlation Matrix")
    return fig

def plot_radar_chart(profiles: dict, features: list):
    if len(features) < 3:
        return go.Figure().update_layout(title="Radar chart requires ≥3 features")
    
    fig = go.Figure()
    
    all_vals = {feat: [] for feat in features}
    for info in profiles.values():
        for feat in features:
            all_vals[feat].append(info["means"].get(feat, 0))
    feat_min = {f: min(v) for f, v in all_vals.items()}
    feat_max = {f: max(v) for f, v in all_vals.items()}
    
    def normalise(val, feat):
        rng = feat_max[feat] - feat_min[feat]
        return (val - feat_min[feat]) / rng if rng > 0 else 0.5

    palette = _get_palette(len(profiles))
    
    for i, (label, info) in enumerate(profiles.items()):
        values = [normalise(info["means"].get(feat, 0), feat) for feat in features]
        values += values[:1] 
        polar_features = features + [features[0]]
        
        # Simple color for fill
        base_color = palette[i]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=polar_features,
            fill='toself',
            name=f"Segment {label}",
            line=dict(color=base_color),
        ))
        
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title={'text': "<b>Segment Feature Comparison (Normalised)</b>", 'font': {'size': 18, 'color': '#0F172A'}},
        margin=dict(t=60, b=40, l=40, r=40)
    )
    return fig

def plot_segment_means(cluster_means: pd.DataFrame):
    df_plot = cluster_means.copy().reset_index()
    df_plot['Segment'] = df_plot['Segment'].astype(str)
    
    df_melt = df_plot.melt(id_vars=['Segment'], value_vars=cluster_means.columns, var_name="Feature", value_name="Mean Value")
    
    fig = px.bar(df_melt, x="Feature", y="Mean Value", color="Segment", barmode="group",
                 color_discrete_sequence=_get_palette(len(df_plot)))
    _apply_plotly_layout(fig, "Mean Feature Values per Segment", "Feature", "Mean Value")
    return fig

def plot_gender_distribution(df: pd.DataFrame, gender_col: str):
    counts = df[gender_col].value_counts().reset_index()
    counts.columns = [gender_col, 'Count']
    palette = ["#6366F1", "#EC4899", "#10B981", "#F97316", "#F59E0B"]
    
    fig = px.pie(counts, values='Count', names=gender_col, hole=0.45, color_discrete_sequence=palette)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(
        title={'text': f"<b>Gender Distribution — {gender_col}</b>", 'font': {'size': 18, 'color': '#0F172A'}},
        annotations=[dict(text=f"n={counts['Count'].sum():,}", x=0.5, y=0.5, font_size=20, showarrow=False)]
    )
    return fig

def plot_gender_by_segment(df: pd.DataFrame, label_col: str, gender_col: str):
    ct = pd.crosstab(df[label_col], df[gender_col])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    
    df_plot = ct_pct.reset_index().melt(id_vars=[label_col], var_name=gender_col, value_name="Percentage")
    df_plot[label_col] = "Segment " + df_plot[label_col].astype(str)
    
    palette = ["#6366F1", "#EC4899", "#10B981", "#F97316", "#F59E0B"]
    
    fig = px.bar(df_plot, y=label_col, x="Percentage", color=gender_col, orientation='h', text="Percentage",
                 color_discrete_sequence=palette)
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='inside')
    _apply_plotly_layout(fig, "Gender Split by Segment", "Percentage (%)", "")
    return fig
