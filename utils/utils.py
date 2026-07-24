"""
Utility Module
--------------
Provides shared Streamlit layout configurations, custom CSS injection,
KPI card rendering, and download helpers for the Customer Segmentation app.
"""

import streamlit as st
import pandas as pd
import io


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

def set_page_config():
    """Sets Streamlit page layout, icon, and sidebar defaults."""
    st.set_page_config(
        page_title="CustSeg | Customer Segmentation Analytics",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="collapsed",
    )


# ---------------------------------------------------------------------------
# Custom CSS Injection
# ---------------------------------------------------------------------------

def load_custom_css():
    """
    Injects comprehensive custom CSS for premium styling including:
    - Google Font imports (Outfit + Inter)
    - Dark sidebar with gradient accents
    - Animated KPI cards with hover effects
    - Gradient page titles
    - Download section styling
    - Global spacing and typography overrides
    """
    st.markdown(
        """
        <style>
        /* ── Google Fonts ─────────────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

        /* ── Base Typography ──────────────────────────────────────── */
        html, body, [class*="css"], .stApp {
            font-family: 'Inter', sans-serif;
            color: #0f172a;
        }

        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.3px;
        }

        /* ── Page Title Block ─────────────────────────────────────── */
        .main-title-container {
            padding: 1.6rem 0 1.2rem;
            margin-bottom: 1.6rem;
            border-bottom: 1px solid rgba(226, 232, 240, 0.9);
        }

        .main-title {
            color: #0f172a;
            font-size: 2.7rem;
            font-weight: 800;
            margin: 0;
            padding: 0;
            line-height: 1.15;
        }

        .main-subtitle {
            font-size: 1.05rem;
            color: #0f172a;
            margin-top: 0.45rem;
            font-weight: 400;
        }

        /* ── KPI Cards ────────────────────────────────────────────── */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04), 0 1px 3px rgba(0, 0, 0, 0.03);
            transition: transform 0.25s cubic-bezier(0.4, 0, 0.2, 1),
                        box-shadow 0.25s cubic-bezier(0.4, 0, 0.2, 1),
                        border-color 0.2s ease;
            position: relative;
            overflow: hidden;
        }

        .kpi-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: linear-gradient(180deg, #3B82F6 0%, #93C5FD 100%);
            border-radius: 4px 0 0 4px;
        }

        .kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 25px rgba(59, 130, 246, 0.12), 0 4px 8px rgba(0, 0, 0, 0.06);
            border-color: #BFDBFE;
        }

        .kpi-icon {
            font-size: 1.4rem;
            margin-bottom: 0.5rem;
            display: block;
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #0f172a;
            margin-bottom: 0.35rem;
        }

        .kpi-val {
            font-family: 'Outfit', sans-serif;
            font-size: 2.1rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1;
            margin-bottom: 0.3rem;
        }

        .kpi-desc {
            font-size: 0.82rem;
            color: #0f172a;
            line-height: 1.4;
        }

        /* ── Sidebar & Default Header Hidden ─────────────────────── */
        section[data-testid="stSidebar"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            display: none !important;
        }

        /* Push main content below the fixed navbar */
        .stApp .block-container {
            padding-top: 10px !important;
        }

        /* ── Sidebar Logo Block ───────────────────────────────────── */
        .sidebar-logo {
            text-align: center;
            padding: 1.2rem 0.5rem 1rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.07);
            margin-bottom: 1rem;
        }

        .sidebar-logo-icon {
            font-size: 2.4rem;
            display: block;
            margin-bottom: 0.3rem;
        }

        .sidebar-logo-title {
            font-family: 'Outfit', sans-serif;
            font-size: 1.3rem;
            font-weight: 800;
            background: linear-gradient(135deg, #60A5FA 0%, #93C5FD 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0;
        }

        .sidebar-logo-sub {
            font-size: 0.78rem;
            color: #0f172a !important;
            margin-top: 0.2rem;
        }

        /* ── Pill Status Badges ───────────────────────────────────── */
        .status-badge {
            display: inline-block;
            padding: 0.2rem 0.75rem;
            border-radius: 99px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }

        .badge-success {
            background: rgba(34, 197, 94, 0.1);
            color: #16A34A;
            border: 1px solid rgba(34, 197, 94, 0.25);
        }

        .badge-warning {
            background: rgba(234, 179, 8, 0.1);
            color: #CA8A04;
            border: 1px solid rgba(234, 179, 8, 0.25);
        }

        .badge-info {
            background: rgba(59, 130, 246, 0.1);
            color: #2563EB;
            border: 1px solid rgba(59, 130, 246, 0.25);
        }

        /* ── Step Cards (Overview Page) ───────────────────────────── */
        .step-card {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.04) 0%, rgba(147, 197, 253, 0.04) 100%);
            border: 1px solid rgba(59, 130, 246, 0.12);
            border-radius: 12px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 0.75rem;
            transition: all 0.2s ease;
        }

        .step-card:hover {
            border-color: rgba(59, 130, 246, 0.25);
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.08);
        }

        .step-number {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            background: linear-gradient(135deg, #3B82F6, #93C5FD);
            color: white;
            border-radius: 50%;
            font-size: 0.8rem;
            font-weight: 700;
            margin-right: 0.6rem;
        }

        /* ── Download Section ─────────────────────────────────────── */
        .download-card {
            background: rgba(59, 130, 246, 0.03);
            border: 1.5px dashed rgba(59, 130, 246, 0.2);
            border-radius: 14px;
            padding: 1.5rem 1.5rem 1.2rem;
            text-align: center;
            transition: border-color 0.2s ease, background 0.2s ease;
        }

        .download-card:hover {
            border-color: rgba(59, 130, 246, 0.4);
            background: rgba(59, 130, 246, 0.05);
        }

        .download-card h4 {
            font-family: 'Outfit', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.4rem;
        }

        .download-card p {
            font-size: 0.88rem;
            color: #0f172a;
            margin-bottom: 1rem;
            line-height: 1.5;
        }

        /* ── Profile Persona Card ─────────────────────────────────── */
        .persona-header {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.5rem 0;
        }

        .persona-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }

        /* ── Table & Dataframe Styling ────────────────────────────── */
        .stDataFrame {
            border-radius: 8px;
            overflow: hidden;
        }

        /* ── Alert Overrides ──────────────────────────────────────── */
        .stAlert {
            border-radius: 10px;
        }

        /* ── Button Styling ───────────────────────────────────────── */
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            transition: all 0.2s ease;
        }

        /* Primary Buttons overrides */
        button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25) !important;
        }

        /* ── Info Box ─────────────────────────────────────────────── */
        .info-box {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.06), rgba(147, 197, 253, 0.04));
            border: 1px solid rgba(59, 130, 246, 0.15);
            border-radius: 12px;
            padding: 1.3rem 1.5rem;
        }

        /* ── Metric Comparison Bar ────────────────────────────────── */
        .metric-row {
            display: flex;
            align-items: center;
            gap: 0.8rem;
            padding: 0.5rem 0;
            border-bottom: 1px solid rgba(226, 232, 240, 0.6);
        }

        .metric-bar {
            flex: 1;
            height: 6px;
            background: #E2E8F0;
            border-radius: 3px;
            overflow: hidden;
        }

        .metric-bar-fill {
            height: 100%;
            border-radius: 3px;
            background: linear-gradient(90deg, #3B82F6, #93C5FD);
        }

        /* ── Navigation Buttons ───────────────────────────────────── */
        .btn-wizard-next {
            float: right;
            margin-top: 1rem;
        }
        .btn-wizard-back {
            float: left;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------------------------------------------------
# Component Renderers
# ---------------------------------------------------------------------------

def render_page_header(title: str, subtitle: str):
    """Renders a standardised gradient page title block."""
    st.markdown(
        f"""
        <div class="main-title-container">
            <h1 class="main-title">{title}</h1>
            <p class="main-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_kpi_card(label: str, value: str, description: str = "", icon: str = ""):
    """
    Renders a premium animated KPI metric card with an optional icon.

    Parameters:
        label       (str): Metric name / title.
        value       (str): Formatted metric value.
        description (str): Supporting sub-text shown below value.
        icon        (str): Optional emoji icon.
    """
    icon_html = f'<span class="kpi-icon">{icon}</span>' if icon else ""
    desc_html = f'<div class="kpi-desc">{description}</div>' if description else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            {icon_html}
            <div class="kpi-label">{label}</div>
            <div class="kpi-val">{value}</div>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def render_step_card(step_num: int, title: str, description: str):
    """Renders a numbered step card for the project overview page."""
    st.markdown(
        f"""
        <div class="step-card">
            <span class="step-number">{step_num}</span>
            <strong>{title}</strong>
            <p style="margin: 0.5rem 0 0 2.1rem; color: #0f172a; font-size: 0.93rem;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_wizard_progress(current_step: int, labels: list):
    """Renders a modern wizard progress stepper."""
    total_steps = len(labels)
    cols = st.columns(total_steps)
    for i, col in enumerate(cols):
        with col:
            color = "#60A5FA" if i <= current_step else "#E2E8F0"
            text_color = "#0f172a"
            weight = "bold" if i == current_step else "normal"
            st.markdown(f"""
            <div style="text-align: center; color: {text_color}; font-weight: {weight}; margin-bottom: 5px; font-size: 0.95rem;">
                {labels[i]}
            </div>
            <div style="height: 5px; background-color: {color}; border-radius: 3px; margin-bottom: 1.5rem;"></div>
            """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Download Helpers
# ---------------------------------------------------------------------------

def create_download_button(
    df: pd.DataFrame,
    filename: str = "clustered_customers.csv",
    label: str = "📥 Download Clustered Dataset (CSV)"
):
    """
    Renders a Streamlit CSV download button for a DataFrame export.

    Parameters:
        df       (pd.DataFrame): Data to export.
        filename (str): Output filename.
        label    (str): Button label text.
    """
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=f"dl_csv_{filename}"
    )
