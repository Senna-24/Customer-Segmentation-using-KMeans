"""
Preprocessing Module
---------------------
Handles loading datasets, identifying column types, data cleaning
(missing value imputation), categorical encoding, and numeric scaling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(file_path) -> pd.DataFrame:
    """
    Loads a CSV, Excel (.xlsx / .xls), or PDF file into a pandas DataFrame.

    For PDF files the function uses ``pdfplumber`` to extract the first table
    found across all pages.  If no table is detected in the PDF an informative
    error is raised.

    Parameters:
        file_path (str | file-like): Path to the file or a Streamlit
                                     UploadedFile object.
    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        ValueError: If the file type is unsupported or cannot be parsed.
    """
    # Resolve the filename for extension detection
    if hasattr(file_path, "name"):
        filename = file_path.name.lower()
    elif isinstance(file_path, str):
        filename = file_path.lower()
    else:
        filename = ""

    try:
        # ── Excel ────────────────────────────────────────────────────────
        if filename.endswith((".xlsx", ".xls")):
            engine = "openpyxl" if filename.endswith(".xlsx") else "xlrd"
            return pd.read_excel(file_path, engine=engine)

        # ── PDF ──────────────────────────────────────────────────────────
        elif filename.endswith(".pdf"):
            try:
                import pdfplumber
            except ImportError as imp_err:
                raise ValueError(
                    "pdfplumber is required to read PDF files. "
                    "Install it with:  pip install pdfplumber"
                ) from imp_err

            import io
            raw_bytes = file_path.read() if hasattr(file_path, "read") else open(file_path, "rb").read()

            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                all_rows: list = []
                header: list | None = None

                for page in pdf.pages:
                    table = page.extract_table()
                    if table is None:
                        continue
                    if header is None:
                        header = table[0]        # first row = column names
                        all_rows.extend(table[1:])
                    else:
                        # Skip repeated header rows on subsequent pages
                        data_rows = [r for r in table[1:] if r != header]
                        all_rows.extend(data_rows)

            if header is None or not all_rows:
                raise ValueError(
                    "No extractable table found in the PDF. "
                    "Make sure the PDF contains a properly formatted data table."
                )

            df = pd.DataFrame(all_rows, columns=header)
            # Attempt numeric coercion for all columns
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="ignore")
            return df

        # ── CSV (default) ─────────────────────────────────────────────────
        else:
            return pd.read_csv(file_path)

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse file '{filename}': {exc}") from exc


# ---------------------------------------------------------------------------
# Column Type Helpers
# ---------------------------------------------------------------------------

def get_numeric_columns(df: pd.DataFrame) -> list:
    """Returns column names that contain numeric data."""
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> list:
    """Returns column names that contain categorical / object data."""
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


def get_column_dtypes_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds a tidy DataFrame summarising each column's dtype, null count,
    null percentage, and number of unique values.

    Returns:
        pd.DataFrame: Summary table.
    """
    total = len(df)
    rows = []
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        rows.append({
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Null Count": null_count,
            "Null %": f"{(null_count / total * 100):.1f}%" if total > 0 else "0.0%",
            "Unique Values": int(df[col].nunique()),
        })
    return pd.DataFrame(rows).set_index("Column")


# ---------------------------------------------------------------------------
# Feature Preprocessing Pipeline
# ---------------------------------------------------------------------------

def preprocess_features(
    df: pd.DataFrame,
    selected_features: list,
    scaling_method: str = "StandardScaler",
    handle_missing: str = "median",
) -> tuple:
    """
    Full preprocessing pipeline for K-Means clustering:
      1. Subset to selected features.
      2. Impute missing values (median / mean / zero).
      3. Label-encode categorical columns.
      4. Scale numeric features (StandardScaler / MinMaxScaler / None).

    Parameters:
        df               (pd.DataFrame): Full input DataFrame.
        selected_features (list):        Columns to use for clustering.
        scaling_method   (str):          One of 'StandardScaler', 'MinMaxScaler', 'None'.
        handle_missing   (str):          Imputation strategy — 'median', 'mean', or 'zero'.

    Returns:
        scaled_df  (pd.DataFrame): Encoded + scaled data ready for K-Means.
        clean_df   (pd.DataFrame): Cleaned but unscaled data (for analytics).
        scaler_info (dict):        Fitted scaler object, scaled column names, and encoders.
    """
    df_features = df[selected_features].copy()

    # ── Step 1: Impute missing values ────────────────────────────────────
    for col in df_features.columns:
        if df_features[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df_features[col]):
                if handle_missing == "mean":
                    fill_val = df_features[col].mean()
                elif handle_missing == "zero":
                    fill_val = 0
                else:  # default: median
                    fill_val = df_features[col].median()
                df_features[col] = df_features[col].fillna(fill_val)
            else:
                mode_series = df_features[col].mode()
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                df_features[col] = df_features[col].fillna(fill_val)

    clean_df = df_features.copy()
    scaled_df = df_features.copy()

    # ── Step 2: Encode categorical columns ───────────────────────────────
    label_encoders: dict = {}
    for col in selected_features:
        if not pd.api.types.is_numeric_dtype(df_features[col]):
            le = LabelEncoder()
            scaled_df[col] = le.fit_transform(scaled_df[col].astype(str))
            label_encoders[col] = le

    # ── Step 3: Scale numeric columns ────────────────────────────────────
    numeric_cols = [c for c in selected_features if c not in label_encoders]
    scaler = None

    if numeric_cols and scaling_method in ("StandardScaler", "MinMaxScaler"):
        if scaling_method == "StandardScaler":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        scaled_df[numeric_cols] = scaler.fit_transform(scaled_df[numeric_cols])

    scaler_info = {
        "scaler": scaler,
        "scaled_columns": numeric_cols,
        "encoders": label_encoders,
        "scaling_method": scaling_method,
    }

    return scaled_df, clean_df, scaler_info
