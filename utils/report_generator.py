"""
Report Generator Module
-----------------------
Generates qualitative customer segment personas and produces
a structured Markdown report summarising the clustering analysis.
"""

import pandas as pd
import numpy as np
from datetime import datetime


# ---------------------------------------------------------------------------
# Persona Naming Helpers
# ---------------------------------------------------------------------------

_PERSONA_ARCHETYPES = [
    ("High Spenders",      "💎"),
    ("Loyal Core",         "⭐"),
    ("Budget Explorers",   "🔍"),
    ("Rising Stars",       "🚀"),
    ("Value Hunters",      "🎯"),
    ("Casual Browsers",    "👀"),
    ("Premium Seekers",    "👑"),
    ("Churning Risk",      "⚠️"),
    ("Engaged Newcomers",  "🌱"),
    ("Power Users",        "⚡"),
]


def _level_label(z_score: float) -> str:
    """Maps a z-score to a human-readable level descriptor."""
    if z_score > 0.7:
        return "Very High"
    elif z_score > 0.25:
        return "High"
    elif z_score < -0.7:
        return "Very Low"
    elif z_score < -0.25:
        return "Low"
    return "Moderate"


# ---------------------------------------------------------------------------
# Core Profile Generator
# ---------------------------------------------------------------------------

def generate_cluster_profiles(
    df: pd.DataFrame,
    features: list,
    label_col: str,
) -> dict:
    """
    Computes summary statistics and automated qualitative personas for each
    customer segment by comparing segment averages to the overall population.

    Parameters:
        df        (pd.DataFrame): Cleaned dataset with cluster labels attached.
        features  (list):         Feature columns used in clustering.
        label_col (str):          Column containing cluster label integers.

    Returns:
        dict: Nested dict keyed by cluster label with keys:
              label, size, percentage, profile_name, emoji, means, std_devs,
              narrative, detailed_stats, recommendations
    """
    # Guard: only include features that are numeric in clean_df
    numeric_feats = [f for f in features if pd.api.types.is_numeric_dtype(df[f])]
    if not numeric_feats:
        numeric_feats = features  # fallback

    overall_means = df[numeric_feats].mean()
    overall_stds  = df[numeric_feats].std().replace(0, 1.0)

    cluster_means = df.groupby(label_col)[numeric_feats].mean()
    cluster_stds  = df.groupby(label_col)[numeric_feats].std().fillna(0)
    cluster_sizes = df.groupby(label_col).size()

    profiles: dict = {}

    for idx, label in enumerate(sorted(cluster_means.index)):
        c_means = cluster_means.loc[label]
        c_stds  = cluster_stds.loc[label]
        c_size  = int(cluster_sizes.loc[label])
        pct     = (c_size / len(df)) * 100

        # ── Characterise each feature ────────────────────────────────────
        feature_levels: list = []
        detailed_stats: list = []

        for feat in numeric_feats:
            val      = c_means[feat]
            std_val  = overall_stds[feat]
            z        = (val - overall_means[feat]) / std_val
            level    = _level_label(z)
            feature_levels.append((feat, level, z))
            detailed_stats.append(
                f"**{feat}**: `{val:.2f}` — {level} "
                f"(z = {z:+.2f} vs population avg `{overall_means[feat]:.2f}`)"
            )

        # ── Derive segment name ──────────────────────────────────────────
        archetype_name, archetype_emoji = _PERSONA_ARCHETYPES[idx % len(_PERSONA_ARCHETYPES)]
        top_two = feature_levels[:2]
        descriptor = " & ".join(f"{lvl} {feat}" for feat, lvl, _ in top_two)
        profile_name = f"Segment {label} — {archetype_name} ({descriptor})"

        # ── Narrative ────────────────────────────────────────────────────
        char_text = ", ".join(
            f"{feat.lower()} is {lvl.lower()}" for feat, lvl, _ in feature_levels
        )
        narrative = (
            f"This segment comprises {c_size} customers ({pct:.1f}% of total). "
            f"Relative to the general population, members are characterised by: {char_text}."
        )

        # ── Recommendations ──────────────────────────────────────────────
        recommendations = _generate_recommendations(feature_levels, archetype_name)

        profiles[label] = {
            "label":        label,
            "size":         c_size,
            "percentage":   float(pct),
            "profile_name": profile_name,
            "emoji":        archetype_emoji,
            "means":        c_means.to_dict(),
            "std_devs":     c_stds.to_dict(),
            "narrative":    narrative,
            "detailed_stats": detailed_stats,
            "feature_levels": feature_levels,
            "recommendations": recommendations,
        }

    return profiles


def _generate_recommendations(feature_levels: list, archetype: str) -> list:
    """
    Heuristically generates marketing recommendations based on feature levels.

    Parameters:
        feature_levels (list): List of (feat, level, z_score) tuples.
        archetype      (str):  Persona archetype name.

    Returns:
        list[str]: Bullet-point recommendation strings.
    """
    level_map = {feat: (level, z) for feat, level, z in feature_levels}

    income_key   = next((f for f in level_map if "income"   in f.lower()), None)
    spending_key = next((f for f in level_map if "spending" in f.lower()), None)
    age_key      = next((f for f in level_map if "age"      in f.lower()), None)

    recs: list = []

    # Income × Spending logic
    if income_key and spending_key:
        inc_high = level_map[income_key][1] > 0
        spd_high = level_map[spending_key][1] > 0

        if inc_high and spd_high:
            recs += [
                "**🏆 VIP Priority**: Enrol in exclusive loyalty rewards and early-access campaigns.",
                "Offer concierge-style personalisation: curated product suggestions, private sales.",
                "Upsell premium bundles and annual subscription packages.",
            ]
        elif inc_high and not spd_high:
            recs += [
                "**💡 Re-engagement**: These affluent customers are under-spending — send personalised catalogs.",
                "Highlight scarcity and exclusivity to trigger purchase intent.",
                "Introduce light gamification (milestone rewards) to nudge spending.",
            ]
        elif not inc_high and spd_high:
            recs += [
                "**🔥 Deal Activators**: Leverage impulse buying — deploy time-limited flash sales.",
                "Offer buy-now-pay-later options and instalment plans.",
                "Use push notifications and retargeting ads with urgency cues.",
            ]
        else:
            recs += [
                "**💰 Value Champions**: Lead with price-matching guarantees and budget bundles.",
                "Promote loyalty points redeemable for discounts.",
                "Email campaign focusing on need, reliability, and savings.",
            ]

    # Age-specific additions
    if age_key:
        age_high = level_map[age_key][1] > 0
        if age_high:
            recs.append("Consider traditional channels (email newsletters, in-store events) for this older demographic.")
        else:
            recs.append("Engage through social media, influencer marketing, and mobile-first experiences.")

    # Fallback generic recommendations
    if not recs:
        recs = [
            f"Tailor messaging to match the '{archetype}' archetype characteristics.",
            "Run targeted A/B tests to identify the most effective offer types for this group.",
            "Collect further qualitative feedback via surveys to refine the persona.",
        ]

    return recs


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def get_report_as_markdown(
    profiles: dict,
    metrics: dict,
    dataset_name: str = "Customer Dataset",
) -> str:
    """
    Produces a comprehensive Markdown report covering model evaluation,
    segment profiles, feature averages, and marketing recommendations.

    Parameters:
        profiles     (dict): Output from ``generate_cluster_profiles``.
        metrics      (dict): {'silhouette': float, 'db_index': float}.
        dataset_name (str):  Label for the dataset being analysed.

    Returns:
        str: Fully formatted Markdown document.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# 🎯 Customer Segmentation Analysis Report",
        "",
        f"> **Dataset**: `{dataset_name}`  ",
        f"> **Generated**: {now}  ",
        f"> **Algorithm**: K-Means Clustering  ",
        f"> **Segments**: {len(profiles)}",
        "",
        "---",
        "",
        "## 1. Model Quality Metrics",
        "",
        "| Metric | Value | Interpretation |",
        "|--------|-------|----------------|",
        f"| Silhouette Coefficient | `{metrics.get('silhouette', 0):.4f}` | Range –1 → 1; higher = better separated clusters |",
        f"| Davies-Bouldin Index   | `{metrics.get('db_index', 0):.4f}` | Lower = less intra-cluster overlap (0 is ideal) |",
        "",
        "---",
        "",
        "## 2. Segment Profiles",
        "",
    ]

    for label, info in profiles.items():
        lines += [
            f"### {info['emoji']} {info['profile_name']}",
            "",
            f"- **Cluster ID**: `{label}`",
            f"- **Size**: {info['size']} customers — **{info['percentage']:.1f}%** of total",
            "",
            f"**Overview**: {info['narrative']}",
            "",
            "**Feature Summary**:",
            "",
        ]
        for stat in info["detailed_stats"]:
            lines.append(f"- {stat}")
        lines += ["", "---", ""]

    lines += [
        "## 3. Marketing Recommendations",
        "",
    ]
    for label, info in profiles.items():
        lines += [
            f"### {info['emoji']} {info['profile_name']}",
            "",
        ]
        for rec in info["recommendations"]:
            lines.append(f"- {rec}")
        lines.append("")

    lines += [
        "---",
        "",
        "## 4. Feature Averages by Segment",
        "",
    ]
    if profiles:
        feats = list(next(iter(profiles.values()))["means"].keys())
        header = "| Segment | " + " | ".join(feats) + " |"
        separator = "|---------|" + "|".join(["------"] * len(feats)) + "|"
        lines += [header, separator]
        for label, info in profiles.items():
            vals = " | ".join(f"`{info['means'].get(f, 0):.2f}`" for f in feats)
            lines.append(f"| Segment {label} | {vals} |")
        lines.append("")

    lines += [
        "---",
        "",
        "*Report generated by CustSeg — Customer Segmentation Engine.*",
    ]

    return "\n".join(lines)
