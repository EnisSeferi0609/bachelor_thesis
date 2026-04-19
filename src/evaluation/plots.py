"""
Plotting module.

Generates figures for the thesis.
"""

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.helpers import PROJECT_ROOT
from src.utils.style import apply_style, COLORS

apply_style()

FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_WIDTH = 6.5


def plot_downturn_periods(gdp: pd.DataFrame, gcee: pd.DataFrame, save: bool = True) -> None:
    """
    Plot real GDP growth with GCEE downturn periods shaded.
    """
    # Aggregate monthly GCEE indicator to quarterly frequency
    # A quarter is marked as recession if ANY of its three months is a recession month
    gcee_q = (
        gcee.set_index("date")["downturn"]
        .resample("QS")
        .max()
        .reset_index()
        .rename(columns={"downturn": "is_downturn"})
    )

    plot_df = gdp.merge(gcee_q, on="date", how="left")
    plot_df["is_downturn"] = plot_df["is_downturn"].fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.0))

    # Color-coded quarterly bars
    bar_width = pd.Timedelta(days=75)
    half_w    = bar_width / 2
    bar_colors = np.where(plot_df["gdp_yoy_growth"] >= 0, COLORS["positive"], COLORS["negative"])
    ax.bar(plot_df["date"], plot_df["gdp_yoy_growth"],
           width=bar_width, color=bar_colors, alpha=0.85)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)

    # GCEE recession shading: one axvspan per contiguous recession block.
    # Offset by ±half_w so shading aligns with bar edges, not bar centers.
    in_recession = False
    recession_start = None
    for _, row in plot_df.iterrows():
        if row["is_downturn"] == 1 and not in_recession:
            recession_start = row["date"]
            in_recession = True
        elif row["is_downturn"] == 0 and in_recession:
            ax.axvspan(recession_start - half_w, row["date"] - half_w,
                       alpha=0.15, color=COLORS["downturn"])
            in_recession = False
    if in_recession:
        ax.axvspan(recession_start - half_w,
                   plot_df["date"].iloc[-1] + half_w,
                   alpha=0.15, color=COLORS["downturn"])

    ax.set_ylabel("YoY Real GDP Growth (%)")
    legend_handles = [
        mpatches.Patch(facecolor=COLORS["downturn"], alpha=0.30, label="GCEE Recession"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=1,
        bbox_to_anchor=(0.5, -0.04), frameon=True, edgecolor="#cccccc", fancybox=False,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)

    if save:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURE_DIR / "gdp_downturn_periods.png")
        print(f"Saved to {FIGURE_DIR / 'gdp_downturn_periods.png'}")
        plt.close(fig)


def plot_feature_target_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    Plot feature distributions split by downturn status.

    Parameters
    df   : DataFrame with columns [downturn, equity_returns, rv_dax, ...]
    save : whether to save figure to disk
    """
    features = [
        ("equity_returns",      "DAX Returns"),
        ("sx5e_returns",        "Euro STOXX 50 Returns"),
        ("fx_returns",          "EUR/USD Returns"),
        ("rv_dax",              "DAX Realized Vol"),
        ("vstoxx",              "VSTOXX"),
        ("rv_bund_10y",         "Bund 10Y Realized Vol"),
        ("rv_usd_eur",          "EUR/USD Realized Vol"),
        ("long_rate",           "Long Rate (10Y Bund)"),
        ("term_spread",         "Term Spread"),
        ("business_confidence", "Business Confidence"),
        ("cpi_inflation",       "CPI Inflation"),
        ("credit_spread",       "HY Credit Spread"),
    ]
    # Only include features that exist in the DataFrame
    features = [(col, lbl) for col, lbl in features if col in df.columns]
    n = len(features)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_WIDTH, 1.5 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, (ax, (col, label)) in enumerate(zip(axes, features)):
        for val, color, lbl in [
            (0, COLORS["no_downturn"], "No downturn"),
            (1, COLORS["downturn_hist"], "Downturn"),
        ]:
            subset = df[df["downturn"] == val][col].dropna()
            ax.hist(subset, bins=30, alpha=0.5, color=color, label=lbl, density=True)
        ax.set_xlabel(label)
        if i % ncols == 0:
            ax.set_ylabel("Density")

    # Shared legend at the bottom
    legend_handles = [
        mpatches.Patch(facecolor=COLORS["no_downturn"],  alpha=0.5, label="No downturn"),
        mpatches.Patch(facecolor=COLORS["downturn_hist"], alpha=0.5, label="Downturn"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.04), frameon=True, edgecolor="#cccccc", fancybox=False,
    )

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    if save:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURE_DIR / "feature_target_distribution.png")
        print(f"Saved to {FIGURE_DIR / 'feature_target_distribution.png'}")
        plt.close(fig)


# Coefficient plots

_FEAT_LABELS = {
    "term_spread":         "Term Spread",
    "long_rate":           r"Long Rate ($r^{10Y}$)",
    "equity_returns":      r"Equity Returns ($r_\mathrm{DAX}$)",
    "sx5e_returns":        r"Equity Returns ($r_\mathrm{SX5E}$)",
    "business_confidence": "Business Confidence",
    "cpi_inflation":       "CPI Inflation",
    "credit_spread":       "Credit Spread",
    "fx_returns":          r"FX Returns ($r_\mathrm{EUR/USD}$)",
    "vstoxx":              "VSTOXX",
    "rv_dax":              r"$RV_\mathrm{DAX}$",
    "rv_bund_10y":         r"$RV_\mathrm{Bund}$",
    "rv_usd_eur":          r"$RV_\mathrm{EUR/USD}$",
}


def plot_linear_coefficients(
    logit_coef_df: pd.DataFrame,
    en_coef_df: pd.DataFrame,
    feature_cols: list,
    benchmark_features: list,
    volatility_features: list,
    save: bool = True,
) -> None:
    """
    Two-panel figure comparing linear model coefficients (challenger, h=1m).
    """
    y_pos   = np.arange(len(feature_cols))
    n_bench = len(benchmark_features)

    logit_means = logit_coef_df[feature_cols].abs().mean()
    en_means    = en_coef_df[feature_cols].abs().mean()

    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.8))

    def _draw_panel(ax, means, xlabel, title, show_ylabels):
        for i, feat in enumerate(feature_cols):
            color = COLORS["primary"] if feat in volatility_features else COLORS["panel_a"]
            ax.barh(i, means[feat], height=0.55, color=color, alpha=0.85, zorder=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_FEAT_LABELS.get(f, f) for f in feature_cols] if show_ylabels else [])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.axvline(0, color=COLORS["neutral"], linewidth=0.6)
        ax.grid(False)
        ax.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.7, zorder=0)
        ax.axhline(n_bench - 0.5, color=COLORS["neutral"], linewidth=0.8, linestyle=":")
        ax.set_title(title, pad=5)

    _draw_panel(axes[0], logit_means, "Mean |coef|", "(a) Logit", show_ylabels=True)
    _draw_panel(axes[1], en_means,    "Mean |coef|", "(b) Elastic Net", show_ylabels=False)

    legend_elements = [
        mpatches.Patch(facecolor=COLORS["panel_a"], alpha=0.85, label="Panel A (benchmark)"),
        mpatches.Patch(facecolor=COLORS["primary"],  alpha=0.85, label="Panel B (volatility)"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.04), frameon=True, edgecolor="#cccccc", fancybox=False,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)

    if save:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        out_path = FIGURE_DIR / "coef_linear_challenger_1m.png"
        fig.savefig(out_path)
        print(f"Saved to {out_path}")
        plt.close(fig)


def plot_volatility_timeseries(df: pd.DataFrame, save: bool = True) -> None:
    """
    Three-panel time series of the Panel B volatility measures with GCEE recession shading.

    Illustrates that volatility spikes are concentrated within recession episodes
    and remain low during tranquil non-recession periods.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    panels = [
        ("vstoxx",     "VSTOXX (pts)"),
        ("rv_dax",     r"$RV_{\mathrm{DAX}}$ (ann.)"),
        ("rv_usd_eur", r"$RV_{\mathrm{EUR/USD}}$ (ann.)"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(FIG_WIDTH, 4.8), sharex=True,
                             constrained_layout=False)

    for ax, (col, ylabel) in zip(axes, panels):
        # Recession shading — iterate over the full sample so shading is
        # not clipped by rows where the plotted variable happens to be NaN.
        in_recession = False
        rec_start    = None
        legend_added = False
        for _, row in df[["date", "downturn"]].iterrows():
            if row["downturn"] == 1 and not in_recession:
                rec_start    = row["date"]
                in_recession = True
            elif row["downturn"] == 0 and in_recession:
                label = "GCEE Recession" if not legend_added else "_nolegend_"
                ax.axvspan(rec_start, row["date"],
                           alpha=0.15, color=COLORS["downturn"], label=label)
                legend_added = True
                in_recession = False
        if in_recession:
            ax.axvspan(rec_start, df["date"].iloc[-1],
                       alpha=0.15, color=COLORS["downturn"])

        # Line plot over the non-NaN observations for this variable
        data = df[["date", col]].dropna(subset=[col])
        ax.plot(data["date"], data[col], color=COLORS["primary"], linewidth=0.9)
        ax.set_ylabel(ylabel)

    axes[-1].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].tick_params(axis="x", rotation=0)

    legend_handles = [
        mpatches.Patch(facecolor=COLORS["downturn"], alpha=0.30,
                       label="GCEE Recession"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=1,
        bbox_to_anchor=(0.5, -0.04), frameon=True, edgecolor="#cccccc", fancybox=False,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.08)

    if save:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        out_path = FIGURE_DIR / "volatility_timeseries.png"
        fig.savefig(out_path)
        print(f"Saved to {out_path}")
        plt.close(fig)


# Recession probability time series

def plot_recession_probabilities(
    results_dir,
    feature_set: str = "challenger",
    horizon: int = 1,
    save: bool = True,
) -> None:
    """
    Panel figure of out-of-sample recession probabilities over time.
    """
    results_dir = Path(results_dir)

    # Load actual GCEE recession indicator once (same for all panels)
    from src.data.loader import load_config
    _config  = load_config()
    _dataset = pd.read_parquet(
        PROJECT_ROOT / _config["paths"]["processed_data"] / "dataset.parquet"
    )
    _dataset["date"] = pd.to_datetime(_dataset["date"])

    models = [
        ("logit",             "(a) Logit"),
        ("elasticnet",        "(b) Elastic Net"),
        ("random_forest",     "(c) Random Forest"),
        ("gradient_boosting", "(d) Gradient Boosting"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, FIG_WIDTH * 0.85), sharey=True)

    for ax, (model_name, panel_label) in zip(axes.flatten(), models):
        preds = (
            pd.read_parquet(results_dir / f"{model_name}_{feature_set}_{horizon}m_predictions.parquet")
            .sort_values("date")
            .reset_index(drop=True)
        )
        preds["date"] = pd.to_datetime(preds["date"])

        oos_start = preds["date"].min()
        oos_end   = preds["date"].max()

        # GCEE recession shading from actual downturn indicator
        rec_data = (
            _dataset[(_dataset["date"] >= oos_start) & (_dataset["date"] <= oos_end)]
            [["date", "downturn"]]
            .reset_index(drop=True)
        )
        in_recession = False
        recession_start = None
        for _, row in rec_data.iterrows():
            if row["downturn"] == 1 and not in_recession:
                recession_start = row["date"]
                in_recession = True
            elif row["downturn"] == 0 and in_recession:
                ax.axvspan(recession_start, row["date"],
                           alpha=0.15, color=COLORS["downturn"], label="_nolegend_")
                in_recession = False
        if in_recession:
            ax.axvspan(recession_start, oos_end,
                       alpha=0.15, color=COLORS["downturn"], label="_nolegend_")

        # OOS start marker
        ax.axvline(oos_start, color=COLORS["neutral"], linewidth=0.8, linestyle="--")

        # Probability curve
        ax.plot(preds["date"], preds["y_pred_proba"],
                color=COLORS["primary"], linewidth=1.0)

        ax.set_ylim(0, 1)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(panel_label, pad=4)
        ax.xaxis.set_major_locator(mdates.YearLocator(4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", rotation=0)

    # Y-axis label on left panels only
    for ax in axes[:, 0]:
        ax.set_ylabel("Recession Probability")

    # Shared legend
    legend_handles = [
        mpatches.Patch(facecolor=COLORS["downturn"], alpha=0.30, label="GCEE Recession"),
        Line2D([0], [0], color=COLORS["neutral"], linewidth=0.8,
               linestyle="--", label="OOS Start"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.04), frameon=True, edgecolor="#cccccc", fancybox=False,
    )

    if save:
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        out_path = FIGURE_DIR / f"recession_probabilities_{feature_set}_{horizon}m.png"
        fig.savefig(out_path)
        print(f"Saved to {out_path}")
        plt.close(fig)
