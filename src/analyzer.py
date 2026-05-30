"""
Statistical analysis and visualization for experiment results.

Reads JSON results from any phase, computes aggregate statistics,
and generates publication-quality figures.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from .measures import (
    compute_embeddings,
    cosine_distance,
    response_consistency,
    role_discrimination,
    activation_score,
)


class Analyzer:
    """Analyze and visualize experiment results."""

    def __init__(self, results_path: str = None, results: List[Dict] = None,
                 output_dir: str = "results/figures"):
        if results is not None:
            self.df = pd.DataFrame(results)
        elif results_path:
            with open(results_path, encoding="utf-8") as f:
                self.df = pd.DataFrame(json.load(f))
        else:
            raise ValueError("Provide either results_path or results")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Style
        sns.set_theme(style="whitegrid", font_scale=1.1)

    def _label_col(self) -> str:
        """Return the label column name, whichever is present."""
        for col in ["condition_label", "variant_label", "gradient_label"]:
            if col in self.df.columns:
                return col
        raise ValueError("No label column found (condition_label/variant_label/gradient_label)")

    # ─── Summary Statistics ─────────────────────────────────────────────

    def summary(self, groupby: str = None) -> pd.DataFrame:
        """Aggregate summary by condition (or any groupby key)."""
        if groupby is None:
            groupby = self._label_col()
        metric_cols = ["vocab_density", "reasoning_density", "hedge_count",
                       "avg_sentence_length", "activation_score",
                       "semantic_distance", "consistency", "fisher_ratio"]
        available = [m for m in metric_cols if m in self.df.columns]
        agg = self.df.groupby(groupby)[available].agg(["mean", "std", "count"])
        return agg

    # ─── Plot 1: Condition Comparison Bar Chart ────────────────────────

    def plot_condition_comparison(self, metrics: List[str] = None,
                                  save: bool = True):
        """Bar chart comparing metrics across conditions."""
        if metrics is None:
            metrics = ["vocab_density", "reasoning_density", "hedge_count"]

        metrics = [m for m in metrics if m in self.df.columns]
        if not metrics:
            print("No metrics available for comparison plot.")
            return None

        label_col = self._label_col()
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]

        for ax, metric in zip(axes, metrics):
            grp = self.df.groupby(label_col)[metric]
            means = grp.mean()
            counts = grp.count()
            sems = grp.std() / np.sqrt(counts)

            # Ensure means is a Series with string index for .loc access
            means = pd.Series(means)
            sems = pd.Series(sems)

            bars = ax.bar(range(len(means)), means.values,
                         yerr=sems.values if hasattr(sems, 'values') else list(sems),
                         capsize=4, color=sns.color_palette("Set2", len(means)))
            ax.set_xticks(range(len(means)))
            ax.set_xticklabels(means.index, rotation=30, ha="right")
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_title(f"{metric.replace('_', ' ').title()} by Condition")

            # Annotate B > A if both present
            labels = list(means.index)
            if "You+Role" in labels and "3rd Person" in labels:
                b_val = means.loc["You+Role"]
                a_val = means.loc["3rd Person"]
                if b_val > a_val:
                    ax.annotate("B > A " + chr(10003),
                               xy=(0.5, 0.95), xycoords="axes fraction",
                               fontsize=10, ha="center", color="green",
                               fontweight="bold")

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "condition_comparison.png", dpi=150, bbox_inches="tight")
        return fig

    # ─── Plot 2: Semantic Space (PCA/t-SNE) ──────────────────────────

    def plot_semantic_space(self, method: str = "pca", save: bool = True):
        """2D projection of responses colored by condition and shaped by role."""
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE

        responses = self.df["response"].tolist()
        if not responses:
            print("No responses to plot.")
            return None

        print(f"  Computing embeddings for {len(responses)} responses...")
        embeddings = compute_embeddings(responses)

        if method == "pca":
            reducer = PCA(n_components=2)
            coords = reducer.fit_transform(embeddings)
            title_suffix = "PCA"
        else:
            reducer = TSNE(n_components=2, random_state=42,
                           perplexity=min(30, len(embeddings) - 1))
            coords = reducer.fit_transform(embeddings)
            title_suffix = "t-SNE"

        tmp_df = self.df.copy()
        tmp_df["x"] = coords[:, 0]
        tmp_df["y"] = coords[:, 1]

        fig, ax = plt.subplots(figsize=(10, 8))

        label_col = self._label_col()
        sns.scatterplot(data=tmp_df, x="x", y="y", hue=label_col,
                       style="role_id", s=80, ax=ax, alpha=0.7)
        ax.set_title(f"Response Semantic Space ({title_suffix})")
        ax.set_xlabel(f"{title_suffix} 1")
        ax.set_ylabel(f"{title_suffix} 2")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / f"semantic_space_{method}.png", dpi=150, bbox_inches="tight")
        return fig

    # ─── Plot 3: Tradeoff Curve (Phase 3) ──────────────────────────────

    def plot_tradeoff_curve(self, save: bool = True):
        """Activation depth vs default bias tradeoff across gradient levels."""
        if "gradient_level" not in self.df.columns:
            raise ValueError("Tradeoff curve requires Phase 3 data (gradient_level column)")

        # Compute aggregates per gradient level
        agg_cols = ["vocab_density", "hedge_count", "reasoning_density"]
        agg_cols = [c for c in agg_cols if c in self.df.columns]
        if not agg_cols:
            print("No metric columns found for tradeoff plot.")
            return None

        agg = self.df.groupby("gradient_level")[agg_cols].mean().reset_index()

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # Left axis: activation depth (vocab density)
        color1 = "#2196F3"
        ax1.set_xlabel("Gradient Level (0=You+Role to 5=Bare You)")
        ax1.set_ylabel("Expert Vocab Density (activation)", color=color1)
        line1 = ax1.plot(agg["gradient_level"], agg["vocab_density"],
                        "o-", color=color1, linewidth=2, markersize=8, label="Activation Depth")
        ax1.tick_params(axis="y", labelcolor=color1)

        # Right axis: default bias (hedge count)
        ax2 = ax1.twinx()
        color2 = "#F44336"
        ax2.set_ylabel("Hedge Count (default bias)", color=color2)
        line2 = ax2.plot(agg["gradient_level"], agg["hedge_count"],
                        "s--", color=color2, linewidth=2, markersize=8, label="Default Bias")
        ax2.tick_params(axis="y", labelcolor=color2)

        # X-axis labels
        labels = ["You+Role", "As Role", "Role perspective",
                  "Role would say", "Expert (task)", "Bare you"]
        ax1.set_xticks(range(6))
        ax1.set_xticklabels(labels, rotation=30, ha="right")

        # Legend
        lines = line1 + line2
        labs = [l.get_label() for l in lines]
        ax1.legend(lines, labs, loc="upper center")

        ax1.set_title("Activation Depth vs Default Bias Tradeoff\n(Where does 'you' stop helping?)")

        # Annotate crossover
        if "hedge_count" in agg.columns and "vocab_density" in agg.columns:
            for i in range(1, len(agg)):
                if pd.notna(agg["vocab_density"].iloc[i]) and pd.notna(agg["hedge_count"].iloc[i]):
                    if agg["vocab_density"].iloc[i] < agg["hedge_count"].iloc[i] * 0.05:
                        ax1.axvline(x=agg["gradient_level"].iloc[i], color="gray",
                                   linestyle=":", alpha=0.5)
                        ax1.annotate("Crossover?",
                                     xy=(agg["gradient_level"].iloc[i],
                                          agg["vocab_density"].iloc[i]),
                                     fontsize=9, color="gray")
                        break

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "tradeoff_curve.png", dpi=150, bbox_inches="tight")
        return fig

    # ─── Plot 4: Consistency Heatmap ───────────────────────────────────

    def plot_consistency_heatmap(self, save: bool = True):
        """Heatmap of response consistency: condition x role."""
        if "consistency" not in self.df.columns:
            print("No consistency data available. Run experiment with semantic enrichment first.")
            return None

        label_col = self._label_col()
        consistency_data = {}

        for cond in self.df[label_col].unique():
            cond_df = self.df[self.df[label_col] == cond]
            consistency_data[cond] = {}
            for role in cond_df["role_id"].unique():
                role_df = cond_df[cond_df["role_id"] == role]
                responses = role_df["response"].tolist()
                if len(responses) >= 2:
                    consistency_data[cond][role] = response_consistency(responses)
                else:
                    consistency_data[cond][role] = np.nan

        if not consistency_data:
            print("No consistency data to plot.")
            return None

        heat_df = pd.DataFrame(consistency_data).T  # conditions x roles

        fig, ax = plt.subplots(figsize=(max(8, heat_df.shape[1] * 0.8),
                                        max(6, heat_df.shape[0] * 0.6)))
        sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="YlGn",
                   vmin=0.5, vmax=1.0, ax=ax)
        ax.set_title("Response Consistency by Condition x Role\n(Higher = More Stable Activation)")
        ax.set_ylabel("Condition")
        ax.set_xlabel("Role")

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "consistency_heatmap.png", dpi=150, bbox_inches="tight")
        return fig

    # ─── Plot 5: Role Discrimination Matrix ───────────────────────────

    def plot_role_discrimination(self, condition_label: str = None,
                                  save: bool = True):
        """Role discrimination matrix for a given condition (or best condition)."""
        if "fisher_ratio" not in self.df.columns:
            print("No fisher_ratio data. Run experiment with semantic enrichment first.")
            return None

        label_col = self._label_col()

        # Pick condition with highest mean fisher_ratio
        if condition_label is None:
            grouped = self.df.groupby(label_col)["fisher_ratio"].mean()
            condition_label = grouped.idxmax()
            print(f"  Best condition (highest fisher_ratio): {condition_label}")

        cond_df = self.df[self.df[label_col] == condition_label]
        cond_id = cond_df["condition"].iloc[0] if "condition" in cond_df.columns else condition_label

        role_resp_map = {}
        for role_id in cond_df["role_id"].unique():
            role_resp_map[role_id] = cond_df[cond_df["role_id"] == role_id]["response"].tolist()

        result = role_discrimination(role_resp_map)
        dist_matrix = result["distance_matrix"]
        role_ids = result["role_ids"]

        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(dist_matrix, annot=True, fmt=".2f", cmap="Reds",
                   xticklabels=role_ids, yticklabels=role_ids, ax=ax)
        ax.set_title(f"Role Discrimination Matrix - {condition_label}\n"
                    f"Fisher ratio = {result['fisher_ratio']:.2f} "
                    f"(higher = better separation)")

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / f"role_discrimination_{cond_id}.png",
                       dpi=150, bbox_inches="tight")
        return fig

    # ─── Plot 6: Composite Activation Score ────────────────────────────

    def plot_composite_scores(self, save: bool = True):
        """Composite activation score comparison across conditions.

        Computes real scores from data (not placeholders).
        """
        label_col = self._label_col()

        scores = {}
        # Warn if semantic columns are missing (indicates enrichment was not run)
        semantic_cols = ["semantic_distance", "consistency", "fisher_ratio"]
        missing_semantic = [c for c in semantic_cols if c not in self.df.columns]
        if missing_semantic:
            print(f"  WARNING: missing semantic columns {missing_semantic}")
            print(f"  Run experimenter._enrich_results_with_semantic_measures() first.")

        for cond in self.df[label_col].unique():
            cond_df = self.df[self.df[label_col] == cond]

            # Aggregate measures across all samples in this condition
            # Use NaN (not placeholder) when data is missing, so activation_score
            # will produce NaN rather than silently using fake values.
            measures = {
                "vocab_density": cond_df["vocab_density"].mean() if "vocab_density" in cond_df.columns else np.nan,
                "reasoning_density": cond_df["reasoning_density"].mean() if "reasoning_density" in cond_df.columns else np.nan,
                "semantic_distance": cond_df["semantic_distance"].mean() if "semantic_distance" in cond_df.columns else np.nan,
                "consistency": cond_df["consistency"].mean() if "consistency" in cond_df.columns else np.nan,
                "fisher_ratio": cond_df["fisher_ratio"].mean() if "fisher_ratio" in cond_df.columns else np.nan,
            }

            # Add role_id for child handling (use first row's role_id)
            if "role_id" in cond_df.columns:
                measures["role_id"] = cond_df["role_id"].iloc[0]

            scores[cond] = activation_score(measures)

        if not scores:
            print("No data to compute composite scores.")
            return None

        fig, ax = plt.subplots(figsize=(max(8, len(scores) * 0.8), 5))
        conds = list(scores.keys())
        vals = list(scores.values())
        colors = sns.color_palette("Set2", len(conds))

        bars = ax.bar(range(len(conds)), vals, color=colors)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=30, ha="right")
        ax.set_ylabel("Composite Activation Score")
        ax.set_title("Composite Expert Activation Score by Condition (Real Data)")
        ax.set_ylim(0, 1)

        # Highlight the best
        best_idx = int(np.argmax(vals))
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(2)

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "composite_scores.png", dpi=150, bbox_inches="tight")
        return fig

    # ─── Statistical Tests ─────────────────────────────────────────────

    def significance_test(self, metric: str = "vocab_density",
                          condition_a: str = "A", condition_b: str = "B") -> dict:
        """Test if condition B significantly outperforms condition A on a metric.

        Uses Mann-Whitney U test (non-parametric).
        Maps condition IDs (A/B/C/V1...) to label names.
        """
        label_col = self._label_col()

        # Build mapping from condition ID to label
        id_to_label = {}
        if "condition" in self.df.columns:
            sub = self.df[["condition", label_col]].drop_duplicates()
            for _, row in sub.iterrows():
                id_to_label[row["condition"]] = row[label_col]
        elif "variant" in self.df.columns:
            sub = self.df[["variant", label_col]].drop_duplicates()
            for _, row in sub.iterrows():
                id_to_label[row["variant"]] = row[label_col]

        a_label = id_to_label.get(condition_a, condition_a)
        b_label = id_to_label.get(condition_b, condition_b)

        a_vals = self.df[self.df[label_col] == a_label][metric].values
        b_vals = self.df[self.df[label_col] == b_label][metric].values

        if len(a_vals) == 0 or len(b_vals) == 0:
            return {"error": f"No data for {a_label} or {b_label}"}

        try:
            stat, p_value = stats.mannwhitneyu(b_vals, a_vals, alternative="greater")
        except ValueError as e:
            return {"error": str(e)}

        all_vals = np.concatenate([a_vals, b_vals])
        effect_size = (np.mean(b_vals) - np.mean(a_vals)) / (np.std(all_vals) + 1e-10)

        return {
            "metric": metric,
            "condition_a": a_label,
            "condition_b": b_label,
            "mean_a": float(np.mean(a_vals)),
            "mean_b": float(np.mean(b_vals)),
            "delta": float(np.mean(b_vals) - np.mean(a_vals)),
            "p_value": float(p_value),
            "effect_size_cohens_d": float(effect_size),
            "significant_at_005": p_value < 0.05,
            "significant_at_001": p_value < 0.01,
            "n_a": len(a_vals),
            "n_b": len(b_vals),
        }

    def full_significance_report(self) -> pd.DataFrame:
        """Run significance tests for all metrics, A vs B."""
        metrics = ["vocab_density", "reasoning_density", "hedge_count",
                   "avg_sentence_length"]
        # Only test metrics that exist in df
        metrics = [m for m in metrics if m in self.df.columns]
        rows = []
        for metric in metrics:
            result = self.significance_test(metric)
            if "error" not in result:
                rows.append(result)
        return pd.DataFrame(rows)

    def generate_all_plots(self, skip_missing: bool = True):
        """Generate all available plots."""
        print("Generating plots...")

        plots = [
            ("Condition comparison", lambda: self.plot_condition_comparison(save=True)),
            ("Semantic space (PCA)", lambda: self.plot_semantic_space(method="pca", save=True)),
            ("Tradeoff curve", lambda: self.plot_tradeoff_curve(save=True)),
            ("Consistency heatmap", lambda: self.plot_consistency_heatmap(save=True)),
            ("Composite scores", lambda: self.plot_composite_scores(save=True)),
        ]

        for name, plot_fn in plots:
            try:
                fig = plot_fn()
                if fig is not None:
                    print(f"  OK: {name}")
                else:
                    print(f"  SKIP: {name} (no data)")
            except Exception as e:
                if skip_missing:
                    print(f"  FAIL: {name}: {e}")
                else:
                    raise

        print(f"All plots saved to {self.output_dir}/")
