"""Plot training responses and independently held-out cell-line predictions."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK = "#172C39"
TEAL = "#14796D"
RUST = "#AF5E36"
GRID = "#D8E1E3"
MUTED = "#4A6169"
MODEL_COLORS = {"ridge": TEAL, "extra_trees": RUST}
MODEL_NAMES = {"ridge": "Ridge", "extra_trees": "Extra trees"}
FIGSIZE = (6.6, 2.85)


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": .62,
        "grid.alpha": .85,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def save_figure(fig, path):
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def ranked_examples(frame, metric, fractions):
    ranked = frame.dropna(subset=[metric]).sort_values([metric, "drug_name", "drug_id"])
    if ranked.empty:
        raise ValueError(f"No drug has an available {metric} value.")
    positions = np.rint(np.asarray(fractions) * (len(ranked) - 1)).astype(int)
    return ranked.iloc[np.unique(positions)]


def training_distribution(prepared, results, output):
    draws = pd.read_csv(prepared / "responses.csv.gz", dtype={"cell_id": str, "drug_id": str})
    split = pd.read_csv(results / "cell_splits.csv", dtype={"cell_id": str})
    train_ids = split.loc[split["split"] == "train", "cell_id"]
    stats = pd.read_csv(results / "train_drug_stats.csv", dtype={"drug_id": str})
    chosen = ranked_examples(stats, "median", np.linspace(.10, .90, 6))
    train = draws[draws["cell_id"].isin(train_ids)]
    groups = [train.loc[train["drug_id"] == key, "auc"].dropna() for key in chosen["drug_id"]]
    if not all(len(group) for group in groups):
        raise ValueError("Each displayed compound must have training outcomes.")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=.28, right=.975, bottom=.205, top=.91)
    ax.grid(axis="x")
    ax.boxplot(
        groups, orientation="horizontal", tick_labels=chosen["drug_name"], widths=.55, whis=(10, 90),
        showfliers=False, patch_artist=True,
        medianprops={"color": INK, "linewidth": 1.7},
        boxprops={"facecolor": "#A1D0C7", "edgecolor": TEAL, "linewidth": .85},
        capprops={"color": TEAL}, whiskerprops={"color": TEAL, "linewidth": .95},
    )
    ax.tick_params(length=0, pad=4)
    ax.invert_yaxis()
    ax.set_title("Training responses across cell lines", loc="left", pad=6)
    ax.set_xlabel("Viability-curve area (AUC)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    save_figure(fig, output / "exploration.png")
    return [
        {"drug": str(row.drug_name), "n": len(group), "median": float(group.median()),
         "q10": float(group.quantile(.1)), "q90": float(group.quantile(.9))}
        for row, group in zip(chosen.itertuples(), groups)
    ]


def compare_models(metrics, output):
    test = metrics.loc[metrics["split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    fig.subplots_adjust(left=.13, right=.953, bottom=.23, top=.84, wspace=.20)
    notes = {}
    for ax, metric, title, label in zip(
        axes, ("baseline_r2", "spearman"), ("Error reduction vs. drug mean", "Cell-line ranking within a drug"),
        ("Reduction in squared error", "Spearman correlation"),
    ):
        ax.grid(axis="x")
        ax.axvline(0, color=INK, lw=1, ls="--", zorder=1)
        for i, (model, name) in enumerate(MODEL_NAMES.items()):
            rows = test.loc[test["model"] == model].sort_values("drug_id")
            values = rows[metric].dropna().to_numpy()
            if not len(values):
                raise ValueError(f"No test values for {metric}/{model}.")
            y = 1 - i
            # Jitter only the vertical positions. Each point represents one drug.
            jit = np.random.default_rng(3156).uniform(-.17, .17, size=len(values))
            clr = MODEL_COLORS[model]
            ax.scatter(values, y + jit, s=10, color=clr, alpha=.30, linewidths=0,
                       rasterized=True, zorder=2)
            p10, median, p90 = np.quantile(values, [.10, .50, .90])
            ax.plot([p10, p90], [y, y], lw=2.2, color=clr, zorder=3)
            ax.scatter([median], [y], s=34, marker="D", c=INK, edgecolor="white",
                       linewidths=.5, zorder=4)
            notes.setdefault(model, {})[metric] = {
                "n": int(len(values)), "median": float(median),
                "p10": float(p10), "p90": float(p90), "above_zero": int((values > 0).sum()),
            }
        ax.set_title(title, loc="left", fontsize=9.1, pad=9)
        ax.set_xlabel(label)
        ax.tick_params(length=0, pad=4)
        ax.set_yticks([0, 1], ["Extra trees", "Ridge"])
        ax.set_ylim(-.55, 1.55)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    save_figure(fig, output / "model_comparison.png")
    return notes


def holdout_examples(results, metrics, selected, output):
    if selected not in MODEL_NAMES:
        raise ValueError(f"Unexpected selected model: {selected}")
    pred = pd.read_csv(results / "predictions.csv.gz", dtype={"drug_id": str, "cell_id": str})
    usable_drugs = pred["drug_id"].value_counts()
    valid = metrics.loc[
        (metrics["split"] == "validation") & (metrics["model"] == selected) &
        (metrics["drug_id"].isin(usable_drugs[usable_drugs >= 10].index))
    ]
    chosen = ranked_examples(valid, "spearman", [.25, .75])
    if len(chosen) != 2:
        raise ValueError("The validation set must contain at least two ranked drugs.")
    plotted = pred.loc[pred["drug_id"].isin(chosen["drug_id"])]
    limits = plotted[["actual", selected, "baseline"]].to_numpy()
    low, high = np.nanmin(limits), np.nanmax(limits)
    margin = max((high - low) * .045, .01)
    limits = (low - margin, high + margin)
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.205, top=.72, wspace=.14)
    notes = []
    for ax, row in zip(axes, chosen.itertuples()):
        subset = plotted.loc[plotted["drug_id"] == row.drug_id]
        baseline = float(subset["baseline"].iloc[0])
        ax.grid()
        ax.plot(limits, limits, lw=1.15, color=MUTED, ls=":", zorder=1)
        ax.axhline(baseline, color=RUST, ls="--", lw=1.3, zorder=2)
        ax.scatter(subset["actual"], subset[selected], s=13, color=TEAL, alpha=.58,
                   linewidths=0, rasterized=True, zorder=3)
        ax.set_title(row.drug_name, loc="left", fontsize=9.1, pad=4)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.tick_params(length=0, pad=4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        test_metric = metrics.loc[
            (metrics["split"] == "test") & (metrics["model"] == selected) &
            (metrics["drug_id"] == row.drug_id)
        ].iloc[0]
        notes.append({"drug": str(row.drug_name), "n": len(subset), "baseline_prediction": baseline,
                      "validation_spearman": float(row.spearman),
                      "test_spearman": float(test_metric["spearman"]),
                      "test_mae": float(test_metric["mae"])})
    axes[0].set_ylabel("Predicted AUC")
    fig.supxlabel("Observed AUC", x=.54, y=.045, fontsize=8.5)
    legend = [
        Line2D([], [], color=TEAL, marker="o", linestyle="none", markersize=4.7,
               label=MODEL_NAMES[selected] + " prediction"),
        Line2D([], [], color=RUST, ls="--", lw=1.25, label="Drug-mean prediction"),
        Line2D([], [], color=MUTED, ls=":", lw=1.2, label="Perfect agreement"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.53, .995), ncol=3,
               fontsize=8, handlelength=2, columnspacing=1.65)
    save_figure(fig, output / "example_compounds.png")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.results / "summary.json").read_text())
    metrics = pd.read_csv(args.results / "drug_metrics.csv", dtype={"drug_id": str})
    apply_style()
    notes = {
        "eda_drugs": training_distribution(args.prepared, args.results, args.out),
        "model_comparison": compare_models(metrics, args.out),
        "selected_model": summary["selected_model"],
        "example_compounds": holdout_examples(args.results, metrics, summary["selected_model"], args.out),
    }
    print(json.dumps(notes, indent=2))


if __name__ == "__main__":
    main()
