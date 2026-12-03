"""Test one shared expression-response slope across all compounds, with separate intercepts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from analysis import GRID, MODEL_GENES, load_inputs, summarize_rows, variable_panel


def pooled_inputs(data, expression, splits, evaluation_split):
    fit_splits = ["train"] if evaluation_split == "validation" else ["train", "validation"]
    fit_ids = splits.index[splits.isin(fit_splits)]
    panel = variable_panel(expression, fit_ids)
    if panel.isna().any().any():
        raise ValueError("The study's prepared matched expression table should have no missing values.")
    fit = data.loc[data["split"].isin(fit_splits)]
    evaluation = data.loc[data["split"] == evaluation_split].copy()
    # Residualize each predictor and the response against compound identity, using
    # fitting pairs only. Pool cross-products across compounds to rank the genes.
    cross = np.zeros(panel.shape[1])
    sum_squares = np.zeros_like(cross)
    gene_means, auc_means = {}, {}
    for compound, rows in fit.groupby("drug_id", sort=True):
        x = panel.loc[rows["cell_id"]].to_numpy(dtype=float)
        y = rows["auc"].to_numpy()
        gene_means[compound] = x.mean(axis=0)
        auc_means[compound] = y.mean()
        x -= gene_means[compound]
        cross += x.T @ (y - auc_means[compound])
        sum_squares += np.einsum("ij,ij->j", x, x)
    # The response-sum-of-squares denominator is common to all candidate genes.
    correlations = np.divide(np.abs(cross), np.sqrt(sum_squares),
                             out=np.zeros_like(cross), where=sum_squares > 0)
    best = np.argsort(-correlations, kind="stable")[:MODEL_GENES]
    scale = np.sqrt(sum_squares[best] / len(fit))
    if (scale <= 0).any():
        raise ValueError("Too few varying genes for the pooled model.")
    genes = panel.columns[best]
    means_by_drug = pd.DataFrame.from_dict({k: v[best] for k, v in gene_means.items()}, orient="index")

    def centered_inputs(rows):
        observed = panel.loc[rows["cell_id"], genes].to_numpy(dtype=float)
        means = means_by_drug.loc[rows["drug_id"]].to_numpy()
        return (observed - means) / scale

    y_train = fit["auc"].to_numpy() - fit["drug_id"].map(auc_means).to_numpy()
    pred = evaluation[["cell_id", "drug_id", "drug_name", "auc"]].rename(columns={"auc": "actual"})
    pred["baseline"] = evaluation["drug_id"].map(auc_means)
    return centered_inputs(fit), y_train, centered_inputs(evaluation), pred, genes


def fit_setting(x, y, eval_x, template, alpha, split):
    # Subtracting compound means is equivalent to including unpenalized compound
    # intercepts. The regularization penalty applies only to the shared RNA slopes.
    model = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky").fit(x, y)
    pred = template.assign(pooled_ridge=template["baseline"].to_numpy() + model.predict(eval_x))
    ranks = [df["actual"].corr(df["pooled_ridge"], method="spearman")
             for _, df in pred.groupby("drug_id") if df["pooled_ridge"].nunique() > 1 and df["actual"].nunique() > 1]
    return pred, {"split": split, "alpha": alpha, "n_fit": len(y), **summarize_rows(pred, "pooled_ridge"),
                  "median_spearman": np.median(ranks) if ranks else np.nan}


def run(prepared, out):
    response, expression = load_inputs(prepared)
    splits = pd.read_csv(out / "cell_splits.csv", dtype={"cell_id": str}).set_index("cell_id")["split"]
    compounds = pd.read_csv(out / "train_drug_stats.csv", dtype={"drug_id": str})["drug_id"]
    data = response.loc[response["drug_id"].isin(compounds)].sort_values(["drug_id", "cell_id"]).copy()
    data["split"] = data["cell_id"].map(splits)
    if data["split"].isna().any():
        raise ValueError("Every modeled pair must have a split from the original experiment.")
    scores, selected_genes = [], []
    alpha = None
    for split in ("validation", "test"):
        x, y, eval_x, template, genes = pooled_inputs(data, expression, splits, split)
        selected_genes.extend({"split_evaluated": split, "rank": i, "gene": gene}
                              for i, gene in enumerate(genes, 1))
        for candidate in GRID["ridge"] if split == "validation" else [alpha]:
            pred, row = fit_setting(x, y, eval_x, template, candidate, split)
            scores.append(row)
            if split == "test":
                pred.to_csv(out / "pooled_ridge_predictions.csv.gz", index=False,
                            compression={"method": "gzip", "mtime": 0})
        if split == "validation":
            alpha = min(scores, key=lambda r: r["rmse"])["alpha"]
    result = pd.DataFrame(scores)
    result["selected"] = result["alpha"].eq(alpha)
    result.to_csv(out / "pooled_ridge.csv", index=False)
    pd.DataFrame(selected_genes).to_csv(out / "pooled_ridge_genes.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.results)
