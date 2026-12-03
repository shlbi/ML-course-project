"""Predict measured CTRPv2 response for cell lines excluded from model fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


SEED = 3156
PANEL_SIZE = 48
VARIABLE_GENES = 1_000
MODEL_GENES = 64
N_TREES = 80
GRID = {"ridge": (1, 32, 256), "extra_trees": (2, 8)}
N_BOOTSTRAP = 4_000


def load_inputs(directory):
    responses = pd.read_csv(directory / "responses.csv.gz", dtype={"cell_id": str, "drug_id": str})
    expression = pd.read_csv(directory / "expression.csv.gz", dtype={"cell_id": str}).set_index("cell_id")
    if expression.index.has_duplicates or expression.columns.has_duplicates:
        raise ValueError("Expression matrix must have unique cell IDs and gene columns.")
    if responses.duplicated(["cell_id", "drug_id"]).any():
        raise ValueError("Response preparation must aggregate replicate cell–drug pairs.")
    if responses[["cell_id", "drug_id", "drug_name", "auc"]].isna().any().any():
        raise ValueError("Missing ID, drug name, or response in the prepared measurements.")
    if not np.isfinite(responses["auc"]).all():
        raise ValueError("Nonfinite response in the prepared measurements.")
    common = sorted(set(expression.index) & set(responses["cell_id"]))
    responses = responses.loc[responses["cell_id"].isin(common)].copy()
    expression = expression.loc[common].astype("float32").replace([np.inf, -np.inf], np.nan)
    return responses, expression


def split_cells(cell_ids):
    shuffled = np.random.default_rng(SEED).permutation(sorted(cell_ids))
    train_end = int(0.6 * len(shuffled))
    validation_end = train_end + int(0.2 * len(shuffled))
    labels = np.full(len(shuffled), "test", dtype=object)
    labels[:train_end] = "train"
    labels[train_end:validation_end] = "validation"
    return pd.Series(labels, index=pd.Index(shuffled, name="cell_id"), name="split").sort_index()


def choose_compounds(responses):
    # Eligibility sees training coverage, with no response magnitudes or test coverage used.
    train = responses.loc[responses["split"] == "train"]
    coverage = train.groupby("drug_id", sort=False).size().rename("n").reset_index()
    coverage = coverage.sort_values(["n", "drug_id"], ascending=[False, True])
    selected = coverage.head(PANEL_SIZE)
    if len(selected) != PANEL_SIZE or selected["n"].min() < 30:
        raise ValueError(f"Expected at least {PANEL_SIZE} compounds with adequate training coverage.")
    return selected["drug_id"].tolist()


def variable_panel(expression, fitting_ids):
    fit = expression.loc[sorted(fitting_ids)]
    enough = fit.notna().mean() >= 0.8
    variance = fit.loc[:, enough].var()
    # Stable name-based tie-breaking makes rankings insensitive to input column order.
    ranked = variance[variance.gt(0)].sort_index().sort_values(ascending=False, kind="stable")
    if len(ranked) < MODEL_GENES:
        raise ValueError("Insufficient informative RNA predictors.")
    return expression.loc[:, ranked.index[:VARIABLE_GENES]]


def select_features(panel, fit, evaluation):
    # Each drug can have a different set of assayed lines; its medians and Pearson
    # screening therefore use exactly the fit rows with measured outcomes for that drug.
    x_fit = panel.loc[fit["cell_id"]].to_numpy(dtype=float)
    x_eval = panel.loc[evaluation["cell_id"]].to_numpy(dtype=float)
    observed = np.isfinite(x_fit).any(axis=0)
    x_fit, x_eval = x_fit[:, observed], x_eval[:, observed]
    medians = np.nanmedian(x_fit, axis=0)
    x_fit = np.where(np.isfinite(x_fit), x_fit, medians)
    x_eval = np.where(np.isfinite(x_eval), x_eval, medians)
    means, scales = x_fit.mean(axis=0), x_fit.std(axis=0)
    varying = scales > 1e-10
    if varying.sum() < MODEL_GENES:
        raise ValueError("Too few varying genes for one compound.")
    x_fit = (x_fit[:, varying] - means[varying]) / scales[varying]
    x_eval = (x_eval[:, varying] - means[varying]) / scales[varying]
    y = fit["auc"].to_numpy()
    centered = y - y.mean()
    # All x columns are standardized, so |x' centered_y| has the same order as |r|.
    scores = np.abs(x_fit.T @ centered)
    selected = np.argsort(-scores, kind="stable")[:MODEL_GENES]
    gene_names = panel.columns[observed][varying][selected].tolist()
    return x_fit[:, selected], x_eval[:, selected], y, gene_names


def predict(family, setting, fit_x, y, eval_x):
    if family == "ridge":
        estimator = Ridge(alpha=setting, solver="cholesky")
    else:
        estimator = ExtraTreesRegressor(
            n_estimators=N_TREES, min_samples_leaf=setting, max_features=0.5,
            random_state=SEED, n_jobs=1,
        )
    return estimator.fit(fit_x, y).predict(eval_x)


def evaluate_drug(drug_id, rows, matrix, split, grids):
    fit = rows.loc[rows["split"] == "train"] if split == "validation" else rows.loc[rows["split"] != "test"]
    evaluation = rows.loc[rows["split"] == split].sort_values("cell_id")
    if evaluation.empty:
        raise ValueError(f"No evaluation cell lines for compound {drug_id}, {split}.")
    fit_x, eval_x, y, features = select_features(matrix, fit, evaluation)
    predictions = evaluation[["cell_id", "drug_id", "drug_name", "auc"]].rename(columns={"auc": "actual"}).copy()
    predictions["baseline"] = y.mean()
    for family, values in grids.items():
        for value in values:
            predictions[f"{family}_{value}"] = predict(family, value, fit_x, y, eval_x)
    return predictions, features


def run_phase(data, expression, splits, drugs, split, grid, jobs):
    fit_ids = splits.index[splits.eq("train") if split == "validation" else splits.ne("test")]
    panel = variable_panel(expression, fit_ids)
    by_drug = dict(tuple(data.groupby("drug_id", sort=False)))
    fits = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(evaluate_drug)(drug, by_drug[drug], panel, split, grid) for drug in drugs
    )
    predictions = pd.concat([result[0] for result in fits], ignore_index=True)
    feature_rows = [
        {"split_evaluated": split, "drug_id": drug, "rank": rank, "gene": gene}
        for drug, (_, genes) in zip(drugs, fits) for rank, gene in enumerate(genes, start=1)
    ]
    return predictions, feature_rows


def select_settings(validation):
    rows, chosen = [], {}
    for family, values in GRID.items():
        scores = {}
        for value in values:
            diff = validation[f"{family}_{value}"] - validation["actual"]
            rmse = np.sqrt(np.mean(diff ** 2))
            rows.append({"model": family, "parameter": "alpha" if family == "ridge" else "min_samples_leaf",
                         "value": value, "n": len(validation), "rmse": rmse, "mae": np.mean(np.abs(diff))})
            scores[value] = rmse
        chosen[family] = min(scores, key=scores.get)
    return pd.DataFrame(rows), chosen


def selected_predictions(frame, chosen):
    columns = {f"{family}_{value}": family for family, value in chosen.items()}
    return frame[["cell_id", "drug_id", "drug_name", "actual", "baseline", *columns]].rename(columns=columns)


def summarize_rows(frame, model):
    actual = frame["actual"].to_numpy()
    pred = frame[model].to_numpy()
    squared_error = np.sum((pred - actual) ** 2)
    total = np.sum((actual - actual.mean()) ** 2)
    baseline = np.sum((frame["baseline"].to_numpy() - actual) ** 2)
    return {"n": len(frame), "rmse": np.sqrt(squared_error / len(frame)),
            "mae": np.mean(np.abs(actual - pred)), "r2": 1 - squared_error / total if total else np.nan,
            "baseline_r2": 1 - squared_error / baseline if baseline else np.nan}


def scores(predictions, split):
    metric_rows, compound_rows = [], []
    for model in ("baseline", *GRID):
        per_drug = []
        for (drug_id, name), group in predictions.groupby(["drug_id", "drug_name"], sort=True):
            x, y = group[model].to_numpy(), group["actual"].to_numpy()
            # For a constant forecast, within-compound rank correlation is undefined.
            correlation = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]) if np.ptp(x) and np.ptp(y) else np.nan
            per_drug.append({"split": split, "model": model, "drug_id": drug_id, "drug_name": name,
                             **summarize_rows(group, model), "spearman": correlation})
        compound_rows.extend(per_drug)
        correlations = [row["spearman"] for row in per_drug if np.isfinite(row["spearman"])]
        metric_rows.append({"split": split, "model": model, **summarize_rows(predictions, model),
                            "median_spearman": np.median(correlations) if correlations else np.nan})
    return metric_rows, compound_rows


def bootstrap_gain(test, family):
    # Sample cell lines, keeping all corresponding compound outcomes together.
    squared = pd.DataFrame({"cell_id": test["cell_id"], "base": (test["actual"] - test["baseline"]) ** 2,
                            "model": (test["actual"] - test[family]) ** 2, "n": 1})
    cells = squared.groupby("cell_id").sum()
    sampled = np.random.default_rng(SEED).integers(0, len(cells), size=(N_BOOTSTRAP, len(cells)))
    n = cells["n"].to_numpy()[sampled].sum(axis=1)
    base_rmse = np.sqrt(cells["base"].to_numpy()[sampled].sum(axis=1) / n)
    model_rmse = np.sqrt(cells["model"].to_numpy()[sampled].sum(axis=1) / n)
    lo, hi = np.quantile(base_rmse - model_rmse, [0.025, 0.975])
    return {"replicates": N_BOOTSTRAP, "unit": "cell line", "seed": SEED,
            "contrast": "baseline RMSE minus selected model RMSE, fixed test predictions",
            "percentile_95": [float(lo), float(hi)]}


def run(data_dir, out, jobs):
    responses, expression = load_inputs(data_dir)
    splits = split_cells(expression.index)
    responses["split"] = responses["cell_id"].map(splits)
    drugs = choose_compounds(responses)
    data = responses.loc[responses["drug_id"].isin(drugs)].sort_values(["drug_id", "cell_id"]).copy()
    if len(data) < 10_000:
        raise ValueError("Selected panel has fewer than 10,000 distinct cell–compound responses.")
    out.mkdir(parents=True, exist_ok=True)
    splits.to_csv(out / "cell_splits.csv")
    train = data.loc[data["split"] == "train"]
    grouped = train.groupby(["drug_id", "drug_name"])["auc"]
    statistics = grouped.agg(n="size", mean="mean", median="median", std="std")
    statistics["q25"], statistics["q75"] = grouped.quantile(.25), grouped.quantile(.75)
    statistics.to_csv(out / "train_drug_stats.csv")

    print(f"Validation: {len(drugs)} compounds, {len(data):,} distinct measured pairs.", flush=True)
    validation_raw, features = run_phase(data, expression, splits, drugs, "validation", GRID, jobs)
    grid_table, chosen = select_settings(validation_raw)
    grid_table.to_csv(out / "validation_grid.csv", index=False)
    validation = selected_predictions(validation_raw, chosen)
    val_metrics, per_val = scores(validation, "validation")
    preferred = min((row for row in val_metrics if row["model"] != "baseline"), key=lambda r: r["rmse"])["model"]
    print(f"Validation-selected family: {preferred}; settings: {chosen}", flush=True)

    final_grid = {name: [value] for name, value in chosen.items()}
    test_raw, refit_features = run_phase(data, expression, splits, drugs, "test", final_grid, jobs)
    test = selected_predictions(test_raw, chosen)
    test_metrics, per_test = scores(test, "test")
    pd.DataFrame(features + refit_features).to_csv(out / "gene_features.csv", index=False)
    metrics = pd.DataFrame(val_metrics + test_metrics)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(per_val + per_test).to_csv(out / "drug_metrics.csv", index=False)
    test.to_csv(out / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary = {
        "seed": SEED, "selected_model": preferred, "selected_parameters": chosen,
        "matched_pairs": len(responses), "matched_cell_lines": len(splits),
        "matched_compounds": int(responses["drug_id"].nunique()), "input_genes": expression.shape[1],
        "selected_compounds": len(drugs), "panel_pairs": len(data), "panel_cell_lines": int(data["cell_id"].nunique()),
        "paired_rows_by_split": {str(k): int(v) for k, v in data["split"].value_counts().items()},
        "eligible_lines_by_split": {str(k): int(v) for k, v in splits.value_counts().items()},
        "panel_lines_by_split": {str(k): int(v) for k, v in data.groupby("split")["cell_id"].nunique().items()},
        "variable_genes_maximum": VARIABLE_GENES, "genes_per_model": MODEL_GENES,
        "trees_per_forest": N_TREES, "bootstrap": bootstrap_gain(test, preferred),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("prepared"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3, help="parallel drug fits")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.out, args.jobs)
