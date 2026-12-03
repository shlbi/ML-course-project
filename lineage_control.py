"""Compare basal expression models with a fixed tissue-of-origin baseline on the same test pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import bootstrap_gain, summarize_rows


# Fixed before evaluation. Each tissue's mean gets the weight of ten additional
# measurements at that compound's overall mean to stabilize sparsely sampled tissues.
PRIOR_LINES = 10


def run(data, results):
    id_types = {"cell_id": str, "drug_id": str}
    pairs = pd.read_csv(data / "responses.csv.gz", dtype=id_types)
    sites = pd.read_csv(data / "cell_metadata.csv", dtype={"cell_id": str},
                        usecols=["cell_id", "lineage"])
    splits = pd.read_csv(results / "cell_splits.csv", dtype={"cell_id": str})
    predictions = pd.read_csv(results / "predictions.csv.gz", dtype=id_types)
    selected = json.loads((results / "summary.json").read_text())["selected_model"]
    panel = predictions["drug_id"].unique()
    annotated = (pairs.loc[pairs["drug_id"].isin(panel)]
                 .merge(splits, on="cell_id", how="left", validate="many_to_one")
                 .merge(sites, on="cell_id", how="left", validate="many_to_one"))
    observed = annotated.loc[annotated["split"].eq("test"), ["cell_id", "drug_id", "lineage", "auc"]]
    test = predictions.merge(observed, on=["cell_id", "drug_id"], how="outer", validate="one_to_one")
    if len(test) != len(predictions) or not np.allclose(test["actual"], test["auc"]):
        raise ValueError("Test pairs or observed outcomes differ from the main experiment.")

    fit = annotated.loc[annotated["split"].isin(["train", "validation"])]
    means = fit.groupby("drug_id")["auc"].mean()
    group = fit.groupby(["drug_id", "lineage"])["auc"].agg(["sum", "size"])
    test = test.join(group, on=["drug_id", "lineage"])
    overall = test["drug_id"].map(means)
    if not np.allclose(overall, test["baseline"]):
        raise ValueError("Recomputed fit means do not match the main compound baseline.")
    # Missing tissue labels and unseen drug/tissue groups have count zero.
    test["tissue_only"] = ((test["sum"].fillna(0) + PRIOR_LINES * overall)
                           / (test["size"].fillna(0) + PRIOR_LINES))

    rows = []
    for model in ("baseline", "tissue_only", selected):
        correlations = []
        for _, cohort in test.groupby("drug_id"):
            if cohort[model].nunique() > 1 and cohort["actual"].nunique() > 1:
                correlations.append(cohort[model].corr(cohort["actual"], method="spearman"))
        rows.append({"model": model, **summarize_rows(test, model),
                     "median_within_compound_spearman": np.median(correlations) if correlations else np.nan})
    metrics = pd.DataFrame(rows).set_index("model")
    metrics.to_csv(results / "lineage_control.csv")
    rmse = metrics["rmse"]
    tissue_baseline = test.assign(baseline=test["tissue_only"])
    interval = bootstrap_gain(tissue_baseline, selected)
    summary = {
        "test_pairs": len(test), "test_lines": int(test["cell_id"].nunique()),
        "tested_compounds": len(panel), "primary_sites_in_fit": int(fit["lineage"].nunique()),
        "fit_pairs": len(fit), "shrinkage_pseudo_lines": PRIOR_LINES,
        "fallback_pairs_for_missing_or_unseen_site": int(test["size"].isna().sum()),
        "selected_expression_model": selected,
        "rmse_tissue_minus_expression": float(rmse["tissue_only"] - rmse[selected]),
        "fraction_mse_reduction_vs_tissue": float(1 - (rmse[selected] / rmse["tissue_only"]) ** 2),
        "bootstrap": {**interval, "contrast": "tissue-only RMSE minus selected expression model RMSE"},
    }
    (results / "lineage_control.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(metrics.round(4).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.results)
