"""Match CTRPv2.1 drug-response curves and basal cell-line gene expression."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVE = "CTRPv2.1_2016_pub_NatChemBiol_12_109.zip"
SOURCE = "https://d1hp0ufb0xxisr.cloudfront.net/CTD2/Broad/" + ARCHIVE
SHA256 = "74cb356a430b5f87bc88774a497e2ca3d5131cdf701a7c3d5eef3b096264308c"


def verify_archive(path):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError(f"{path} does not match the published archive used in this project.")


def get_archive(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / ARCHIVE
    if path.exists():
        verify_archive(path)
        return path
    with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with urlopen(SOURCE, timeout=120) as src, temp_path.open("wb") as dest:
            shutil.copyfileobj(src, dest, length=1024 * 1024)
        verify_archive(temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def load_table(archive, name, **options):
    with archive.open(f"v21.{name}.txt") as handle:
        return pd.read_csv(handle, sep="\t", **options)


def save_csv(frame, dest, **options):
    frame.to_csv(dest, compression={"method": "gzip", "compresslevel": 1, "mtime": 0}, **options)


def prepare(raw_dir, output):
    path = get_archive(raw_dir)
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        auc = load_table(archive, "data.auc_sensitivities").rename(columns={
            "master_ccl_id": "cell_id", "master_cpd_id": "drug_id", "area_under_curve": "auc",
        })
        lines = load_table(archive, "meta.per_cell_line").rename(columns={
            "master_ccl_id": "cell_id", "ccl_name": "cell_name", "ccle_primary_site": "lineage",
        })
        drugs = load_table(archive, "meta.per_compound").rename(columns={
            "master_cpd_id": "drug_id", "cpd_name": "drug_name",
        })
        genes = load_table(archive, "meta.gex_features", keep_default_na=False)
        long_expr = load_table(archive, "data.gex_avg_log2", dtype={
            "idx_gene_feature": "int32", "master_ccl_id": "int32", "mrna_expression_avg_log2": "float32",
        })
    # No supervised selection: every published basal expression feature enters the prepared file.
    expr = long_expr.pivot(index="master_ccl_id", columns="idx_gene_feature", values="mrna_expression_avg_log2")
    del long_expr
    if expr.isna().any().any() or not np.isfinite(expr.to_numpy()).all():
        raise ValueError("Unexpected incomplete basal expression matrix.")
    n_probes = expr.shape[1]
    # 'gene_primary_name' stores the names; 'gene_symbol' is a 0/1 indicator in this release.
    probe_names = genes.set_index("idx_gene_feature")["gene_primary_name"]
    expr.columns = probe_names.loc[expr.columns].to_list()
    # Two genes each have two probe sets. Average the supplied log2 expression within each line.
    expr = expr.T.groupby(level=0, sort=True).mean().T.sort_index()
    expr.index.name = "cell_id"

    if auc[["drug_id", "cell_id", "auc"]].isna().any().any() or not np.isfinite(auc["auc"]).all():
        raise ValueError("Unexpected blank or nonfinite response.")
    pair_cols = ["cell_id", "drug_id"]
    pairs_before = auc[pair_cols].drop_duplicates()
    matched = auc.loc[auc["cell_id"].isin(expr.index)]
    # Give each observed cell-line/compound combination exactly one response.
    grouped = matched.groupby(pair_cols, sort=True)["auc"]
    responses = grouped.mean().reset_index().merge(drugs[["drug_id", "drug_name"]], on="drug_id",
                                                    how="left", validate="many_to_one")
    if responses["drug_name"].isna().any():
        raise ValueError("A compound identifier did not match the study metadata.")
    responses = responses[["cell_id", "drug_id", "drug_name", "auc"]].sort_values(pair_cols)
    expr = expr.loc[sorted(responses["cell_id"].unique())]
    cells = lines[lines.cell_id.isin(expr.index)][["cell_id", "cell_name", "lineage"]]
    compound_meta = drugs[drugs.drug_id.isin(responses.drug_id)][["drug_id", "drug_name", "cpd_status"]]
    save_csv(responses, output / "responses.csv.gz", index=False, float_format="%.9g")
    save_csv(expr, output / "expression.csv.gz", float_format="%.7g")
    cells.sort_values("cell_id").to_csv(output / "cell_metadata.csv", index=False)
    compound_meta.sort_values("drug_id").to_csv(output / "drug_metadata.csv", index=False)
    counts = {
        "archive": ARCHIVE, "url": SOURCE, "archive_sha256": SHA256,
        "response_measurements": len(auc), "response_cell_lines": int(auc.cell_id.nunique()),
        "response_compounds": int(auc.drug_id.nunique()), "unique_pairs_before_expression_match": len(pairs_before),
        "matched_response_measurements": len(matched), "unmatched_response_measurements": len(auc)-len(matched),
        "pairs_with_replicates_after_match": int((grouped.size() > 1).sum()),
        "replicate_rows_collapsed_after_match": len(matched)-len(responses),
        "pairs_without_expression": len(pairs_before)-len(responses),
        "matched_unique_pairs": len(responses), "matched_lines": len(expr), "matched_compounds": len(compound_meta),
        "expression_probe_sets": n_probes, "expression_genes": expr.shape[1],
        "missing_matched_expression_values": 0, "missing_matched_response_values": 0,
        "auc_min": float(responses.auc.min()), "auc_median": float(responses.auc.median()),
        "auc_max": float(responses.auc.max()),
    }
    (output / "data_summary.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"), help="Cache for original NCI study archive.")
    parser.add_argument("--out", type=Path, default=Path("prepared"), help="Destination for joined tables.")
    args = parser.parse_args()
    prepare(args.raw, args.out)
