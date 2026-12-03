# Can gene expression predict a cancer cell line’s response to a drug?

Saif Alshalabi · ITCS 3156, Introduction to Machine Learning · UNC Charlotte

This project asks whether gene-expression measurements taken before treatment improve predictions of drug sensitivity in cancer cell lines. Entire cell lines are held out for testing. The baseline predicts each drug’s average response in the training cell lines.

## Reproduce the project

Run these commands with Python 3.12 and Git installed. The fresh run downloads the 224 MB CTRP v2.1 archive into `raw/`, verifies its checksum, and extracts the measured response and baseline gene-expression data into `prepared/`.

```bash
git clone https://github.com/shlbi/ML-course-project.git
cd ML-course-project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py
python analysis.py
python pooled_ridge.py
python lineage_control.py
python figures.py
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step. The remaining Python commands are the same.

## Data and experimental design

The inputs come from the NCI CTD² archive accompanying Rees et al., which includes both drug responses and baseline log2 mRNA expression indexed by cell-line identifier. The outcome is the area under the viability-versus-concentration curve (AUC). A lower value indicates greater sensitivity over the tested concentration range. This is a cell-culture outcome.

| Preparation stage | Count |
| --- | ---: |
| Response measurements in the public v2.1 archive | 326,148 |
| Distinct cell-line–compound pairs before the expression match | 319,395 |
| Distinct pairs with a matching expression profile | 314,464 |
| Matched cell lines / compounds | 823 / 481 |
| Expression probes / unique gene names after combining duplicate probes | 18,543 / 18,541 |

Replicate responses are averaged within each cell-line–compound pair. The analysis assigns entire cell lines to training, validation, and test partitions with seed 3156. A fixed panel of the 48 compounds with the most training-set coverage makes modeling and comparison tractable. The primary models fit a separate regression for each compound. A second ridge model pools all 22,691 training pairs and uses a shared set of gene coefficients with a separate intercept for each compound. Its final refit uses all 30,271 training and validation pairs. On the fitting data, the pipeline ranks genes by variance, takes the top 1,000, and selects 64 by absolute correlation with that compound’s AUC. The final fits repeat feature selection on training plus validation data, keeping test outcomes separate.

Ridge regression and extremely randomized trees are compared with a per-compound training-mean baseline. Hyperparameters are selected by the pooled validation RMSE. On the held-out cell lines, pooled errors measure prediction accuracy across all assayed pairs. The median within-compound Spearman correlation measures how well a model orders different cell lines’ responses to the same compound. Each of these metrics answers a different question.

## Held-out results

The 48-compound panel contains **37,926 distinct pairs across 822 cell lines**. Training uses 22,691 responses, validation uses 7,580, and the final test uses 7,655 from 166 held-out cell lines. One expression-matched line had no measurement in the selected compound panel. Each compound-specific expression model uses 64 gene predictors.

| Final test model | RMSE | Mean absolute error | R² | Median within-compound Spearman correlation |
| --- | ---: | ---: | ---: | ---: |
| Compound mean | 2.143 | 1.551 | 0.631 | Undefined (constant within compound) |
| Pooled ridge, shared gene effects | 1.978 | 1.470 | 0.686 | 0.372 |
| Compound and tissue of origin | 1.855 | 1.338 | 0.723 | 0.421 |
| Compound-specific ridge | 1.767 | 1.280 | 0.749 | 0.474 |
| Extremely randomized trees | **1.738** | **1.260** | **0.757** | **0.480** |

The trees reduced test RMSE by **18.9%** compared with each compound’s mean and reduced squared error by **34.3%**. A paired bootstrap that resamples whole cell lines gives a 95% interval of 0.323–0.489 AUC units for the RMSE improvement. The tissue-of-origin comparison uses a tissue-specific mean for each compound, shrunk toward its overall mean. The expression model improved on this tissue-only comparator as well. The final test measures performance for these compounds in additional laboratory cell lines.

![Model performance across the 48 compounds](figures/model_comparison.png)

## Code and outputs

| Path | Contents |
| --- | --- |
| [prepare_data.py](prepare_data.py) | Downloads and verifies the source, merges response and expression measurements, and records preparation counts. |
| [analysis.py](analysis.py) | Splits cell lines, selects the compound panel, prepares predictors, tunes and refits the models, and scores predictions. |
| [pooled_ridge.py](pooled_ridge.py) | Fits one shared ridge model with compound-specific intercepts and writes [pooled results](results/pooled_ridge.csv), selected genes, and held-out predictions. |
| [lineage_control.py](lineage_control.py) | Fits the tissue-of-origin comparator using the same final test pairs. |
| [figures.py](figures.py) | Builds the training distribution, model comparison, and held-out prediction figures. |
| [results/summary.json](results/summary.json) and [results/validation_grid.csv](results/validation_grid.csv) | Experiment settings, partition sizes, uncertainty estimates, and validation tuning. |
| [results/metrics.csv](results/metrics.csv), [results/drug_metrics.csv](results/drug_metrics.csv), and [results/lineage_control.csv](results/lineage_control.csv) | Overall, per-compound, and tissue-comparison results. |
| [results/predictions.csv.gz](results/predictions.csv.gz), [results/cell_splits.csv](results/cell_splits.csv), and [results/gene_features.csv](results/gene_features.csv) | Held-out observed and predicted AUCs, cell-line assignments, and genes selected for each fit. |
| [figures/](figures/) | The three reproducible report figures. |

## Data and references

The public data archive is distributed by the National Cancer Institute’s Cancer Target Discovery and Development Network (CTD²). The original archive and prepared bulk tables are retrieved or generated by the setup command. Sources and terms are available from the [NCI CTD² portal](https://www.cancer.gov/about-nci/organization/dcb/research-programs/ctd2-data-portal) and the [Broad Institute Cancer Therapeutics Response Portal](https://portals.broadinstitute.org/ctrp.v2/).

Basu, Amrita, et al. “An Interactive Resource to Identify Cancer Genetic and Lineage Dependencies Targeted by Small Molecules.” *Cell*, vol. 154, no. 5, 2013, pp. 1151–61. [https://doi.org/10.1016/j.cell.2013.08.003](https://doi.org/10.1016/j.cell.2013.08.003).

Rees, Matthew G., et al. “Correlating Chemical Sensitivity and Basal Gene Expression Reveals Mechanism of Action.” *Nature Chemical Biology*, vol. 12, 2016, pp. 109–16. [https://doi.org/10.1038/nchembio.1986](https://doi.org/10.1038/nchembio.1986).

Seashore-Ludlow, Brinton, et al. “Harnessing Connectivity in a Large-Scale Small-Molecule Sensitivity Dataset.” *Cancer Discovery*, vol. 5, no. 11, 2015, pp. 1210–23. [https://doi.org/10.1158/2159-8290.CD-15-0235](https://doi.org/10.1158/2159-8290.CD-15-0235).
