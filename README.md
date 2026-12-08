# Graph Coarsening for Molecular Property Prediction

Compares an atom-level GIN (**baseline**) with a two-stage **coarsening** model on
MoleculeNet classification datasets:

1. A 1-layer GIN atom encoder is trained for a short warm-up.
2. Molecules are split into BRICS fragments; atom embeddings are mean-pooled into
   fragment supernodes and bonds between fragments become supernode edges.
3. A 2-layer GIN is trained on the coarsened graphs.

Both methods use the same embedding, readout (attention pooling), MLP head,
optimizer and total epoch budget.

## Setup

```bash
pip install -r requirements.txt
```

Datasets are downloaded automatically by PyTorch Geometric into `data/`.

## Reproducing the paper benchmark

```bash
python run_all_experiments.py
```

Runs the baseline and coarsening methods on ClinTox, BACE, BBBP, SIDER, Tox21 and HIV
(12 runs, each a call to `run.py`), then runs `summarize.py`. Seeds default to
`config.yaml` and can be overridden:

```bash
python run_all_experiments.py --rep-seeds 2000 2001 --model-seeds 9 99
```

- Run it from the repository root.
- It stops at the first failed run; `summarize.py` runs only if all 12 runs succeed.
- HIV (~41k molecules) dominates the total runtime. For a quick check, use
  `--rep-seeds 2000 --model-seeds 9`.

## Running a single experiment

```bash
python run.py --dataset ClinTox --method baseline
python run.py --dataset ClinTox --method coarsening
python summarize.py
```

Hyperparameters and seeds are in `config.yaml`. Seeds can be overridden from the
command line, e.g. to run a single repetition with one model seed:

```bash
python run.py --dataset ClinTox --method baseline --rep-seeds 2000 --model-seeds 9
```

Each run is seeded with `rep_seed + fold + model_seed`. All repetitions are written
to a single file, `results/raw/{dataset}_{method}.csv` (one row per rep × fold × seed).

## Evaluation protocol

- 5 repetitions × 5-fold **scaffold** cross-validation (Murcko scaffolds, `GroupKFold`);
  scaffolds are shuffled with each repetition seed.
- 3 model seeds per fold; seeds are averaged within each fold.
- Metric: ROC-AUC averaged over tasks (missing labels ignored).
- Reported: mean ± std of ROC-AUC over the 25 folds, total training time and time per epoch.

`summarize.py` writes `results/summary.csv` (mean ± std over all folds, per dataset and
method) and `results/summary_per_rep.csv` (mean ± std over the folds of each `rep_seed`).

## Equivalence analysis (TOST)

Run the paired TOST analysis against the baseline and coarsening methods:

```bash
python run_tost.py
```

It matches observations by `(dataset, rep, fold)` and uses an absolute AUC margin of
`±0.03`. The analysis evaluates only predictive performance; training time is not
included. Results are written to `results/statistical/tost_results.csv`,
`results/statistical/tost_paired_partitions.csv`, and, when `xlsxwriter` is
available, `results/statistical/tost_results.xlsx`.

The AUC margin and significance level can be changed from the command line:

```bash
python run_tost.py --auc-margin 0.02 --alpha 0.05
```

## Layout

```
config.yaml             hyperparameters and seeds
run_all_experiments.py  full benchmark: 6 datasets × 2 methods, then summarize.py
run.py                  runs one dataset × method → results/raw/{dataset}_{method}.csv
summarize.py            results/raw/*.csv → results/summary.csv, results/summary_per_rep.csv
src/data.py             dataset loading, scaffold CV folds
src/coarsening.py       BRICS clusters, mean-pool coarsening, supernode dataset
src/models.py           BaselineGNN, WarmupModel, SupernodeGNN
src/train.py            training loop, ROC-AUC evaluation, seeding
```
