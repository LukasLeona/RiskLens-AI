# RiskLens AI

[![checks](https://github.com/LukasLeona/RiskLens-AI/actions/workflows/checks.yml/badge.svg)](https://github.com/LukasLeona/RiskLens-AI/actions/workflows/checks.yml)
[Model card](MODEL_CARD.md) · [Analysis notebooks](notebooks) · [Latest metrics](reports/v3.json) · [Kaggle data](https://www.kaggle.com/datasets/rakeshnereduapalli/home-credit-default-risk)

## Version 3 · Ranking repayment difficulty

RiskLens uses seven Home Credit tables to study repayment difficulty. With the training cohort held constant at **215,197 applicants**, version 3 adds 187 features and compares ten combinations of LightGBM predictions. Both versions scored the same applicants in each holdout.

| Holdout | Applicants | v2 ROC AUC | v3 ROC AUC | Change | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Original | 20,431 | 0.7854 | **0.7904** | +0.0050 | +0.0014 to +0.0086 |
| Second | 51,452 | 0.7872 | **0.7972** | +0.0100 | +0.0078 to +0.0122 |

**At equal review capacity**, ranking the highest-scoring 10% of the second holdout flags 5,145 applicants in either version. V2 found 1,551 repayment difficulties and v3 found **1,588** (+37). Average precision across thresholds changed from 0.2769 to 0.2901.

![Holdout and review capacity comparison](reports/v3.png)

### How the model changed

* **History.** New features describe active balances, past-due bureau statements, changes in card utilization, point-of-sale payments and bursts of prior applications.
* **Context.** The current request is compared with prior loans and similar offers. Prices and offer frequencies use training rows alone.
* **Selection.** The best validation ROC AUC was 0.7923 with 50% history, 50% compact. The history model uses 821 trees with up to 31 leaves and the compact model uses 761 trees with up to 17. The selected raw margin receives logistic calibration.
* **Operating point.** At their separate validation cutoffs (15.5% and 16.5%), v2 and v3 respectively missed 2,178 and 2,168 events on the second holdout, with 5,455 and 5,065 false flags. These counts depend on both ranking and cutoff.

Both holdouts were previously evaluated for v2. They are useful for a repeat comparison within the historical dataset. Neither establishes future performance. See the [model card](MODEL_CARD.md) for timing caveats and the [v3 results](reports/v3.json) for training curves, subgroup errors, feature contributions and every candidate score. Research use only.

## Version 2 · Model comparison

An **equal-weight blend of two LightGBM models** reached 0.7836 validation ROC AUC. One uses 547 trees with up to 31 leaves and the other uses 516 trees with up to 15 leaves. The original model and the blend then scored the same applicants in each test cohort. The second cohort contains applicants outside the original modeling sample.

| Holdout | Applicants | v1 ROC AUC | v2 ROC AUC | Change | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Original | 20,431 | 0.7666 | **0.7854** | +0.0188 | +0.0136 to +0.0240 |
| Independent | 51,452 | 0.7634 | **0.7872** | +0.0238 | +0.0207 to +0.0270 |

On the independent cohort, average precision improved from 0.2449 to **0.2769** and Brier loss fell from 0.06697 to **0.06532**. These are random holdouts from the same historical dataset. Performance on future applications remains unknown.

**Threshold trade-off.** The original model used a 17.5% cutoff and the blend used 15.5%. On the independent cohort the blend caught 422 additional repayment difficulties and raised 1,267 additional false flags. The simulated cost fell from 17,188 to 16,345 units under a five-to-one penalty for missed events. These counts reflect both the model and cutoff changes. The blend missed 80.8% of events among applicants in their sixties and 38.4% among those in their twenties. These disparities warrant further study.

![Two-model comparison in Streamlit](reports/comparison.png)

### Where did the gain come from?

| Validation experiment | Training rows | Inputs | ROC AUC |
|---|---:|---:|---:|
| Original tuned LightGBM | 61,293 | 221 | 0.7636 |
| Same settings, larger training cohort | 215,197 | 221 | 0.7684 |
| Add 54 application features and 48 history features | 215,197 | 323 | 0.7721 |
| Selected pipeline | 215,197 | 323 | 0.7836 |

The new inputs describe application categories, score interactions, changes in payment timing and recent loan decisions. Three full-feature LightGBM fits and their four equal-weight margin blends competed on validation. The winner was calibrated and assigned a 15.5% threshold before holdout scoring. The [comparison report](reports/upgrade.json) includes every validation result, both holdout comparisons, simulated costs and subgroup errors. See the [model card](MODEL_CARD.md) for split construction, limits and the paired bootstrap.

## Original model diagnostics

The following outage, threshold and attribution results describe v1. The dashboard keeps them under **Baseline diagnostics**.

**What happens when a credit model loses a data feed?** Removing external scores from the same 20,431 holdout applications reduced the number of repayment difficulties detected from **602 to 52**. ROC AUC fell from 0.7666 to 0.7070. The small change in the ranking metric understates the impact at the fixed cutoff.

![Interactive comparison of seven simulated feed outages](reports/dashboard.png)

## Reliability under missing inputs

We replaced each feed and its derived features with missing values, then scored the same applicants using the original model, calibrator and 17.5% threshold. Each row below is an independent simulation. Intervals use 300 paired bootstrap samples.

| Missing inputs | ROC AUC | Change in ROC AUC (95% interval) | Flags changed | Events missed |
|---|---:|---:|---:|---:|
| None | 0.7666 | Reference | 0 | 1,038 |
| External scores and their mean | 0.7070 | −0.0596 (−0.0696 to −0.0479) | 2,152 | 1,588 |
| All five history tables | 0.7413 | −0.0252 (−0.0305 to −0.0202) | 1,176 | 1,055 |
| Installment payments | 0.7596 | −0.0070 (−0.0101 to −0.0041) | 717 | 1,009 |
| Credit bureau | 0.7606 | −0.0060 (−0.0088 to −0.0035) | 612 | 986 |

The bureau outage illustrates why the [full diagnostics](reports/diagnostics.json) include both types of error. Missed events fell by 52 while false flags rose by 382. A useful monitoring plan would track feed availability, missing-value rates and flag volume together. A fallback model would need separate training and evaluation.

## What does borrowing history add?

On the same validation applicants, adding five historical tables changed LightGBM ROC AUC from **0.7459 to 0.7559** (+0.0100). This experiment trains two models with identical settings. The outage study above keeps the fitted model fixed.

![Validation ROC AUC and holdout reliability](reports/benchmark.png)

## Holdout results

| Calibrated LightGBM | Measured value |
|---|---:|
| Applicants | 20,431 |
| ROC AUC | 0.7666 |
| 95% bootstrap interval | 0.7519–0.7785 |
| Average precision | 0.2479 |
| Event rate (random ranking reference) | 0.0803 |
| Brier loss before → after calibration | 0.067099 → 0.067102 |

Calibration slightly worsened Brier loss and left ranking unchanged. Average precision was 3.09 times the event rate. The strongest raw-margin contributors by mean absolute TreeSHAP magnitude were external_mean, DAYS_EMPLOYED, late_share. These are associations. The random holdout cannot establish how the model will perform on future cohorts.

## Study design

```mermaid
flowchart LR
  A[Kaggle archive] --> B[DuckDB aggregation]
  B --> C[Applicant features]
  C --> D[Hash sample]
  D --> E[Fit and tune]
  D --> F[Validation]
  E --> F
  F --> G[Calibrate and freeze]
  G --> H[Holdout report]
  H --> I[Streamlit]
  G --> J[Local simulation API]
```

The pipeline reads 307,511 labeled applications and 30,833,713 history rows. It produces 107 application features and 114 history features. To bound training cost on a four-thread machine, the models use 102,155 deterministically sampled applicants split into 61,293 fit, 20,431 validation and 20,431 test rows. [Source counts and checksum](reports/source.json) identify the precise input.

### Validation benchmark

| Pipeline | ROC AUC ↑ | Average precision ↑ | Brier loss ↓ |
|---|---:|---:|---:|
| blend | 0.7663 | 0.2536 | 0.06705 |
| xgboost | 0.7636 | 0.2505 | 0.06717 |
| tuned | 0.7636 | 0.2495 | 0.06719 |
| logistic | 0.7563 | 0.2415 | 0.06752 |
| history | 0.7559 | 0.2370 | 0.06790 |
| forest | 0.7511 | 0.2361 | 0.06834 |
| catboost | 0.7484 | 0.2280 | 0.06892 |
| application | 0.7459 | 0.2300 | 0.06814 |

Application and history are the matched LightGBM pair. The tuned model uses six Optuna trials with three stratified folds each. Blend averages the tuned, XGBoost and CatBoost probabilities. Only the prespecified tuned LightGBM pipeline receives logistic recalibration and a final test evaluation.

### What does the threshold cost?

With each missed difficulty assigned five units and each false flag one, validation selected a **17.5%** threshold. On the holdout it flagged **2,262** applications, including 1,660 false flags, and missed 1,038 events. Total simulated cost was 6,850 units versus 8,200 for flagging nobody. Actual financial loss would require exposure, recovery and intervention data.

### Who experiences errors?

| Audit field | Group | Count | Event rate | False positive rate | False negative rate |
|---|---|---:|---:|---:|---:|
| CODE_GENDER | F | 13,517 | 7.2% | 8.0% | 64.1% |
| CODE_GENDER | M | 6,914 | 9.6% | 10.5% | 62.0% |
| age_band | 20.0 | 2,969 | 11.4% | 20.2% | 46.3% |
| age_band | 30.0 | 5,407 | 8.9% | 10.0% | 55.8% |
| age_band | 40.0 | 5,121 | 7.9% | 7.4% | 73.2% |
| age_band | 50.0 | 4,576 | 6.1% | 5.1% | 71.5% |
| age_band | 60.0 | 2,358 | 5.7% | 3.1% | 85.8% |

Age bands start at the listed decade. At this threshold, the model missed 85.8% of events among applicants in their sixties versus 46.3% among those in their twenties. The reverse pattern appears in false flags. This gap warrants subgroup calibration and error analysis before any further use. The [model card](MODEL_CARD.md) describes omissions, possible proxies, time leakage risks and interpretation limits. This project is for research only.

## Reproduce locally

Use Python 3.12 in a fresh virtual environment. Run commands at the repository root. The dashboard reads the committed aggregate report and needs no raw records.

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

### Preview the training steps

Run either command before training to list the stages in execution order. Preview mode works offline and requires only Python.

```bash
python -m src.run_v3 --dry-run
python -m src.run_v3 home.zip --from-scratch --dry-run
```

The shorter training path checks for the v2 model, split, feature arrays, schema, base Parquet file and comparison report before building new features. If any are missing, the runner lists them together. Use `--from-scratch` to rebuild the prerequisites.

For a fresh run, check the [Kaggle terms](https://www.kaggle.com/datasets/rakeshnereduapalli/home-credit-default-risk) and allow several GB of disk space. Run the following from the checkout root after installing dependencies. It obtains the pinned archive if absent and trains all versions sequentially.

```bash
python -m src.run_v3 home.zip --from-scratch
python -m pytest -q
python -m uvicorn api:app
```

If the original v2 artifacts are already present, use `python -m src.run_v3 home.zip` to train v3 alone. Change the ZIP argument to use a different local path. The [runner](src/run_v3.py) lists the individual stages. A clean run can differ slightly with the platform and LightGBM version. The dashboard and API use local aggregate reports and trusted model bundles respectively. The API picks the newest promoted bundle at startup. Inspect `GET /health` to confirm its version. Restart after training. Source records and fitted weights stay local.

### Inspect a synthetic score

Open the [API docs](http://127.0.0.1:8000/docs). Use `GET /feature-contract` for valid names, defaults and bounds. Try `POST /simulate` with a synthetic override. Other values default to training medians. Related ratios and summaries remain unchanged.

```json
{"features": {"EXT_SOURCE_2": 0.45}}
```

To verify the response, add `baseline_log_odds`, the eight signed contributions and `remaining_log_odds`. Their sum equals `raw_log_odds`. Apply the returned calibration slope and intercept to that margin, then the logistic function, to recover the probability.

Alternatively run `docker compose up --build` for the [dashboard](http://localhost:8501) and API. The API requires a locally trained artifact for scoring. CI exercises the dashboard and metrics without downloading data. For the notebooks install JupyterLab separately and select the same Python environment. To inspect tracked runs use the MLflow UI with backend URI `sqlite:///artifacts/experiments.db` in a full MLflow installation.
