# Predictive Maintenance – Machine Failure Prediction

Predict whether an industrial machine will fail, and what type of failure it will be, from its sensor readings.

All the work is in one Jupyter notebook: [Predictive_maintenance.ipynb](Predictive_maintenance.ipynb). It runs the full workflow: data exploration, data cleaning, model training, comparing the models, and a discussion of what the results mean for the business.

**Contributor:** Birhane

---

## Why this matters

Unplanned machine downtime is expensive. If we can predict a failure *and its type* before it happens:

- maintenance teams can fix the right thing at the right time, instead of reacting after a breakdown;
- production planners get reliable estimates of when machines are available;
- quality teams can catch failure modes that produce defective parts, such as overstrain and heat failures.

## The data

The project uses the **AI4I 2020 Predictive Maintenance Dataset**, a synthetic dataset published by the UCI Machine Learning Repository. It has 10,000 rows and 14 columns.

| Column | Meaning |
|---|---|
| `UDI`, `Product ID` | Identifiers (not used for prediction) |
| `Type` | Product quality: L (low), M (medium) or H (high) |
| `Air temperature [K]`, `Process temperature [K]` | Temperatures |
| `Rotational speed [rpm]`, `Torque [Nm]` | Spindle speed and load |
| `Tool wear [min]` | Minutes the tool has been in use |
| `Machine failure` | **Target**: 1 = failed, 0 = no failure |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure type flags (see below) |

**Failure types:**

| Code | Failure type |
|---|---|
| TWF | Tool Wear Failure |
| HDF | Heat Dissipation Failure |
| PWF | Power Failure |
| OSF | Overstrain Failure |
| RNF | Random Failure |

Failures are rare: only **339 of the 10,000 rows (3.4%) are failures**. This imbalance drives most of the modelling choices.

> **The data file is not in the repository.** `.gitignore` excludes `*.csv`, so you have to download it yourself. Get `ai4i2020.csv` from the [UCI repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and put it in the project root, next to the notebook.

## Project structure

```
.
├── Predictive_maintenance.ipynb   # Main notebook (EDA → preprocessing → models → evaluation)
├── requirements.txt               # Python dependencies
├── ai4i2020.csv                   # Dataset (download separately – not committed)
├── assets/                        # Charts saved by the notebook (EDA, heatmaps, ROC curves…)
├── models/                        # Trained models (.joblib), created when the notebook runs – not committed
└── .gitignore
```

## Getting started

**Requirements:** Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Put ai4i2020.csv in the project root (see "The data" above)

# 4. Launch Jupyter
jupyter notebook Predictive_maintenance.ipynb
```

Run the cells from top to bottom. The notebook writes charts to `assets/` and trained models to `models/`. Create the `models/` folder before you run it (`mkdir models`): the KNN cell saves a figure into it before the code that creates the folder runs.

## What the notebook does

1. **Exploratory data analysis:** distributions, box plots, histograms, z-scores, a correlation heatmap, pair plots and a bubble chart. Every chart is saved to `assets/`.
2. **Preprocessing:**
   - Checks for missing values and duplicate rows (neither is present).
   - Detects outliers with z-scores and Isolation Forest. Outliers are *winsorized* (extreme values are clipped) instead of removed, because removing them would delete most of the real failures.
   - Encodes `Type` as ordinal (L=0, M=1, H=2) and drops the identifier columns.
   - Applies robust scaling.
   - Handles class imbalance with class weights and balanced bagging, without oversampling.
3. **Modelling:** a binary model (fail / no fail) and a multi-class model (which failure type). The notebook trains five models:
   - K-Nearest Neighbors
   - Decision Tree
   - Random Forest
   - MLP neural network
   - Bagging Classifier
4. **Evaluation:**
   - Classification reports and confusion matrices.
   - 10-fold stratified cross-validation scored with **macro F1**. Accuracy is misleading here, because a model that always predicts "no failure" is already 96.6% accurate.
   - Macro-averaged ROC curves.

## Results

These are the 10-fold cross-validation scores from the last run of the notebook (macro F1, higher is better):

| Model | Macro F1 |
|---|---|
| Random Forest | **0.857** |
| MLP | 0.852 |
| Bagging | 0.848 |
| Decision Tree | 0.794 |
| KNN | 0.743 |

The binary Random Forest (fail / no fail) finds about **72% of real failures** on the held-out test set (49 of 68), with 15 false alarms out of 1,932 normal cases.

The written conclusion in the notebook names **Bagging** as the best model (macro F1 ≈ 0.86, ROC AUC ≈ 0.988). In the latest cross-validation run, Random Forest, MLP and Bagging score within 0.01 of each other, so any of the three is a reasonable choice. Re-check this table after you re-run the notebook.

## Who uses the results

- **Data scientists and analysts:** monitor model drift and retrain the model.
- **ML engineers:** load a saved model from `models/*.joblib` with `joblib.load(...)` and connect it to a production pipeline.
- **Maintenance and industrial engineers:** check predictions against how the machines actually behave.
- **Quality managers:** link predicted failure types to defect rates.
- **Management:** track KPIs such as catch rate, false alarm rate and downtime saved.

## Limitations

- The data is **synthetic**. Real production data will be noisier.
- Some failure types are extremely rare (for example, only about 18 random failures), so scores for those classes are unstable.
- The data has no time series or maintenance history. The project **classifies failures**; it does not predict remaining useful life.

## Known issues

- From the encoding section onward, some cells use the column names `Target` and `Failure Type`, which come from a different version of this dataset (the Kaggle "Machine Predictive Maintenance Classification" file). With `ai4i2020.csv` as downloaded from UCI, those cells raise a `KeyError`. The fix is to use `Machine failure` and the `TWF`…`RNF` columns, or to use the Kaggle file throughout.
- The notebook is large (about 6.7 MB) because its outputs are saved in it. Clearing all outputs before you commit keeps the repository small.
