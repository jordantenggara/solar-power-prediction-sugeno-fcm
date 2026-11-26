# Solar Power Prediction — Fuzzy Sugeno + FCM + Hybrid Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jordantenggara/solar-power-prediction-sugeno-fcm/blob/main/solar_fuzzy_sugeno_fcm.ipynb)

Individual project for **Komputasi Lunak** (Informatika, Universitas Diponegoro): predicting utility-scale solar PV AC power output using a **First-Order Takagi–Sugeno Fuzzy Inference System**, initialized with **Fuzzy C-Means (FCM)** and tuned via **Hybrid Learning (Ridge-LSE + Gradient Descent)** in pure NumPy.

## Dataset

- **Source:** [Solar Power Generation Data (Kaggle, Ani Kannal)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
- **License:** *Data files © Original Authors* (academic/non-commercial use; CSV files are intentionally excluded from this repository).
- **Scope:** Plant 1 (`4135001`), 34 days at 15-minute intervals (`1,724` clean daytime observations with all 22 inverters reporting). Plant 2 is excluded based on the data-quality audit in Section 2 (55% daytime partial/offline inverter slots and 9 daytime plant outages).

## Method Summary

1. **Clustering:** Fuzzy C-Means ($m = 2$, $C = 3$: *Rendah / Sedang / Tinggi*) selected on an internal temporal validation split (21d train → 6d val).
2. **Fuzzy Model:** First-Order Takagi–Sugeno with Gaussian membership functions.
3. **Parameter Estimation:** Hybrid Learning — Forward **Ridge-LSE** ($\lambda = 10^{-3}$) for linear consequents + Backward **Gradient Descent** for Gaussian premise parameters $(c, \sigma)$.

## Results (Unseen 7-Day Temporal Test Set)

| Model | $R^2$ | RMSE (kW) | MAE (kW) |
|---|---:|---:|---:|
| Baseline OLS (Linear Regression) | 0.9824 | 1,010.95 | 788.28 |
| Sugeno FCM + LSE (Consequent only) | 0.9918 | 688.20 | 484.13 |
| **Sugeno FCM + Hybrid Learning (LSE + GD)** | **0.9925** | **658.51** | **463.10** |
| Sugeno Hybrid + Night Rule (Full 24h) | 0.9961 | 488.03 | 254.36 |

## How to Run

### Option 1: Google Colab
1. Click the **Open in Colab** badge above.
2. Download the CSV files from the Kaggle link above.
3. In Cell 1, uncomment **Opsi A** (`files.upload()`) or **Opsi B** (`drive.mount()`), provide the CSVs, and click **Runtime → Run all**.

### Option 2: Local
```bash
pip install -r requirements.txt
```
Place the Kaggle CSVs inside `dataset_kaggle_solar_panel/` and run `solar_fuzzy_sugeno_fcm.ipynb`.
