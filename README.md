# Solar Power Prediction — Fuzzy Sugeno + FCM + Hybrid Learning

Individual project for **Komputasi Lunak** (Informatika, Universitas Diponegoro): predicting utility-scale solar PV AC power output using a **First-Order Takagi–Sugeno Fuzzy Inference System**, initialized with **Fuzzy C-Means (FCM)** and tuned via **Hybrid Learning (Ridge-LSE + Gradient Descent)** in pure NumPy.

## Repository Contents

- `solar_fuzzy_sugeno_fcm.ipynb` — Complete executed notebook (EDA Plant 1 vs. Plant 2, FCM clustering, Sugeno Hybrid Learning, evaluation plots, and interactive user-input prediction).
- `sugeno_fcm_plant1.npz` — Exported trained model parameters (`C = 3`, Plant 1) ready for inference/GUI integration.
- `requirements.txt` — Python dependencies.

## Dataset

- **Source:** [Solar Power Generation Data (Kaggle, Ani Kannal)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
- **License:** *Data files © Original Authors* (academic/non-commercial use; CSV files are intentionally excluded from this repository).
- **Scope:** Plant 1 (`4135001`), 34 days at 15-minute intervals (`1,724` clean daytime observations with all 22 inverters reporting). Plant 2 is excluded based on the data-quality audit in Section 2 (55% daytime partial/offline inverter slots and 9 daytime plant outages).

## Method Summary

1. **Clustering:** Fuzzy C-Means ($m = 2$, $C = 3$: *Rendah / Sedang / Tinggi*) selected on an internal temporal validation split (21d train → 6d val).
2. **Fuzzy Model:** First-Order Takagi–Sugeno with Gaussian membership functions.
3. **Parameter Estimation:** Hybrid Learning — Forward **Ridge-LSE** ($\lambda = 10^{-3}$) for linear consequents + Backward **Gradient Descent** for Gaussian premise parameters $(c, \sigma)$.

## Results

### 1. Fuzzy C-Means Clustering (`C = 3`, 27-Day Train+Val, `n = 1,356`)
Converged in **48 iterations** (`J_m = 42.3783`, `FPC = 0.6648`, `Xie-Beni = 0.1743`):

| Cluster | Irradiation | Module Temp (°C) | Ambient Temp (°C) | Dominant Members | Mean Membership |
|---|---:|---:|---:|---:|---:|
| Cluster 1 (Rendah) | 0.118 | 25.94 | 24.14 | 434 | 0.8247 |
| Cluster 2 (Sedang) | 0.421 | 41.09 | 28.49 | 480 | 0.6842 |
| Cluster 3 (Tinggi) | 0.780 | 53.28 | 30.35 | 442 | 0.7979 |

### 2. Prediction Performance (Unseen 7-Day Temporal Test Set)

| Model | $R^2$ | RMSE (kW) | MAE (kW) |
|---|---:|---:|---:|
| Baseline OLS (Linear Regression) | 0.9824 | 1,010.95 | 788.28 |
| Sugeno FCM + LSE (Consequent only) | 0.9918 | 688.20 | 484.13 |
| **Sugeno FCM + Hybrid Learning (LSE + GD)** | **0.9925** | **658.51** | **463.10** |
| Sugeno Hybrid + Night Rule (Full 24h) | 0.9961 | 488.03 | 254.36 |

- Compared to the linear OLS baseline on daytime test data, **Sugeno FCM + Hybrid Learning** reduces **RMSE by 34.9%** and **MAE by 41.3%**, while lowering training RMSE from `870.20 kW` (FCM + LSE) to `835.93 kW`.

## How to Run

### Option 1: Google Colab
1. Open `solar_fuzzy_sugeno_fcm.ipynb` in Google Colab (via GitHub import or file upload).
2. Download the CSV files from the Kaggle link above.
3. Click **Runtime → Run all** — Cell 1 will automatically prompt you to upload the CSV files.

### Option 2: Local
```bash
pip install -r requirements.txt
```
Place the Kaggle CSVs inside `dataset_kaggle_solar_panel/` and run `solar_fuzzy_sugeno_fcm.ipynb`.
