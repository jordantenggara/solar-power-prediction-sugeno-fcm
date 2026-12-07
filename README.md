# Solar Power Prediction — Fuzzy Sugeno + FCM + Hybrid Learning

Predicts utility-scale solar PV AC power output (`AC_POWER`, in kW) from weather sensor measurements (**irradiation**, **module temperature**, and **ambient temperature**) using a **First-Order Takagi–Sugeno Fuzzy Inference System**, initialized with **Fuzzy C-Means (FCM)** clustering and tuned via **Hybrid Learning (Ridge-LSE + Gradient Descent)** in pure NumPy.

Built as an individual project for **Komputasi Lunak** (Department of Informatics, Universitas Diponegoro) and accompanied by an interactive **Streamlit** telemetry dashboard.

---

## Key Highlights

- **Pure-NumPy Core:** `fuzzy_c_means` and `SugenoHybridFIS` are implemented from scratch in NumPy without external fuzzy toolboxes (`scikit-fuzzy` / `anfis`), mapping 1-to-1 to the underlying mathematical formulations.
- **Data Quality Audit:** Compares Plant 1 vs. Plant 2 telemetry before modeling—excluding Plant 2 due to 55.0% daytime partial/offline inverter slots and 9 daytime plant outages.
- **Leak-Free Temporal Evaluation:** Chronological split across 34 days (**21 days Train** → **6 days Validation** for selecting $C$ → **7 days Holdout Test**), with Min-Max scaling fitted strictly on training data.
- **Physical Rule + Interpretability:** Handles nighttime (`IRRADIATION <= 0 -> 0 kW`) deterministically, learns real PV physics (*thermal derating* and peak inverter saturation), and exposes transparent `IF–THEN` rules.
- **Interactive Streamlit Dashboard:** Real-time inference UI displaying user inputs, FCM cluster memberships, Gaussian membership curves (FCM vs. Hybrid), rule-by-rule Sugeno firing strengths, and operational power tiers.

---

## Repository Structure

```text
.
├── app.py                        # Interactive Streamlit + Plotly dashboard
├── .streamlit/config.toml        # Dark telemetry UI theme configuration
├── docs/
│   └── Laporan_Proyek_Individu_Jordan_Tenggara_24060124120044.pdf  # Final project report (PDF)
├── solar_fuzzy_sugeno_fcm.ipynb  # Full executed notebook (EDA, training, evaluation, plots)
├── sugeno_fcm_plant1.npz         # Exported trained model parameters (C = 3, Plant 1)
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

> **Full Report:** [Laporan_Proyek_Individu_Jordan_Tenggara_24060124120044.pdf](docs/Laporan_Proyek_Individu_Jordan_Tenggara_24060124120044.pdf)

---

## Dataset & Preprocessing

- **Source:** [Solar Power Generation Data (Kaggle, Ani Kannal)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
- **License:** *Data files © Original Authors* (for academic/non-commercial use; raw CSVs are excluded from this repository).
- **Coverage:** Two solar plants in India over 34 days (May 15 – June 17, 2020) at 15-minute intervals, with inverter-level generation and plant-level weather sensors.

### Data Quality Audit (Plant 1 vs. Plant 2)

| Plant | Merged Slots | Night (`IRR=0`) | Complete 22 Inv. | Daytime `<22` Active (`IRR>0.1`) | Daytime Outages | Daytime `Corr(IRR, AC)` |
|---|---:|---:|---:|---:|---:|---:|
| **Plant 1 (`4135001`)** | 3,157 | 44.4% | 96.8% | **2.3%** | **0** | **0.9925** |
| Plant 2 (`4136001`) | 3,259 | 42.9% | 72.3% | 55.0% | 9 | 0.8428 |

### Preprocessing Pipeline (Plant 1)
1. **Timestamp Standardization:** Parses `Plant_1_Generation_Data.csv` (`%d-%m-%Y %H:%M`) and `Plant_1_Weather_Sensor_Data.csv` (`%Y-%m-%d %H:%M:%S`), then inner-joins on `DATE_TIME`.
2. **Target Aggregation:** Sums `AC_POWER` across all 22 inverters per timestamp (avoiding Plant 1's 10× `DC_POWER` scaling anomaly).
3. **Clean Daytime Filtering:** Keeps daytime observations (`IRRADIATION > 0`) with all 22 inverters reporting (`n = 1,724`). Nighttime (`IRRADIATION <= 0`) is handled deterministically as `0.00 kW`.
4. **Temporal Split & Scaling:**
   - Cluster selection: **Train (21 days, `n = 1,043`)** → **Val (6 days, `n = 313`)**
   - Final evaluation: **Train+Val (27 days, `n = 1,356`)** → **Holdout Test (7 days, `n = 368`)**
   - Min-Max normalization `[0, 1]` fitted only on the training split.

---

## Methodology

1. **Fuzzy C-Means Clustering (`m = 2.0`):** Swept $C \in \{2..6\}$ on the validation split and selected **$C = 3$** (*Rendah*, *Sedang*, *Tinggi*) as the best parsimony point. Weighted cluster standard deviations ($\sigma_{\min} = 0.15$) initialize the Gaussian membership functions.
2. **First-Order Takagi–Sugeno FIS:** Uses 3 Gaussian-premise `IF–THEN` rules with algebraic product T-norm, normalized firing strengths $\bar{w}_k$, linear consequents $f_k(x) = p_{k1}\tilde{x}_1 + p_{k2}\tilde{x}_2 + p_{k3}\tilde{x}_3 + b_k$, and weighted-average defuzzification $\hat{y} = \sum \bar{w}_k f_k(x)$.
3. **Hybrid Parameter Estimation (`120 epochs`, `lr = 0.04`):**
   - **Forward Pass (Ridge-LSE, $\lambda = 10^{-3}$):** Solves the 12 linear consequent parameters analytically while stabilizing against high weather-sensor multicollinearity (`corr(IRR, T_mod) = 0.9313`).
   - **Backward Pass (Gradient Descent):** Updates the 18 Gaussian premise parameters ($c, \sigma$) using analytical MSE gradients with adaptive step sizing and physical domain bounds ($c \in [0, 1]$, $\sigma \in [0.15, 3.0]$).

---

## Results

### 1. Fuzzy C-Means Clustering (`C = 3`, 27-Day Train+Val, `n = 1,356`)
Converged in **48 iterations** (`J_m = 42.3783`, `FPC = 0.6648`, `Xie–Beni = 0.1743`):

| Cluster | Irradiation | Module Temp (°C) | Ambient Temp (°C) | Dominant Members | Mean Membership |
|---|---:|---:|---:|---:|---:|
| Cluster 1 (Rendah) | 0.118 | 25.94 | 24.14 | 434 | 0.8247 |
| Cluster 2 (Sedang) | 0.421 | 41.09 | 28.49 | 480 | 0.6842 |
| Cluster 3 (Tinggi) | 0.780 | 53.28 | 30.35 | 442 | 0.7979 |

### 2. Holdout Test Performance & Ablation (Unseen 7-Day Test Set)

| Model Configuration | Test Scope | $R^2$ ↑ | RMSE (kW) ↓ | MAE (kW) ↓ | ΔRMSE vs. OLS |
|---|---|---:|---:|---:|---:|
| 1. Baseline OLS (Linear Regression) | Daytime (`n = 368`) | 0.9824 | 1,010.95 | 788.28 | — |
| 2. Sugeno FCM + Ridge-LSE (Consequent only) | Daytime (`n = 368`) | 0.9918 | 688.20 | 484.13 | −31.9% |
| **3. Sugeno FCM + Hybrid Learning (LSE + GD)** | **Daytime (`n = 368`)** | **0.9925** | **658.51** | **463.10** | **−34.9%** |
| 3b. Sugeno Hybrid + Night Rule (`IRR <= 0 -> 0`) | Full 24h (7 days) | 0.9961 | 488.03 | 254.36 | — |

- Training RMSE improves from `870.20 kW` (FCM + LSE) to `835.93 kW` (Hybrid Learning).
- Compared to OLS on daytime test data, **Sugeno FCM + Hybrid Learning** reduces **RMSE by 34.9%** and **MAE by 41.3%**, while capturing *thermal derating* (`p_Tmod = -7,266.8 kW` in `R2`) and peak inverter saturation (`p_IRR` flattening in `R3`).

---

## Interactive Dashboard (`app.py`)

The Streamlit app loads `sugeno_fcm_plant1.npz` directly (no retraining needed) and provides:
1. **Weather Inputs & Presets:** Sliders for `IRRADIATION`, `MODULE_TEMPERATURE`, and `AMBIENT_TEMPERATURE` with out-of-range warnings and 4 quick presets (*Malam*, *Pagi Berawan*, *Siang Normal*, *Puncak Cerah*).
2. **Final Decision KPIs:** Predicted `AC_POWER` (`kW` and `MW`), peak capacity utilization bar, operational tier badge (*Tidak Aktif / Malam*, *Rendah*, *Sedang*, *Tinggi*), and dominant rule/cluster.
3. **FCM Clustering View:** Live membership bar chart ($u_1, u_2, u_3$), cluster-center table, and 2D Irradiation vs. Module Temperature map with $\pm 1\sigma$ ellipses.
4. **Gaussian Membership Functions:** Interactive Plotly curves for all 3 inputs with live vertical markers and optional dashed FCM initialization overlay.
5. **Sugeno Inference Breakdown:** Rule-by-rule table ($\mu$, $w_k$, $\bar{w}_k$, $f_k$, $\bar{w}_k f_k$), weighted contribution bar chart, live defuzzification equation, and expandable `IF–THEN` rule base.

---

## How to Replicate

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/jordantenggara/solar-power-prediction-sugeno-fcm.git
cd solar-power-prediction-sugeno-fcm
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard (Uses Pre-Trained `sugeno_fcm_plant1.npz`)
```bash
python -m streamlit run app.py
```

### 3. Re-Run Training & Experiments from Scratch (Optional)
- **Google Colab:** Upload `solar_fuzzy_sugeno_fcm.ipynb` to Colab and click **Runtime → Run all** — Cell 1 will automatically prompt you to upload the 4 CSV files downloaded from Kaggle.
- **Local:** Place the 4 Kaggle CSV files inside `dataset_kaggle_solar_panel/` and run all cells in `solar_fuzzy_sugeno_fcm.ipynb`. This reproduces all tables, plots, and regenerates `sugeno_fcm_plant1.npz`.

---

## References

- Benmouiza, K., & Cheknane, A. (2019). Clustered ANFIS network using fuzzy c-means, subtractive clustering, and grid partitioning for hourly solar radiation forecasting. *Theoretical and Applied Climatology*, *137*(1–2), 31–43. https://doi.org/10.1007/s00704-018-2576-4
- Bezdek, J. C., Ehrlich, R., & Full, W. (1984). FCM: The fuzzy c-means clustering algorithm. *Computers & Geosciences*, *10*(2–3), 191–203. https://doi.org/10.1016/0098-3004(84)90020-7
- Jang, J.-S. R. (1993). ANFIS: Adaptive-network-based fuzzy inference system. *IEEE Transactions on Systems, Man, and Cybernetics*, *23*(3), 665–685. https://doi.org/10.1109/21.256541
- Kannal, A. (2020). *Solar power generation data* [Data set]. Kaggle. https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
- Mellit, A., & Kalogirou, S. A. (2008). Artificial intelligence techniques for photovoltaic applications: A review. *Progress in Energy and Combustion Science*, *34*(5), 574–632. https://doi.org/10.1016/j.pecs.2008.01.001
- Skoplaki, E., & Palyvos, J. A. (2009). On the temperature dependence of photovoltaic module electrical performance: A review of efficiency/power correlations. *Solar Energy*, *83*(5), 614–624. https://doi.org/10.1016/j.solener.2008.10.008
- Takagi, T., & Sugeno, M. (1985). Fuzzy identification of systems and its applications to modeling and control. *IEEE Transactions on Systems, Man, and Cybernetics*, *SMC-15*(1), 116–132. https://doi.org/10.1109/TSMC.1985.6313399
- Xie, X. L., & Beni, G. (1991). A validity measure for fuzzy clustering. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *13*(8), 841–847. https://doi.org/10.1109/34.85677
