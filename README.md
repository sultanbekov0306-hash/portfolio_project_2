# 🚗⚡ Classification of Battery Electric vs. Plug-in Hybrid Vehicles with Regularized Logistic Regression

> **Author:** Sultanbekov Nurkeldi  
> **Course:** SDS 307 — Modern Regression Analysis (HW2)  
> **Dataset:** Washington State Department of Licensing (DOL) — Electric Vehicle Population Data ($N = 299,308$)

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-LogisticRegression-orange.svg)](https://scikit-learn.org/)
[![Accuracy](https://img.shields.io/badge/Best%20Test%20Accuracy-89.61%25-brightgreen.svg)]()

---

## 📌 Overview & Motivation

Rapid electrification of passenger transport has created two distinct plug-in powertrain architectures:
* **Battery Electric Vehicles (BEVs):** Rely solely on grid-charged batteries ($y = 1$).
* **Plug-in Hybrid Electric Vehicles (PHEVs):** Pair a smaller battery pack with an internal combustion engine ($y = 0$).

This project applies **binary regularized logistic regression** to **299,308 active electric vehicle registrations** in Washington State to predict powertrain architecture from registration attributes. Unlike black-box classifiers, logistic regression provides standardized coefficients ($\beta_j$) and odds ratios ($\exp(\beta_j)$) that are directly interpretable in domain terms.

### 🎯 Key Highlights
* **Majority-Class Baseline:** $80.60\%$ (BEV share in cleaned data)
* **2-Feature Baseline Model (`Model Year` + `Electric Range`):** $81.28\%$ test accuracy
* **Full 36-Feature Model ($C = 1.0$):** $89.51\%$ test accuracy ($F_1 = 0.9362$, BEV Recall $= 95.47\%$)
* **Optimal Regularized Model ($C = 0.01$):** **$89.61\%$ test accuracy**, effectively controlling coefficient inflation caused by quasi-complete brand separation (e.g., pure-BEV manufacturers like Tesla and Rivian).

---

## 📊 Dataset & Preprocessing

The raw dataset (`export.csv`, downloaded Nov 18, 2026, from the U.S. Government Open Data Portal) contains **300,142 rows and 16 columns**.

### Target Construction
$$y_i = \begin{cases} 1, & \text{if Electric Vehicle Type}_i = \text{Battery Electric Vehicle (BEV)} \\ 0, & \text{if Electric Vehicle Type}_i = \text{Plug-in Hybrid Electric Vehicle (PHEV)} \end{cases}$$

### Feature Engineering & Data Cleaning
1. **Leakage & Noise Removal:** Excluded non-predictive IDs (`DOL Vehicle ID`, `VIN (1-10)`), high-cardinality codes (`City`, `Postal Code`, `2020 GEOID`), near-constant `State` ($99.74\%$ WA), `Model` (deterministic mapping), and `CAFV Eligibility` (post-hoc statutory target leakage).
2. **Geospatial Parsing:** Extracted continuous `Longitude` and `Latitude` coordinates from the WKT `Vehicle Location` string via regex.
3. **Missing Values:** Dropped 834 incomplete rows ($0.28\%$), leaving **299,308 complete records** (BEV-to-PHEV ratio of $\approx 4.15:1$).
4. **Cardinality Reduction & Encoding:** Grouped infrequent categories into `'Other'`, retaining the **top 15 `Make`**, **top 10 `County`**, and **top 6 `Electric Utility`** providers. Combined with 5 numeric features (`Model Year`, `Electric Range`, `Legislative District`, `Longitude`, `Latitude`), one-hot encoding produced **$p = 36$ model columns**.
5. **Stratified Split & Scaling:** Partitioned into **70% train / 30% test** (`random_state=42`, stratified on $y$). `StandardScaler` was fitted exclusively on `X_train` to prevent data leakage.

| Split / Stage | Total Rows | BEV ($y=1$) | PHEV ($y=0$) | BEV Share (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Dataset (`export.csv`)** | 300,142 | 241,840 | 58,302 | 80.58% |
| **Cleaned Dataset (Complete Cases)** | 299,308 | 241,231 | 58,077 | 80.60% |
| **Training Set (70% Stratified)** | 209,515 | 168,861 | 40,654 | 80.60% |
| **Test Set (30% Stratified)** | 89,793 | 72,370 | 17,423 | 80.60% |

---

## 🧠 Theoretical Framework

Binary logistic regression models the conditional probability of a BEV registration via the sigmoid link function:

$$P(y_i = 1 \mid \mathbf{x}_i) = \sigma\left(\beta_0 + \sum_{j=1}^{p} \beta_j x_{ij}\right) = \frac{1}{1 + \exp\left(-(\beta_0 + \mathbf{x}_i^\top \boldsymbol{\beta})\right)}$$

Increasing predictor $x_j$ by one unit (or $+1\text{ SD}$ for standardized numeric features) multiplies the odds $\text{Odds}(\mathbf{x}_i) = \frac{P(y_i=1 \mid \mathbf{x}_i)}{1 - P(y_i=1 \mid \mathbf{x}_i)}$ by the **Odds Ratio**:

$$\text{OR}_j = \exp(\beta_j)$$

In `scikit-learn`, $L_2$-penalized logistic regression minimizes the regularized negative log-likelihood objective:

$$\min_{\beta_0, \boldsymbol{\beta}} \; C \sum_{i=1}^{n} \Big[-y_i \log p_i - (1 - y_i) \log(1 - p_i)\Big] + \frac{1}{2}\|\boldsymbol{\beta}\|_2^2$$

where $C = 1/\lambda$ is the inverse regularization strength. Smaller $C$ applies a stronger penalty, shrinking coefficients toward zero to stabilize estimates under collinearity or quasi-complete separation.

---

## 📈 Experimental Results

### 1. Simple 2-Feature Baseline Model
Using only `Model Year` and `Electric Range`, the model achieves **$81.28\%$ test accuracy** ($n_{\text{train}} = 209,515$):

| Feature | Train Mean | Train SD | Coefficient $\beta_j$ | Odds Ratio $\exp(\beta_j)$ |
| :--- | :---: | :---: | :---: | :---: |
| **Intercept ($\beta_0$)** | — | — | $1.4850$ | $4.4150$ |
| **Model Year** | $2022.39$ | $3.10\text{ yr}$ | $+0.5392$ | $1.7146$ ($+71.5\%$ odds) |
| **Electric Range** | $36.19\text{ mi}$ | $75.48\text{ mi}$ | $+0.3914$ | $1.4791$ ($+47.9\%$ odds) |

### 2. Full 36-Feature Model ($C = 1.0$)
Expanding to all 36 standardized predictors boosts test accuracy by **$+8.23$ percentage points** to **$89.51\%$** ($80,373 / 89,793$ correct; $\text{Precision} = 0.9184$, $\text{Recall} = 0.9547$, $F_1 = 0.9362$).

#### Top 8 Standardized Predictors by $|\beta_j|$
| Term | $\beta_j$ | $\exp(\beta_j)$ | Domain Interpretation |
| :--- | :---: | :---: | :--- |
| **`Make_TESLA`** | $+4.6493$ | $104.5143$ | Strongly favors BEV (pure-BEV manufacturer) |
| **`Make_NISSAN`** | $+1.6199$ | $5.0524$ | Strongly favors BEV (Leaf / Ariya fleet) |
| **`Make_CHRYSLER`** | $-1.5325$ | $0.2160$ | Strongly favors PHEV (Pacifica Hybrid) |
| **`Make_RIVIAN`** | $+1.4607$ | $4.3088$ | Strongly favors BEV (pure-BEV manufacturer) |
| **`Make_VOLKSWAGEN`** | $+1.4384$ | $4.2139$ | Strongly favors BEV (ID.4 / e-Golf) |
| **`Model Year (+1 SD)`** | $+0.9729$ | $2.6456$ | Newer model years strongly favor BEV |
| **`Make_JEEP`** | $-0.6396$ | $0.5275$ | Favors PHEV (Wrangler / Grand Cherokee 4xe) |
| **`Make_TOYOTA`** | $-0.4825$ | $0.6172$ | Favors PHEV (Prius Prime / RAV4 Prime) |

#### Test-Set Confusion Matrix ($n_{\text{test}} = 89,793$, Threshold $= 0.5$)
| Actual \ Predicted | Predicted: PHEV ($\hat{y}=0$) | Predicted: BEV ($\hat{y}=1$) | Row Total |
| :--- | :---: | :---: | :---: |
| **Actual: PHEV ($y=0$)** | **11,284** (TN) | **6,139** (FP) | 17,423 |
| **Actual: BEV ($y=1$)** | **3,281** (FN) | **69,089** (TP) | 72,370 |
| **Column Total** | 14,565 | 75,228 | **89,793** |

#### Sample Test-Set Predictions
| Test Row | Make | Year | Range | County | Actual $y$ | $P(y=1 \mid \mathbf{x})$ | Predicted $\hat{y}$ |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **#1** | CHEVROLET | 2020 | 259 mi | Other | `1 (BEV)` | $0.7860$ | `1 (BEV)` |
| **#2** | Other | 2024 | 56 mi | King | `0 (PHEV)` | $0.7489$ | `1 (BEV)` |
| **#3** | TESLA | 2023 | 0 mi | King | `1 (BEV)` | $1.0000$ | `1 (BEV)` |
| **#4** | AUDI (`Other`) | 2023 | 23 mi | King | `0 (PHEV)` | $0.7361$ | `1 (BEV)` |
| **#5** | KIA | 2025 | 34 mi | Other | `0 (PHEV)` | $0.8060$ | `1 (BEV)` |

### 3. Regularization Strength Comparison ($C \in \{0.01, 1, 100\}$)
Because brands like Tesla and Rivian manufacture exclusively BEVs, weak regularization ($C=100$) triggers quasi-complete separation, inflating the Euclidean norm $\|\boldsymbol{\beta}\|_2$ by $81.7\%$ and doubling `Make_TESLA`'s weight. Strong regularization (**$C = 0.01$**) stabilizes weights and achieves the peak out-of-sample accuracy (**$89.61\%$**):

| $C$ | Penalty $\lambda = 1/C$ | Test Accuracy (%) | $\|\boldsymbol{\beta}\|_2$ Norm | Mean $|\beta_j|$ | Max $\beta_j$ (`Make_TESLA`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.01`** | `100.00` | **89.61%** | **3.7247** | **0.3038** | **2.8188** |
| **`1.00`** | `1.00` | 89.51% | 5.7304 | 0.4292 | 4.6493 |
| **`100.00`** | `0.01` | 89.47% | 6.7675 | 0.4867 | 5.6069 |

---

## 🔍 Conclusions, Limitations & Future Work

* **Key Takeaway:** Manufacturer identity (`Make`) provides the strongest discriminative signal between BEVs and PHEVs, while strong $L_2$ regularization ($C=0.01$) is essential to prevent coefficient divergence from pure-BEV brands.
* **Known Limitations:**
  1. **Zero-Range Recording Policy:** 197,085 newer BEVs carry `Electric Range = 0` because the DOL stopped tracking range after federal reporting changes, muting the partial effect of range in the full model.
  2. **'Other' Manufacturer Grouping:** Mixed-fleet brands grouped into `'Other'` (e.g., Audi) inherit majority-BEV priors.
* **Future Extensions:** Imputing EPA-rated ranges by model trim, testing $L_1$ (Lasso) sparsity, adding `Make × Model Year` interaction terms, and tuning classification thresholds to balance precision and recall under the $4.15:1$ class imbalance.

---

## 📚 References

1. Washington State Department of Licensing (DOL). *Electric Vehicle Population Data*. U.S. Government Open Data Portal: [catalog.data.gov](https://catalog.data.gov/dataset/electric-vehicle-population-data) (Downloaded Nov 18, 2026).
2. Pedregosa, F., et al. *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12 (2011), 2825–2830.
3. James, G., Witten, D., Hastie, T., & Tibshirani, R. *An Introduction to Statistical Learning with Applications in R*, 2nd ed., Springer, 2021 (Chapter 4).
