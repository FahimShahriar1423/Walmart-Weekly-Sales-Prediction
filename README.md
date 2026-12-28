# Walmart Weekly Sales Prediction

Predict store-level `Weekly_Sales` using an **L2-regularized Linear Regression** model built from scratch, trained via **Mini-Batch Gradient Descent**, and tuned with **Greedy Hill-Climbing Optimization**.

---

## 1. Dataset & Stratified Split
- **Dataset:** `Walmart_Sales.csv` (6,435 records across 45 stores, covering 143 weeks from Feb 5, 2010 to Oct 26, 2012; 0 missing or duplicate rows).
- **Per-Store Split:** 100 Train / 21 Validation / 22 Test weeks per store (**4,500 / 945 / 990** total), randomly shuffled with `seed = 42` and verified disjoint.
- **Feature Engineering:** `StandardScaler` fit on training data only for numeric features and target; one-hot encoding (`drop_first=True`) on `Store` and `Month` (**61 total features**: 44 Store + 11 Month + 6 Numeric).

---

## 2. Model & Optimization Formulation
- **Linear Model:**
  `y_hat = w^T x + b`
- **Regularized MSE Loss (L2 / Ridge):**
  `J(w, b) = (1/m) * Σ(y_hat_i - y_i)^2 + λ * ||w||^2`
- **Mini-Batch Gradient Descent Update:**
  - `∂J/∂w = (2/|B|) * (X^B)^T * e + 2λw`
  - `∂J/∂b = (2/|B|) * Σ e_i`
  - `w ← w - α * (∂J/∂w)`, `b ← b - α * (∂J/∂b)`
- **Hill-Climbing Search:** 6 neighbors per iteration (`α × {0.5, 2}`, `λ × {0.5, 2}`, `batch × {0.5, 2}`) with early stopping (`patience = 3`, relative tolerance `1e-4`).

---

## 3. Experimental Results

### A. Hyperparameter Optimization
Hill climbing ran for **11 iterations** (66 candidate models) before early stopping triggered, reducing standardized validation MSE by **11.63%**.

| Parameter | Baseline | Optimised |
| :--- | :---: | :---: |
| **Learning Rate (α)** | 0.01 | **0.04** |
| **Regularisation (λ)** | 1 × 10⁻³ | **1.95 × 10⁻⁶** |
| **Batch Size** | 32 | **32** |
| **Validation MSE (Std)** | 0.07500 | **0.06628** |

### B. Test-Set Performance (990 Samples)
| Metric | Baseline | Optimised | Improvement |
| :--- | :---: | :---: | :---: |
| **MAE** | 89,847 | **86,374** | -3.87% |
| **MSE** | 2.414 × 10¹⁰ | **2.121 × 10¹⁰** | -12.17% |
| **RMSE** | 155,384 | **145,620** | -6.28% |
| **R² Score** | 0.9246 | **0.9337** | +0.99% |
| **MAE / Mean Sales** | 8.57% | **8.24%** | - |

- **MAPE:** `9.30%`
- **Accuracy Thresholds:** `68.9%` of predictions are within 10% of actual sales, and `41.9%` are within 5%.

### C. Generalization Across Splits (Optimised Model)
| Split | R² Score | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| **Training** | 0.9356 | 88,318 | 143,178 |
| **Validation** | 0.9336 | 84,427 | 145,236 |
| **Test** | 0.9337 | 86,374 | 145,620 |

> The training, validation, and test R² scores are nearly identical, confirming strong generalization with **no overfitting**.

---

## 4. Key Insights & Error Analysis
- **Feature Importance (Grouped Permutation):** `Store` identity is by far the strongest predictor (MSE increase: **2.1033**), followed by `CPI` (0.1964), `Month` (0.0336), and `Unemployment` (0.0231). `Fuel_Price` is practically irrelevant (0.0001).
- **Holiday & Seasonal Bottleneck:** The model performs very well in normal months (e.g., June MAPE: **5.1%**, August MAPE: **5.2%**), but struggles during the pre-Christmas peak (December MAPE: **30.6%**, November MAPE: **16.4%**). Removing Nov–Dec increases test R² from **0.9337 to 0.9699**.
- **Store Size Disparity:** Large stores have low relative error (MAPE **4.5%–8.1%**), while smaller stores show higher relative error (MAPE **14.2%–26.3%**) due to additive seasonal/holiday offsets.
- **Residual Distribution:** Errors are heavy-tailed (excess kurtosis **34.3**, skewness **3.27**), driven mainly by extreme December outliers.

---

## 5. How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/FahimShahriar1423/Walmart-Weekly-Sales-Prediction.git](https://github.com/FahimShahriar1423/Walmart-Weekly-Sales-Prediction.git)
   ```
2. Open `Walmart_Sales_Prediction.ipynb` in Jupyter Notebook, VS Code, or Google Colab.
3. Ensure `Walmart_Sales.csv` is in the same directory and run all cells.
