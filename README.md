@'
# Real-Time Credit Card Fraud Detection Engine (`v2.0.0`)

Stateless, cost-calibrated fraud scoring microservice built with **LightGBM**, **scikit-learn**, **SHAP**, and **FastAPI** for extreme class imbalance (`0.172%` positive incidence).

> **Project Status:** Core ML pipeline, cost-calibrated inference API, and integration test suite (`v2.0.0`) are complete and verified. Docker multi-stage packaging and drift monitoring (`v2.1.0`) are actively in progress.

---

## Architecture & Engineering Decisions

1. **Zero-Leakage Partitioning & Pipeline Encapsulation**
   - Stratified 70/15/15 train/validation/test split with `X_test` isolated until final release audit.
   - Stateless intra-transaction feature engineering (`TransactionFeatureEngineer`) encapsulated inside `sklearn.pipeline.Pipeline` to eliminate train-serving skew.
2. **Regularized Second-Order Boosting (`v2`)**
   - Tuned L2 leaf regularization (`reg_lambda=7.0`) and leaf support (`min_child_samples=41`) to prevent Hessian denominator collapse ($\sum h_i + \lambda$) under `0.172%` positive incidence.
3. **Bayes Cost-Asymmetric Routing**
   - Decoupled probability ranking (`PR-AUC`) from operational action using an asymmetric cost matrix (`$500` False Negative chargeback vs. `$5` False Positive OTP friction):
     - `p < 0.005` $\rightarrow$ `APPROVE`
     - `0.005 <= p < 0.50` $\rightarrow$ `CHALLENGE_OTP`
     - `p >= 0.50` $\rightarrow$ `BLOCK`
4. **Latency-Bounded SHAP Explainability**
   - `shap.TreeExplainer` is pinned in memory at startup; `APPROVE` traffic (~99.7%) bypasses tree traversal while `CHALLENGE_OTP` and `BLOCK` return the top-3 positive log-odds drivers ($\phi_i > 0$).

---

## Verified Holdout Benchmarks (`X_test`, $n = 42,722$)

| Model | Features | 5-Fold CV PR-AUC | Holdout PR-AUC | Expected Test Loss | Net Savings vs. Unprotected (`$37,000`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v1` Regularized LGBM | 30 raw | `0.8584 ± 0.0499` | `0.8315` | — | — |
| **`v2` Optuna LGBM + Domain FE** | **31 (`+is_round_amount`)** | **`0.8608 ± 0.0520`** | **`0.8407`** | **`$5,645.00`** | **`$31,355.00` (`84.7%`)** |

*Test Confusion Matrix (`v2` at $\tau = 0.005$):* `TP=64`, `FP=129`, `FN=10`, `TN=42,519` (`86.5%` recall at `0.30%` false-positive challenge rate).

---

## Verification & Roadmap

```bash
pytest -v
uvicorn src.app:app --host 0.0.0.0 --port 8000
