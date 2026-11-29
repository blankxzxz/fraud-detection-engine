import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

from src.data_loader import load_and_split_data
from src.pipeline import build_lgbm_pipeline, build_xgb_pipeline

# Asymmetric business cost matrix (in USD)
COST_FALSE_NEGATIVE = 500.0  # Missed fraud chargeback loss
COST_FALSE_POSITIVE = 5.0    # Customer friction / SMS verification cost


def compute_oof_predictions(pipeline, X_train, y_train, n_splits: int = 5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(X_train), dtype=np.float64)
    fold_pr_aucs = []

    X_np = X_train.reset_index(drop=True)
    y_np = y_train.reset_index(drop=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_np, y_np), start=1):
        model = clone(pipeline)
        model.fit(X_np.iloc[train_idx], y_np.iloc[train_idx])

        probs = model.predict_proba(X_np.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = probs

        score = average_precision_score(y_np.iloc[val_idx], probs)
        fold_pr_aucs.append(score)

    return oof_probs, np.array(fold_pr_aucs)


def find_optimal_threshold(y_true, y_probs):
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.50
    lowest_cost = float("inf")

    for tau in thresholds:
        preds = (y_probs >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        total_cost = (fn * COST_FALSE_NEGATIVE) + (fp * COST_FALSE_POSITIVE)

        if total_cost < lowest_cost:
            lowest_cost = total_cost
            best_threshold = tau

    return best_threshold, lowest_cost


def evaluate_at_threshold(label: str, y_true, y_probs, threshold: float) -> None:
    preds = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    total_cost = (fn * COST_FALSE_NEGATIVE) + (fp * COST_FALSE_POSITIVE)

    print(f"\n--- {label} (Threshold = {threshold:.2f}) ---")
    print(f"Precision : {precision_score(y_true, preds, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_true, preds):.4f}")
    print(f"F1        : {f1_score(y_true, preds):.4f}")
    print(f"TP={tp} | FN={fn} (Missed Fraud) | FP={fp} (False Alarms)")
    print(f"Total Financial Loss: ${total_cost:,.2f}")


def main() -> None:
    X_train, X_val, _, y_train, y_val, _ = load_and_split_data()

    candidates = [
        ("LightGBM (regularized)", build_lgbm_pipeline(scale_pos_weight=1.0)),
        ("XGBoost (unweighted)", build_xgb_pipeline(scale_pos_weight=1.0)),
    ]

    best_name = None
    best_pipeline = None
    best_mean_cv = -1.0
    best_tau = 0.50

    print("=== 5-Fold Stratified Cross-Validation (X_train) ===")
    for name, pipe in candidates:
        oof_probs, fold_scores = compute_oof_predictions(pipe, X_train, y_train, n_splits=5)
        mean_score = fold_scores.mean()
        std_score = fold_scores.std()
        tau, oof_cost = find_optimal_threshold(y_train, oof_probs)

        print(
            f"{name:24s} | CV PR-AUC: {mean_score:.4f} +/- {std_score:.4f} "
            f"| Optimal OOF Threshold: {tau:.2f} (OOF Loss: ${oof_cost:,.2f})"
        )

        if mean_score > best_mean_cv:
            best_mean_cv = mean_score
            best_name = name
            best_pipeline = pipe
            best_tau = tau

    print(f"\n=== Champion Verification on Holdout X_val: {best_name} ===")
    final_model = clone(best_pipeline)
    final_model.fit(X_train, y_train)
    val_probs = final_model.predict_proba(X_val)[:, 1]

    evaluate_at_threshold("Default Cutoff", y_val, val_probs, threshold=0.50)
    evaluate_at_threshold("Cost-Optimized Cutoff", y_val, val_probs, threshold=best_tau)


if __name__ == "__main__":
    main()