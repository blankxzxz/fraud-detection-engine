from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

from src.data_loader import load_and_split_data
from src.optimize import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, compute_oof_predictions
from src.pipeline import build_lgbm_pipeline


def find_fine_threshold(y_true, y_probs) -> tuple[float, float]:
    # Fine grid between 0.001 and 0.50 to capture extreme asymmetric cost ratios
    thresholds = np.concatenate([
        np.linspace(0.001, 0.05, 50),
        np.linspace(0.06, 0.50, 45),
    ])
    best_tau = 0.50
    lowest_cost = float("inf")

    for tau in thresholds:
        preds = (y_probs >= tau).astype(int)
        _, fp, fn, _ = confusion_matrix(y_true, preds).ravel()
        cost = (fn * COST_FALSE_NEGATIVE) + (fp * COST_FALSE_POSITIVE)
        if cost < lowest_cost:
            lowest_cost = cost
            best_tau = float(tau)

    return best_tau, lowest_cost


def main() -> None:
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()

    pipeline = build_lgbm_pipeline(scale_pos_weight=1.0)
    oof_probs, cv_scores = compute_oof_predictions(pipeline, X_train, y_train, n_splits=5)
    optimal_tau, oof_cost = find_fine_threshold(y_train, oof_probs)

    # Fit final production model on full X_train
    pipeline.fit(X_train, y_train)

    # Final locked-vault evaluation on X_test (run once)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= optimal_tau).astype(int)
    _, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
    test_cost = (fn * COST_FALSE_NEGATIVE) + (fp * COST_FALSE_POSITIVE)

    print(f"5-Fold CV PR-AUC : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"Optimal Threshold: {optimal_tau:.4f} (OOF Loss: ${oof_cost:,.2f})")
    print(f"\n=== Final Locked Test Set Results (X_test) ===")
    print(f"Test PR-AUC      : {average_precision_score(y_test, test_probs):.4f}")
    print(f"Test Precision   : {precision_score(y_test, test_preds, zero_division=0):.4f}")
    print(f"Test Recall      : {recall_score(y_test, test_preds):.4f}")
    print(f"TP={tp} | FN={fn} | FP={fp} | Test Loss: ${test_cost:,.2f}")

    artifact_dir = Path("models")
    artifact_dir.mkdir(exist_ok=True)
    artifact_path = artifact_dir / "fraud_detector_v1.joblib"

    artifact = {
        "model": pipeline,
        "threshold": optimal_tau,
        "feature_names": list(X_train.columns),
        "cv_pr_auc": float(cv_scores.mean()),
        "test_pr_auc": float(average_precision_score(y_test, test_probs)),
    }
    joblib.dump(artifact, artifact_path)
    print(f"\nSaved production artifact to {artifact_path}")


if __name__ == "__main__":
    main()