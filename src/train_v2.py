from pathlib import Path
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_loader import load_and_split_data
from src.features import TransactionFeatureEngineer

FN_COST = 500.0
FP_COST = 5.0


def resolve_dataset_path() -> Path:
    project_root = Path(__file__).resolve().parents[1]
    for path in [
        project_root / "data" / "creditcard.csv",
        project_root / "creditcard" / "creditcard.csv",
        project_root.parent / "creditcard.csv",
    ]:
        if path.exists():
            return path
    raise FileNotFoundError("creditcard.csv not found")


def build_v2_pipeline() -> Pipeline:
    best_lgbm_params = dict(
        n_estimators=590,
        learning_rate=0.06422702336164672,
        max_depth=5,
        num_leaves=12,
        min_child_samples=41,
        subsample=0.8950145144992058,
        subsample_freq=1,
        colsample_bytree=0.6006437315970945,
        reg_alpha=0.10845198454890519,
        reg_lambda=7.004746357905298,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([
        ("fe", TransactionFeatureEngineer()),
        ("clf", LGBMClassifier(**best_lgbm_params)),
    ])


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_tau = 0.5
    min_loss = float("inf")
    for tau in np.linspace(0.005, 0.50, 100):
        preds = (probs >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        loss = (fn * FN_COST) + (fp * FP_COST)
        if loss < min_loss:
            min_loss = loss
            best_tau = float(tau)
    return round(best_tau, 4), float(min_loss)


def train_and_promote_v2():
    X_train, X_val, _, y_train, y_val, _ = load_and_split_data(str(resolve_dataset_path()))

    # 1. Generate 5-Fold OOF predictions to calibrate threshold without leakage
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(X_train), dtype=np.float64)
    cv_scores = []

    for tr_idx, va_idx in skf.split(X_train, y_train):
        pipe = build_v2_pipeline()
        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        preds = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = preds
        cv_scores.append(average_precision_score(y_train.iloc[va_idx], preds))

    cv_pr_auc = float(np.mean(cv_scores))
    optimal_tau, oof_loss = find_optimal_threshold(y_train.to_numpy(), oof_probs)

    # 2. Fit final v2 pipeline on 100% of X_train
    final_pipeline = build_v2_pipeline()
    final_pipeline.fit(X_train, y_train)

    # 3. Benchmark on X_val (keeping X_test sealed for final release audit)
    val_probs = final_pipeline.predict_proba(X_val)[:, 1]
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    val_preds = (val_probs >= optimal_tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, val_preds).ravel()
    val_loss = (fn * FN_COST) + (fp * FP_COST)

    print(f"v2 5-Fold CV PR-AUC   : {cv_pr_auc:.4f} +/- {np.std(cv_scores):.4f}")
    print(f"v2 Calibrated Tau     : {optimal_tau} (OOF Loss: ${oof_loss:,.2f})")
    print(f"v2 Validation PR-AUC  : {val_pr_auc:.4f}")
    print(f"v2 Validation Matrix  : TP={tp}, FP={fp}, FN={fn}, TN={tn} | Val Loss: ${val_loss:,.2f}")

    # 4. Serialize v2 artifact
    models_dir = Path(__file__).resolve().parents[1] / "models"
    models_dir.mkdir(exist_ok=True)
    artifact_path = models_dir / "fraud_detector_v2.joblib"

    joblib.dump(
        {
            "model": final_pipeline,
            "threshold": optimal_tau,
            "feature_names": list(X_train.columns),
            "cv_pr_auc": cv_pr_auc,
            "val_pr_auc": val_pr_auc,
            "version": "2.0.0",
        },
        artifact_path,
    )
    print(f"Saved artifact        : {artifact_path}")


if __name__ == "__main__":
    train_and_promote_v2()