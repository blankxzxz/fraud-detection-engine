from pathlib import Path
import joblib
from sklearn.metrics import average_precision_score, confusion_matrix
from src.data_loader import load_and_split_data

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


def run_final_test_audit():
    project_root = Path(__file__).resolve().parents[1]
    artifact = joblib.load(project_root / "models" / "fraud_detector_v2.joblib")
    model = artifact["model"]
    tau = artifact["threshold"]
    feature_names = artifact["feature_names"]

    _, _, X_test, _, _, y_test = load_and_split_data(str(resolve_dataset_path()))
    X_test_aligned = X_test[feature_names]

    test_probs = model.predict_proba(X_test_aligned)[:, 1]
    test_pr_auc = average_precision_score(y_test, test_probs)

    preds = (test_probs >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    total_loss = (fn * FN_COST) + (fp * FP_COST)
    baseline_loss = (tp + fn) * FN_COST

    print(f"v1 Test PR-AUC       : 0.8315")
    print(f"v2 Test PR-AUC       : {test_pr_auc:.4f}")
    print(f"v2 Test Matrix       : TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"Unprotected Loss     : ${baseline_loss:,.2f}")
    print(f"v2 Expected Loss     : ${total_loss:,.2f} (Savings: ${baseline_loss - total_loss:,.2f})")


if __name__ == "__main__":
    run_final_test_audit()