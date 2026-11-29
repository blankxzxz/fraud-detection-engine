from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_loader import load_and_split_data
from src.pipeline import (
    build_lgbm_pipeline,
    build_logistic_pipeline,
    build_xgb_pipeline,
)


def evaluate_model(name: str, model, X_val, y_val) -> None:
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    print(f"\n--- {name} ---")
    print(f"Accuracy  : {accuracy_score(y_val, y_pred):.4f}")
    print(f"Precision : {precision_score(y_val, y_pred, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_val, y_pred):.4f}")
    print(f"F1        : {f1_score(y_val, y_pred):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_val, y_prob):.4f}")
    print(f"PR-AUC    : {average_precision_score(y_val, y_prob):.4f}")


def main() -> None:
    X_train, X_val, _, y_train, y_val, _ = load_and_split_data()

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    imbalance_ratio = neg_count / pos_count

    models = [
        ("Dummy Classifier", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", build_logistic_pipeline()),
        ("LightGBM (unweighted)", build_lgbm_pipeline(scale_pos_weight=1.0)),
        (
            f"LightGBM (weighted={imbalance_ratio:.0f})",
            build_lgbm_pipeline(scale_pos_weight=imbalance_ratio),
        ),
        ("XGBoost (unweighted)", build_xgb_pipeline(scale_pos_weight=1.0)),
        (
            f"XGBoost (weighted={imbalance_ratio:.0f})",
            build_xgb_pipeline(scale_pos_weight=imbalance_ratio),
        ),
    ]

    for name, model in models:
        model.fit(X_train, y_train)
        evaluate_model(name, model, X_val, y_val)


if __name__ == "__main__":
    main()