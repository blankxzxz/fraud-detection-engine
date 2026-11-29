from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_loader import load_and_split_data


def resolve_dataset_path() -> Path:
    project_root = Path(__file__).resolve().parents[1]
    candidates = [
        project_root / "data" / "creditcard.csv",
        project_root / "creditcard" / "creditcard.csv",
        project_root.parent / "creditcard.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"creditcard.csv not found in any of: {candidates}")


class SelectiveFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, group: str = "none"):
        self.group = group

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if self.group == "time":
            seconds_in_day = df["Time"] % 86400.0
            angle = 2.0 * np.pi * seconds_in_day / 86400.0
            df["time_sin"] = np.sin(angle)
            df["time_cos"] = np.cos(angle)
        elif self.group == "amount":
            cents = np.round(df["Amount"] - np.floor(df["Amount"]), 2)
            df["is_round_amount"] = (cents == 0.0).astype(np.float64)
        elif self.group == "pca_norm":
            top_cols = ["V14", "V17", "V12", "V10", "V4"]
            df["pca_top_l2_norm"] = np.sqrt(np.sum(np.square(df[top_cols]), axis=1))
        return df


def run_ablation():
    data_path = resolve_dataset_path()
    X_train, _, _, y_train, _, _ = load_and_split_data(str(data_path))

    lgbm_params = dict(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=15,
        min_child_samples=50,
        reg_lambda=5.0,
        subsample_for_bin=50000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for group in ["none", "time", "amount", "pca_norm"]:
        pipe = Pipeline([
            ("fe", SelectiveFeatureEngineer(group=group)),
            ("clf", LGBMClassifier(**lgbm_params)),
        ])
        fold_scores = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            pipe.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            preds = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            fold_scores.append(average_precision_score(y_train.iloc[val_idx], preds))

        print(f"group={group:10s} | 5-Fold PR-AUC: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}")


if __name__ == "__main__":
    run_ablation()