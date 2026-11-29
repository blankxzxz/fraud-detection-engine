from pathlib import Path
import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data_loader import load_and_split_data
from src.features import TransactionFeatureEngineer

optuna.logging.set_verbosity(optuna.logging.WARNING)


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


def get_oof_predictions(model_fn, X, y, skf):
    oof = np.zeros(len(X), dtype=np.float64)
    fold_scores = []
    for tr_idx, va_idx in skf.split(X, y):
        model = model_fn()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        preds = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = preds
        fold_scores.append(average_precision_score(y.iloc[va_idx], preds))
    return oof, float(np.mean(fold_scores)), float(np.std(fold_scores))


def run_v2_optimization(n_trials: int = 25):
    X_train, _, _, y_train, _, _ = load_and_split_data(str(resolve_dataset_path()))
    fe = TransactionFeatureEngineer()
    X_tr_fe = fe.fit_transform(X_train)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def lgbm_objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 600),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            num_leaves=trial.suggest_int("num_leaves", 7, 31),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 100),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.9),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        _, mean_score, _ = get_oof_predictions(lambda: LGBMClassifier(**params), X_tr_fe, y_train, skf)
        return mean_score

    print(f"Running Optuna ({n_trials} trials) for LightGBM...")
    lgbm_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    lgbm_study.optimize(lgbm_objective, n_trials=n_trials)

    best_lgbm_params = {
        **lgbm_study.best_params,
        "subsample_freq": 1,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    oof_lgbm, lgbm_mean, lgbm_std = get_oof_predictions(
        lambda: LGBMClassifier(**best_lgbm_params), X_tr_fe, y_train, skf
    )

    def xgb_objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 600),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 6),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.9),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        )
        _, mean_score, _ = get_oof_predictions(lambda: XGBClassifier(**params), X_tr_fe, y_train, skf)
        return mean_score

    print(f"Running Optuna ({n_trials} trials) for XGBoost...")
    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    xgb_study.optimize(xgb_objective, n_trials=n_trials)

    best_xgb_params = {
        **xgb_study.best_params,
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": -1,
    }
    oof_xgb, xgb_mean, xgb_std = get_oof_predictions(
        lambda: XGBClassifier(**best_xgb_params), X_tr_fe, y_train, skf
    )

    print("\n--- v2 5-Fold CV Benchmark ---")
    print(f"v1 Baseline LGBM   : 0.8584 +/- 0.0499")
    print(f"v2 Tuned LGBM      : {lgbm_mean:.4f} +/- {lgbm_std:.4f}")
    print(f"v2 Tuned XGBoost   : {xgb_mean:.4f} +/- {xgb_std:.4f}")

    for w_lgbm in [0.3, 0.5, 0.7]:
        blend = w_lgbm * oof_lgbm + (1.0 - w_lgbm) * oof_xgb
        blend_scores = [
            average_precision_score(y_train.iloc[va_idx], blend[va_idx])
            for _, va_idx in skf.split(X_tr_fe, y_train)
        ]
        print(f"Blend ({w_lgbm:.1f} LGBM / {1-w_lgbm:.1f} XGB): {np.mean(blend_scores):.4f} +/- {np.std(blend_scores):.4f}")

    print("\nBest LGBM Params:", best_lgbm_params)
    print("Best XGB Params :", best_xgb_params)


if __name__ == "__main__":
    run_v2_optimization(n_trials=25)