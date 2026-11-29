import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Minimalist, zero-overhead domain feature extractor."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        cents = np.round(df["Amount"] - np.floor(df["Amount"]), 2)
        df["is_round_amount"] = (cents == 0.0).astype(np.float64)
        return df