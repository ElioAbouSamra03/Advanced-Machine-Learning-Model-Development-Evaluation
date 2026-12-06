"""Data quality checks, cleaning, splitting and the sklearn preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import LEAKAGE_COLS, SEED, TARGET, TEST_SIZE, VAL_SIZE


# ------------------------------------------------------------------ quality
def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, true NaNs, 'unknown' placeholders, sentinel
    values and number of distinct values."""
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "nan": int(s.isna().sum()),
            "unknown": int((s.astype(str) == "unknown").sum()) if not pd.api.types.is_numeric_dtype(s) else 0,
            "sentinel_999": int((s == 999).sum()) if c == "pdays" else 0,
            "n_unique": int(s.nunique()),
        })
    out = pd.DataFrame(rows).set_index("column")
    out["missing_pct"] = ((out["nan"] + out["unknown"] + out["sentinel_999"])
                          / len(df) * 100).round(2)
    return out


def iqr_outliers(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Count values outside the 1.5*IQR fences for each numeric column."""
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({"column": c, "lower_fence": lo, "upper_fence": hi,
                     "n_outliers": n, "pct": round(n / len(df) * 100, 2),
                     "min": df[c].min(), "max": df[c].max()})
    return pd.DataFrame(rows).set_index("column")


# ------------------------------------------------------------------ cleaning
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row/column-level cleaning that does not learn anything from the data
    (so it is safe to apply before splitting).

    1. Drop exact duplicate rows (same client record twice adds no information
       and would leak between train and test).
    2. Drop `duration` (target leakage - only known after the call).
    3. Turn the `pdays = 999` sentinel ("never contacted") into NaN so it is not
       treated as "999 days ago"; the fact itself is kept as a flag in
       feature engineering.
    4. `default = "yes"` appears in only 3 rows - merge it into "unknown" so
       the encoder does not create a near-empty column.
    """
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])
    df["pdays"] = df["pdays"].replace(999, np.nan)
    df["default"] = df["default"].replace("yes", "unknown")
    return df


def split(df: pd.DataFrame):
    """Stratified 70/15/15 train/validation/test split."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, stratify=y_tmp, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


# ------------------------------------------------------------------ outliers
class OutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorise heavy-tailed columns at a percentile learnt on TRAIN only.

    `campaign` (calls in this campaign) runs up to 56 with a long tail; capping
    at the 99th percentile keeps the signal ("called many times") while stopping
    a handful of extreme values from dominating linear models.
    """

    def __init__(self, cols=("campaign", "previous"), upper_q=0.99):
        self.cols = cols
        self.upper_q = upper_q

    def fit(self, X, y=None):
        self.caps_ = {c: X[c].quantile(self.upper_q) for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c, cap in self.caps_.items():
            X[c] = X[c].clip(upper=cap)
        return X


# ------------------------------------------------------------------ encoding / scaling
def make_column_transformer(numeric_cols, categorical_cols, scale=True):
    """Impute + scale numeric features; one-hot encode categoricals.

    * Numeric NaNs (only `pdays` after cleaning) -> median imputation. The
      'never contacted' information is already captured by an explicit flag.
    * 'unknown' in categoricals is kept as its own level: it is informative
      (e.g. clients with unknown default status subscribe far less), and
      imputing a guessed value would invent data for up to 20% of rows.
    * StandardScaler is needed for Logistic Regression (regularisation and
      gradient optimisation are scale-sensitive); tree models are scale-invariant
      so scale=False is used for them.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols),
    ], verbose_feature_names_out=False)
