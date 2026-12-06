"""Feature engineering.

Every feature is created inside a sklearn transformer so that any statistic
(e.g. a group mean) is learnt from the TRAINING split only and then applied to
validation/test - no information leaks from the evaluation data.

Engineered features (10):
  1. prev_contacted     - flag: client was reached in an earlier campaign (pdays != 999)
  2. prev_success       - flag: earlier campaign outcome was a success
  3. contact_intensity  - calls this campaign / (previous contacts + 1)
  4. n_unknown          - how many profile fields are 'unknown' (data-quality / engagement signal)
  5. has_any_loan       - housing OR personal loan
  6. age_group          - life-stage bins (student / young / mid / senior / retired)
  7. quarter            - time-based: calendar quarter of the contact month
  8. campaign_vs_job    - aggregated: calls relative to the train-set mean for the client's job
  9. euribor_x_employed - economic interaction: euribor3m * nr_employed / 1000
 10. conf_price_ratio   - consumer confidence / consumer price index
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MONTH_TO_Q = {"jan": 1, "feb": 1, "mar": 1, "apr": 2, "may": 2, "jun": 2,
              "jul": 3, "aug": 3, "sep": 3, "oct": 4, "nov": 4, "dec": 4}
PROFILE_COLS = ["job", "marital", "education", "default", "housing", "loan"]

ENGINEERED_NUMERIC = ["prev_contacted", "prev_success", "contact_intensity",
                      "n_unknown", "has_any_loan", "quarter", "campaign_vs_job",
                      "euribor_x_employed", "conf_price_ratio"]
ENGINEERED_CATEGORICAL = ["age_group"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, enabled=True):
        self.enabled = enabled

    def fit(self, X, y=None):
        # aggregated statistic learnt on train only
        self.job_campaign_mean_ = X.groupby("job")["campaign"].mean()
        self.global_campaign_mean_ = X["campaign"].mean()
        return self

    def transform(self, X):
        X = X.copy()
        if not self.enabled:
            return X
        X["prev_contacted"] = X["pdays"].notna().astype(int)
        X["prev_success"] = (X["poutcome"] == "success").astype(int)
        X["contact_intensity"] = X["campaign"] / (X["previous"] + 1)
        X["n_unknown"] = (X[PROFILE_COLS] == "unknown").sum(axis=1)
        X["has_any_loan"] = ((X["housing"] == "yes") | (X["loan"] == "yes")).astype(int)
        X["age_group"] = pd.cut(X["age"], bins=[0, 24, 34, 49, 59, 120],
                                labels=["<25", "25-34", "35-49", "50-59", "60+"]
                                ).astype(str)
        X["quarter"] = X["month"].map(MONTH_TO_Q).astype(int)
        job_mean = X["job"].map(self.job_campaign_mean_).fillna(self.global_campaign_mean_)
        X["campaign_vs_job"] = X["campaign"] / job_mean
        X["euribor_x_employed"] = X["euribor3m"] * X["nr_employed"] / 1000
        X["conf_price_ratio"] = X["cons_conf_idx"] / X["cons_price_idx"]
        return X
