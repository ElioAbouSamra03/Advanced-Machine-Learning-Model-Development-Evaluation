"""Model definitions, full pipelines and hyperparameter tuning."""
import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CATEGORICAL, NUMERIC, SEED
from .features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, FeatureEngineer
from .preprocessing import OutlierCapper, make_column_transformer


def build_pipeline(model, scale=False, engineered=True):
    """raw dataframe -> outlier capping -> feature engineering -> encode/scale -> model.

    Wrapping everything in one Pipeline guarantees every learnt step (caps,
    group means, medians, scaler, encoder) is fitted on training data only,
    including inside each cross-validation fold.
    """
    num = NUMERIC + (ENGINEERED_NUMERIC if engineered else [])
    cat = CATEGORICAL + (ENGINEERED_CATEGORICAL if engineered else [])
    return Pipeline([
        ("cap", OutlierCapper()),
        ("fe", FeatureEngineer(enabled=engineered)),
        ("prep", make_column_transformer(num, cat, scale=scale)),
        ("model", model),
    ])


def baseline_models():
    """Simple, interpretable reference models."""
    return {
        # L2-regularised logistic regression; C=1.0 default strength,
        # lbfgs solver, enough iterations to converge on scaled data.
        "Logistic Regression": build_pipeline(
            LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
            scale=True),
        # Depth-limited tree (max_depth=5, min_samples_leaf=50) - pruning acts as regularisation.
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=SEED)),
    }


def advanced_models():
    """Ensemble models with sensible default configurations (before tuning)."""
    return {
        "Random Forest": build_pipeline(RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features="sqrt",
            n_jobs=-1, random_state=SEED)),
        "XGBoost": build_pipeline(XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6, subsample=1.0,
            eval_metric="aucpr", n_jobs=-1, random_state=SEED)),
        "LightGBM": build_pipeline(LGBMClassifier(
            n_estimators=300, learning_rate=0.1, num_leaves=31,
            random_state=SEED, n_jobs=-1, verbose=-1)),
    }


# ------------------------------------------------------------------ tuning
def tune_lightgbm(X_train, y_train, n_trials=40, cv_folds=5, timeout=None):
    """Bayesian optimisation (Optuna TPE sampler) of LightGBM.

    Objective = mean PR-AUC (average precision) over stratified 5-fold CV on the
    training split. PR-AUC is chosen over accuracy/ROC-AUC because only ~11%
    of clients subscribe - it focuses on how well the positive class is ranked.
    Regularisation knobs searched: L1/L2 penalties (reg_alpha / reg_lambda),
    min_child_samples, row/column subsampling and tree size.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 150, 900, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 8, 96),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 5.0),
        )
        pipe = build_pipeline(LGBMClassifier(random_state=SEED, n_jobs=-1,
                                             verbose=-1, **params))
        return cross_val_score(pipe, X_train, y_train, cv=cv,
                               scoring="average_precision", n_jobs=1).mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    best = build_pipeline(LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1,
                                         subsample_freq=1, **study.best_params))
    return study, best


def cv_score(pipe, X, y, cv_folds=5):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    s = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=1)
    return float(np.mean(s)), float(np.std(s))
