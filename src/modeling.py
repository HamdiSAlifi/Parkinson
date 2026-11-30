"""Definisi 7 model dan tuning dengan GroupKFold."""
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


def model_definitions(seed=42) -> dict:
    return {
        "linear": (LinearRegression(), {}),
        "ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "lasso": (Lasso(max_iter=20000), {"model__alpha": [0.01, 0.1, 1]}),
        "svr": (SVR(), {"model__C": [1, 10]}),
        "random_forest": (
            RandomForestRegressor(n_estimators=100, random_state=seed),
            {"model__max_depth": [4, 8], "model__min_samples_leaf": [5, 20]},
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=seed),
            {"model__n_estimators": [100, 200], "model__max_depth": [2, 3]},
        ),
        "xgboost": (
            XGBRegressor(random_state=seed, n_jobs=1, learning_rate=0.03),
            {"model__n_estimators": [100, 300], "model__max_depth": [2, 4]},
        ),
    }


def tune(estimator, grid, X, y, groups, n_splits=5) -> GridSearchCV:
    # Scaler di dalam pipeline: di-fit ulang per fold, tanpa leakage.
    pipe = Pipeline([("scaler", RobustScaler()), ("model", estimator)])
    search = GridSearchCV(
        pipe, grid, cv=GroupKFold(n_splits), scoring="neg_mean_absolute_error", n_jobs=-1
    )
    return search.fit(X, y, groups=groups)
