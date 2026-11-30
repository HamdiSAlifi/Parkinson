"""Metrik dan prediction interval."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict


def metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def interval_halfwidth(model, X, y, groups, coverage=0.9) -> float:
    """Perkiraan lebar interval dari residual out-of-fold (per subject)."""
    oof = cross_val_predict(clone(model), X, y, groups=groups, cv=GroupKFold(5))
    return float(np.quantile(np.abs(y - oof), coverage))
