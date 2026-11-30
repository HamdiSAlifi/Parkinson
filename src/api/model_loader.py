"""Load model (pipeline), scaler, dan nama fitur."""
from functools import lru_cache
from pathlib import Path

import joblib

MODELS = Path(__file__).resolve().parents[2] / "models"


@lru_cache
def load_artifacts() -> dict:
    # Hanya load file .pkl buatan sendiri; pickle bisa menjalankan kode.
    return {
        "features": joblib.load(MODELS / "feature_names.pkl"),
        "motor_UPDRS": joblib.load(MODELS / "xgboost_motor_updrs.pkl"),
        "total_UPDRS": joblib.load(MODELS / "xgboost_total_updrs.pkl"),
    }
