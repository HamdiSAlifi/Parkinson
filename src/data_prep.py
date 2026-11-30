"""Load, split, scale, dan feature selection."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "parkinsons_updrs.data"
GROUP = "subject#"
TARGETS = ["motor_UPDRS", "total_UPDRS"]
REDUNDANT = ["Jitter:DDP", "Shimmer:DDA"]  # ~3x RAP dan ~3x APQ3


def load_data(path=RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def feature_names(df: pd.DataFrame) -> list:
    drop = {GROUP, *TARGETS, *REDUNDANT}
    return [c for c in df.columns if c not in drop]


def group_split(df, test_size=0.2, seed=42):
    """Split per subject supaya tidak ada subject di train dan test sekaligus."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[GROUP]))
    return df.iloc[train_idx], df.iloc[test_idx]


def fit_scaler(X) -> RobustScaler:
    return RobustScaler().fit(X)


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance Inflation Factor = diagonal invers matriks korelasi."""
    inv = np.linalg.pinv(X.corr().to_numpy())
    return pd.Series(np.diag(inv), index=X.columns).sort_values(ascending=False)
