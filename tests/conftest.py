"""Synthetic data for the tests: machine sensor readings and failures."""

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

FEATURES = ["temperature", "vibration", "load"]


def make_machines(n=2000, machines=40, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    X["timestamp"] = pd.date_range("2026-01-01", periods=n, freq="h")
    X["machine_id"] = [f"m{i}" for i in rng.integers(machines, size=n)]
    y = pd.Series((X.temperature + X.vibration + rng.normal(size=n) > 1.5).astype(int))
    return X, y


@pytest.fixture
def machines():
    X, y = make_machines()
    model = XGBClassifier(n_estimators=20, max_depth=3).fit(X[FEATURES], y)
    return model, X, y
