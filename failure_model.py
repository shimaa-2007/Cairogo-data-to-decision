"""failure_model.py - the model: categorical encoding + gradient boosted trees (HGB)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from feature_builder import CATEGORY_INPUTS, MODEL_INPUTS, NUMBER_INPUTS

SEED = 42
# Plateau of a small grid on 5 packs (time-ordered validation): 150-600 iterations, 8-31 leaves and
# learning rates 0.02-0.05 all gave the same Recall@15 within +-0.003. No early stopping, so the
# model uses 100% of the rows and training is fully deterministic.
HGB_PARAMS = dict(
    max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
    early_stopping=False, random_state=SEED,
)


def make_estimator() -> Pipeline:
    """Unseen categories and missing values both become NaN, which HGB routes natively."""
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan
    )
    columns = ColumnTransformer(
        [("categories", encoder, CATEGORY_INPUTS), ("numbers", "passthrough", NUMBER_INPUTS)]
    )
    is_categorical = [True] * len(CATEGORY_INPUTS) + [False] * len(NUMBER_INPUTS)
    clf = HistGradientBoostingClassifier(categorical_features=is_categorical, **HGB_PARAMS)
    return Pipeline([("columns", columns), ("clf", clf)])


def fit(features: pd.DataFrame, y, sample_weight=None) -> Pipeline:
    model = make_estimator()
    model.fit(features[MODEL_INPUTS], np.asarray(y), clf__sample_weight=sample_weight)
    return model


def predict_proba(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """P(request fails), always finite and inside [0, 1]."""
    p = model.predict_proba(features[MODEL_INPUTS])[:, 1]
    return np.clip(np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
