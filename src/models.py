"""Baselines and trained pipelines. All preprocessing is fitted inside .fit()."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, r2_score,
                             root_mean_squared_error)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

from data import CATEGORICAL, FEATURES, HISTORY


class HourlyMean:
    """Training mean for each (hour, working day) pair."""

    def fit(self, X, y):
        self.table = y.groupby([X["hr"], X["workingday"]]).mean()
        return self

    def predict(self, X):
        keys = list(zip(X["hr"], X["workingday"]))
        return self.table.reindex(keys).to_numpy()


class LastWeek:
    """Same hour one week earlier; training median if that hour is absent."""

    def fit(self, X, y):
        self.fallback = y.median()
        return self

    def predict(self, X):
        return X["lag_7d"].fillna(self.fallback).to_numpy()


def _dense_inputs(features):
    """One-hot categories, log history, then standardise. For Ridge and MLP."""
    cats = [f for f in features if f in CATEGORICAL]
    history = [f for f in features if f in HISTORY]
    other = [f for f in features if f not in cats + history]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("history", make_pipeline(SimpleImputer(strategy="median"),
                                  FunctionTransformer(np.log1p),
                                  StandardScaler()), history),
        ("num", StandardScaler(), other),
    ])


def _tree_inputs(features):
    cats = [f for f in features if f in CATEGORICAL]
    other = [f for f in features if f not in cats]
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=np.nan), cats),
        ("num", "passthrough", other),
    ])


def _log_target(model, standardise=False):
    if not standardise:
        return TransformedTargetRegressor(model, func=np.log1p,
                                          inverse_func=np.expm1)
    scaler = make_pipeline(FunctionTransformer(np.log1p, np.expm1),
                           StandardScaler())
    return TransformedTargetRegressor(model, transformer=scaler)


def ridge(features=FEATURES, alpha=1.0, seed=0):
    return _log_target(make_pipeline(_dense_inputs(features), Ridge(alpha=alpha)))


def boosting(features=FEATURES, log_target=True, max_leaf_nodes=31, seed=0):
    model = make_pipeline(
        _tree_inputs(features),
        HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=20, early_stopping=False, random_state=seed))
    return _log_target(model) if log_target else model


def mlp(features=FEATURES, alpha=1e-2, log_target=True, seed=0):
    model = make_pipeline(
        _dense_inputs(features),
        MLPRegressor(hidden_layer_sizes=(128, 64), alpha=alpha, batch_size=128,
                     learning_rate_init=1e-3, max_iter=40, tol=0,
                     n_iter_no_change=1000, random_state=seed))
    if log_target:
        return _log_target(model, standardise=True)
    return TransformedTargetRegressor(model, transformer=StandardScaler())


BUILDERS = {"Ridge": ridge, "Boosting": boosting, "MLP": mlp}


def fit_predict(model, train, valid, features=FEATURES):
    model.fit(train[features], train["cnt"])
    # Rental counts cannot be negative.
    return np.clip(model.predict(valid[features]), 0, None)


def scores(y, pred):
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred)}
