"""Fit an ensemble, report honest held-out performance, expose disagreement.

Main outputs:
  * `cv` ............ held-out R2 and Spearman -> sets the explore/exploit budget
  * `predict()` ..... ensemble mean -> the "high predicted activity" slice
  * `disagree()` .... spread across models -> the "high disagreement" slice

Note the target is log-transformed by default. 
Activity in round 1 runs 7.9-101.6 with a median of 22.5, which is
skewed enough that fitting on the raw scale spends most of the model's capacity
on a handful of high values. Set log_target=False to compare.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_models(seed: int = 0, fast: bool = False) -> dict:
    """The ensemble. Deliberately mixed: two linear, two tree-based.

    They disagree in useful ways -- linear models extrapolate smoothly and
    trees do not, so a candidate they disagree about is usually one that sits
    outside the region the data actually covers. That disagreement is the
    signal the explore slice is built on.

    `fast` returns a two-model stand-in used only inside the bootstrap loop in
    factors.py. That loop refits the whole ensemble hundreds of times, and the
    full version turns a 30-second report into a 40-minute one. It is a cost
    decision, not a modelling one: the bootstrap only needs the RANKING of
    factors to be stable, and ridge + a small forest reproduce that ranking.
    Every number the pipeline reports to you still comes from the full set.
    """
    if fast:
        return {
            "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 15))),
            "rf": RandomForestRegressor(n_estimators=80, min_samples_leaf=2,
                                        random_state=seed, n_jobs=-1),
        }
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "lasso": make_pipeline(StandardScaler(), LassoCV(max_iter=20000, random_state=seed)),
        "rf":    RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "gbm":   GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05, random_state=seed),
    }


class Ensemble:
    def __init__(self, log_target: bool = True, seed: int = 0, fast: bool = False,
                 weights: dict[str, float] | None = None):
        self.log_target = log_target
        self.seed = seed
        self.fast = fast
        self.weights = weights
        self.fitted = {}

    def _fwd(self, y):
        return np.log1p(np.asarray(y, float)) if self.log_target else np.asarray(y, float)

    def _inv(self, z):
        return np.expm1(z) if self.log_target else z

    def fit(self, X, y):
        X, z = np.asarray(X, float), self._fwd(y)
        self.fitted = {}
        for name, m in make_models(self.seed, fast=self.fast).items():
            self.fitted[name] = m.fit(X, z)
        return self

    def predict_each(self, X):
        X = np.asarray(X, float)
        return {n: self._inv(m.predict(X)) for n, m in self.fitted.items()}

    def predict(self, X):
        preds = self.predict_each(X)
        if not self.weights:
            return np.mean(list(preds.values()), axis=0)
        w = np.array([max(0.0, float(self.weights.get(k, 0.0))) for k in preds])
        w = w / w.sum() if w.sum() > 0 else np.ones(len(preds)) / len(preds)
        return np.average(list(preds.values()), axis=0, weights=w)

    def disagree(self, X):
        """Spread across models, on the modelling scale.

        Computed on the log scale when log_target is on, so that a 2x spread at
        high activity and a 2x spread at low activity count the same. On the
        raw scale this quantity is dominated by whichever candidates happen to
        be predicted large, which would make the explore slice a second copy of
        the exploit slice.
        """
        X = np.asarray(X, float)
        preds = np.vstack([m.predict(X) for m in self.fitted.values()])
        return preds.std(axis=0)


def cross_validate(X, y, n_splits=5, n_repeats=5, log_target=True, seed=0):
    """Repeated K-fold. Returns out-of-fold predictions and summary metrics.

    Spearman matters more than R2 here. R2 punishes miscalibration, but for
    choosing which oligos to order only the RANKING has to be right. 
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    oof = np.zeros((n_repeats, n))
    per_model = {k: np.zeros((n_repeats, n)) for k in make_models(seed)}

    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in kf.split(X):
            ens = Ensemble(log_target=log_target, seed=seed + r).fit(X[tr], y[tr])
            oof[r, te] = ens.predict(X[te])
            for name, p in ens.predict_each(X[te]).items():
                per_model[name][r, te] = p

    def _m(pred):
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return {"r2": 1 - ss_res / ss_tot,
                "spearman": float(spearmanr(y, pred).statistic)}

    return {
        "oof_mean": oof.mean(axis=0),
        "ensemble": _m(oof.mean(axis=0)),
        "per_model": {k: _m(v.mean(axis=0)) for k, v in per_model.items()},
        "y": y,
    }


def exploit_fraction(spearman: float, lo: float = 0.10, hi: float = 0.60) -> float:
    """How much of the batch to spend on the model's best guesses.

    The whole point of making this a function rather than a constant is that
    nobody has to re-make the judgement each round: a weak model earns a small
    exploit slice and the slice grows on its own as the model improves. 
    At Spearman 0.3 this gives 0.145; at 0.8 it gives 0.42.
    """
    s = max(0.0, min(1.0, float(spearman)))
    return float(np.clip(lo + (hi - lo) * s ** 2, lo, hi))
