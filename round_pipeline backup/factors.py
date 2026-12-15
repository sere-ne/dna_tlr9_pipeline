"""The factor report: importance, confidence, coverage -> fix / sweep / randomize.

This is the step that replaces doing the analysis by hand. Everything here is
computed per FACTOR (a knob the designer can turn), not per column.

  importance  group permutation importance. Shuffle every column belonging to
              one factor together, see how much held-out Spearman drops.
              Grouping matters: a one-hot'd factor permuted column by column
              produces impossible rows (two levels at once, or none), which
              reads as a huge drop and inflates categoricals.

  confidence  stability selection. Refit on B bootstrap resamples; confidence
              is the fraction of resamples where the factor lands in the top-k
              by importance. This is what tells a weak-model round apart from
              a real finding, so it gates `fix` and nothing else does.

  coverage    how much of the factor's range the data actually spans. For
              categoricals, observed levels against expected levels and the
              size of the smallest cell; for numerics, occupied histogram bins.

A factor with zero variance gets importance ~0,
because a constant column cannot predict anything. Zero variance
means UNTESTED, which routes to sweep, never to randomize.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from .models import Ensemble

FIX, SWEEP, RANDOMIZE, PINNED = "fix", "sweep", "randomize", "pinned"


@dataclass
class FactorRow:
    factor: str
    importance: float
    confidence: float
    coverage: float
    n_levels: int
    min_cell: int
    constant: bool
    decision: str
    best_value: object
    note: str

    def as_dict(self):
        return asdict(self)


def _score(model, X, y):
    p = model.predict(X)
    if np.std(p) < 1e-12:
        return 0.0
    return float(spearmanr(y, p).statistic)


def group_permutation_importance(X, y, factor_of_col, n_repeats=10,
                                 log_target=True, seed=0, n_splits=5, fast=False):
    """Held-out group permutation importance, averaged over CV folds."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    factors = sorted(set(factor_of_col))
    cols = {f: [j for j, g in enumerate(factor_of_col) if g == f] for f in factors}
    drops = {f: [] for f in factors}

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        ens = Ensemble(log_target=log_target, seed=seed, fast=fast).fit(X[tr], y[tr])
        base = _score(ens, X[te], y[te])
        for f in factors:
            idx = cols[f]
            for _ in range(n_repeats):
                Xp = X[te].copy()
                perm = rng.permutation(len(te))
                Xp[:, idx] = Xp[perm][:, idx]   # move the whole group together
                drops[f].append(base - _score(ens, Xp, y[te]))

    return {f: float(np.mean(v)) for f, v in drops.items()}


def stability(X, y, factor_of_col, n_boot=60, top_k=5, log_target=True, seed=0):
    """Fraction of bootstrap resamples where each factor ranks in the top-k."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    factors = sorted(set(factor_of_col))
    hits = {f: 0 for f in factors}
    n = len(y)
    done = 0

    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 5:
            continue
        done += 1
        imp = group_permutation_importance(
            X[idx], y[idx], factor_of_col, n_repeats=2,
            log_target=log_target, seed=seed + b, n_splits=3, fast=True)
        for f in sorted(imp, key=imp.get, reverse=True)[:top_k]:
            hits[f] += 1

    return {f: hits[f] / max(1, done) for f in factors}


def null_importance_threshold(X, y, factor_of_col, n_shuffles=20, pct=95,
                              log_target=True, seed=0):
    """Importance a factor reaches by chance, from shuffled activity.

    Shuffle the activity column so no factor can carry real signal, recompute every factor's
    importance, and take a high percentile of the whole null distribution.
    A factor beats this threshold only if it does better than the best thing
    chance produced on data of this size and shape.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    null_max = []
    for i in range(n_shuffles):
        ys = rng.permutation(y)
        imp = group_permutation_importance(X, ys, factor_of_col, n_repeats=5,
                                           log_target=log_target, seed=seed + i,
                                           n_splits=5, fast=False)
        if imp:
            null_max.append(max(imp.values()))
    if not null_max:
        return 0.0
    a = np.sort(null_max)
    thr = float(np.percentile(a, pct))
    print(f"null importance: {len(a)} shuffles, min={a[0]:.3f} "
          f"median={np.median(a):.3f} max={a[-1]:.3f}  ->  p{pct} threshold={thr:.4f}")
    return thr


def coverage(raw_values: dict, expected_levels: dict | None = None, n_bins=5):
    """How much of each factor's range round 1 actually explored.

    expected_levels says how many levels a categorical factor COULD take if
    the designer were free -- e.g. base_plus3 has 4 possible bases.
    """
    expected_levels = expected_levels or {}
    out = {}
    for f, vals in raw_values.items():
        arr = list(vals)
        if arr and isinstance(arr[0], (list, tuple, np.ndarray)):
            continue
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in arr)
        uniq = sorted(set(arr), key=str)
        counts = {u: arr.count(u) for u in uniq}
        min_cell = min(counts.values()) if counts else 0

        if len(uniq) <= 1:
            score = 0.0
        elif numeric and len(uniq) > n_bins:
            hist, _ = np.histogram(np.asarray(arr, float), bins=n_bins)
            score = float(np.count_nonzero(hist) / n_bins)
        else:
            exp = expected_levels.get(f, len(uniq))
            score = float(len(uniq) / max(1, exp))

        out[f] = {"coverage": min(1.0, score), "n_levels": len(uniq),
                  "min_cell": int(min_cell), "constant": len(uniq) <= 1}
    return out


def best_value(raw_values, y, factor, min_cell=8, rel=0.75):
    """Best value(s) for a factor, scored on the 75th percentile.

    A level is kept when its q75 is at least `rel` x the leading level's q75 (e.g. 75%).
    `weights` are proportional to q75. 
    """
    vals, y = list(raw_values[factor]), np.asarray(y, float)
    if vals and isinstance(vals[0], (list, tuple, np.ndarray)):
        return None
    uniq = sorted(set(vals), key=str)
    if not uniq:
        return None
    if len(uniq) == 1:
        return {"levels": [uniq[0]], "weights": {str(uniq[0]): 1.0}, "q75": {}}

    # continuous
    if len(uniq) > 8 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                             for v in vals):
        r = spearmanr(np.asarray(vals, float), y).statistic
        return ((">=", float(np.quantile(vals, 0.75))) if r > 0
                else ("<=", float(np.quantile(vals, 0.25))))

    q75 = {}
    for u in uniq:
        idx = [i for i, v in enumerate(vals) if v == u]
        if len(idx) >= min_cell:
            q75[u] = float(np.quantile(y[idx], 0.75))
    if not q75:
        return None

    top = max(q75.values())
    keep = sorted([u for u, v in q75.items() if v >= rel * top],
                  key=lambda u: -q75[u])
    if not keep:                                   # only reachable if top <= 0
        keep = [max(q75, key=q75.get)]
    tot = sum(max(q75[u], 1e-9) for u in keep)
    return {"levels": keep,
            "weights": {str(u): max(q75[u], 1e-9) / tot for u in keep},
            "q75": {str(u): round(q75[u], 2) for u in keep}}


def _pinned_value(raw_values, f):
    """The single value a pinned factor holds in the training data."""
    vals = {str(v) for v in raw_values.get(f, ())}
    if len(vals) == 1:
        return vals.pop()
    print(f"WARNING: {f} is pinned_by_design but takes {len(vals)} values in "
          f"the training data ({sorted(vals)}); leaving it randomized.")
    return None

def build_report(seqs, y, X, factor_of_col, raw_values,
                 expected_levels=None, log_target=True, seed=0,
                 imp_threshold=None, conf_threshold=0.60, cov_threshold=0.60,
                 n_boot=60, frozen_by_hand=(), always_sweep=(), pinned_by_design=(), keep_all_levels=()):
    """The factor report, with a decision per factor.

    frozen_by_hand / always_sweep / pinned_by_design come from the rules file --
    the one place a human overrides the automatic call.

    pinned_by_design: The zero-variance guard routes any constant factor to SWEEP, on the
    grounds that it is untested rather than unimportant. Listing a factor here
    says "constant, and we know why".

    imp_threshold=None calibrates the cutoff against shuffled activity instead
    of using a hand-set number.
    """
    imp = group_permutation_importance(X, y, factor_of_col, log_target=log_target, seed=seed)
    conf = stability(X, y, factor_of_col, n_boot=n_boot, log_target=log_target, seed=seed)
    cov = coverage(raw_values, expected_levels)

    if imp_threshold is None:
        imp_threshold = null_importance_threshold(X, y, factor_of_col,
                                                  log_target=log_target, seed=seed)

    rows = []
    for f in sorted(imp, key=imp.get, reverse=True):
        if f not in cov:
            # multi-column numeric factor (k-mer counts): no scalar levels, so
            # coverage and best_value do not apply, and it is not a designer knob
            rows.append(FactorRow(
                factor=f, importance=round(imp[f], 4),
                confidence=round(conf[f], 3), coverage=1.0, n_levels=0,
                min_cell=0, constant=False, decision=RANDOMIZE,
                best_value=None, note="model input, not a designer knob"))
            continue
        c = cov[f]
        note = ""

        if f in pinned_by_design:
            decision, note = PINNED, "constant on purpose; settled, do not sweep"
        elif f in always_sweep:
            decision, note = SWEEP, "forced by rules file"
        elif f in frozen_by_hand:
            decision, note = FIX, "frozen by rules file"
        elif c["constant"]:
            # the guard. never let this fall through to randomize.
            decision, note = SWEEP, "zero variance: untested, not unimportant"
        elif imp[f] < imp_threshold:
            decision, note = RANDOMIZE, "no detectable effect; vary it so it averages out"
        elif conf[f] >= conf_threshold and c["coverage"] >= cov_threshold:
            decision, note = FIX, "strong, stable, well covered"
        else:
            why = []
            if conf[f] < conf_threshold:
                why.append("unstable across resamples")
            if c["coverage"] < cov_threshold:
                why.append("range barely explored")
            decision, note = SWEEP, "; ".join(why)

        rows.append(FactorRow(
            factor=f, importance=round(imp[f], 4), confidence=round(conf[f], 3),
            coverage=round(c["coverage"], 3), n_levels=c["n_levels"],
            min_cell=c["min_cell"], constant=c["constant"], decision=decision,
            best_value=(best_value(raw_values, y, f,
                                rel=0.0 if f in keep_all_levels else 0.75)
                    if decision == FIX
                    else _pinned_value(raw_values, f) if decision == PINNED
                    else None),
            note=note))
    return rows


def _fmt_best(v) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        return "|".join(str(x) for x in v.get("levels", ()))
    if isinstance(v, (tuple, list)) and len(v) == 2 and v[0] in (">=", "<="):
        return f"{v[0]}{float(v[1]):.2f}"
    return str(v)


def format_report(rows) -> str:
    w = max(len(r.factor) for r in rows) + 2
    bw = max([len(_fmt_best(r.best_value)) for r in rows] + [4]) + 2
    head = (f"{'factor':<{w}}{'imp':>8}{'conf':>7}{'cov':>7}{'lvls':>6}"
            f"  {'decision':<10}{'best':<{bw}}note")
    out = [head, "-" * (len(head) + 20)]
    for r in rows:
        out.append(f"{r.factor:<{w}}{r.importance:>8.3f}{r.confidence:>7.2f}"
                   f"{r.coverage:>7.2f}{r.n_levels:>6}  {r.decision:<10}"
                   f"{_fmt_best(r.best_value):<{bw}}{r.note}")
    return "\n".join(out)
