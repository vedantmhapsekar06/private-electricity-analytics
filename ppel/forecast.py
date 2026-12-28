"""Day-ahead forecast of the area's hourly demand.

The model only ever sees the RELEASED totals (raw, central DP or local DP). Anything computed
from a DP release stays DP (post-processing), so training costs no extra privacy.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAGS = [1, 2, 7, 14, 21, 28]
FIRST = 28


def features(totals, days):
    """(days-28, 24, features). Row d uses only days before d."""
    past = np.stack([totals[FIRST - l:len(totals) - l] for l in LAGS], -1)
    week = np.stack([totals[FIRST - l:len(totals) - l] for l in range(1, 8)], -1)
    base = [past, week.mean(-1, keepdims=True), past[..., 2:].mean(-1, keepdims=True)]
    level = np.repeat(week.mean(1)[:, None, :], 24, 1)                # each of the last 7 daily means
    dow = np.eye(7)[pd.DatetimeIndex(days).dayofweek[FIRST:]]
    return np.concatenate(base + [level, np.repeat(dow[:, None], 24, 1)], -1)


def fit_predict(released, days, test_from):
    """One ridge model per hour of day, trained on released totals before `test_from`."""
    x, y = features(released, days), released[FIRST:]
    test = np.asarray(days[FIRST:] >= pd.Timestamp(test_from))
    out = np.empty((test.sum(), 24))
    for h in range(24):
        m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 5, 13)))
        out[:, h] = m.fit(x[~test, h], y[~test, h]).predict(x[test, h])
    return out


def last_week(released, days, test_from):
    """Baseline: same hour, one week earlier."""
    test = np.asarray(days >= pd.Timestamp(test_from))
    return released[np.flatnonzero(test) - 7]


def wape(true, pred):
    """Total absolute error as a share of total demand."""
    return float(np.abs(true - pred).sum() / true.sum())
