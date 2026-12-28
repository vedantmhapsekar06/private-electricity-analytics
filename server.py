"""Demo server:  python server.py  ->  http://127.0.0.1:8000

It plays every role (homes, utility, attacker) on public data, so it holds the raw readings.
Each response labels what would leave a home in a real deployment and what would not.
"""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from ppel import anomaly as A, attacks as K, compress, data, forecast as F, privacy as P

TEST_FROM = data.TEST_FROM
X, IDS, DAYS = data.load_homes()
HOME1, HOME1_DAYS = data.load_home1()
TRUE = X.sum(1)
RESULTS = {p.stem: json.loads(p.read_text()) for p in (data.ROOT / "reports").glob("*.json")}
app = FastAPI(title="Private electricity analytics")
Eps = Query(2.0, ge=0.1, le=16)
lst = lambda a, d=3: np.round(np.asarray(a, float), d).tolist()


def day_index(date, days=DAYS, first=TEST_FROM):
    hit = np.flatnonzero(days == pd.Timestamp(date)) if _is_date(date) else []
    if not len(hit) or days[hit[0]] < pd.Timestamp(first):
        raise HTTPException(404, "No data for that date")
    return int(hit[0])


def _is_date(s):
    try:
        return bool(pd.Timestamp(s))
    except ValueError:
        return False


def home_index(home):
    if not 0 <= home < X.shape[1]:
        raise HTTPException(404, "No such home")
    return home


@lru_cache(64)
def released(method, eps):
    """One fixed noisy release per setting. Redrawing noise would spend the privacy budget again."""
    r = np.random.default_rng(42)
    if method == "raw":
        return TRUE
    return P.dp_totals(X, eps, r) if method == "masked" else P.ldp_totals(X, eps, r)


@lru_cache(64)
def predictions(method, eps):
    return F.fit_predict(released(method, eps), DAYS, TEST_FROM)


@app.get("/api/meta")
def meta():
    test = DAYS[DAYS >= TEST_FROM]
    ok = ~np.isnan(HOME1["power"]).any(1)
    return {"homes": X.shape[1], "days": len(DAYS), "first": str(test[0].date()), "last": str(test[-1].date()),
            "home1_days": [str(d.date()) for d in HOME1_DAYS[ok & (HOME1_DAYS.year == 2010)]],
            "busy_day": "2010-02-03", "quiet_day": "2010-08-08", "kinds": A.KINDS, "results": RESULTS}


@app.get("/api/reveal")
def reveal(date: str):
    i = day_index(date, HOME1_DAYS, "2006-12-17")
    ten = lambda a: np.nanmean(a[i].reshape(-1, 10), 1)
    if np.isnan(HOME1["power"][i]).any():
        raise HTTPException(404, "That day has missing readings")
    runs = {k: (np.nan_to_num(HOME1[k][i]).reshape(-1, 10).mean(1) > t).astype(int).tolist()    # Wh per minute
            for k, t in (("kitchen", 2), ("laundry", 2.5), ("heater_ac", 4))}
    return {"power": lst(ten(HOME1["power"])), "runs": runs, "kwh": float(HOME1["power"][i].sum() / 60)}


@app.get("/api/share")
def share(date: str, home: int = 0, eps: float = Eps):
    i, h = day_index(date), home_index(home)
    up, _ = P.masked_uploads(X[i], eps, seed=i)
    rep = P.ldp_reports(X[i], eps, np.random.default_rng(i))
    server_ldp = (rep.sum(0) + X.shape[1]) * P.HOUR_CAP / 2
    return {"raw": lst(X[i, h]), "masked": up[h].tolist(), "local": lst((rep[h] + 1) * P.HOUR_CAP / 2, 2),
            "local_sent": (rep[h] != 0).tolist(), "total": lst(TRUE[i], 1),
            "total_masked": lst(P.unmask_total(up), 1), "total_local": lst(server_ldp, 1),
            "sigma": P.gaussian_sigma(eps, P.DAY_NORM),
            "member_accuracy": K.membership_advantage(P.clip_day(X[i, h]), P.gaussian_sigma(eps, P.DAY_NORM), np.random.default_rng(0))}


@app.get("/api/forecast")
def forecast(date: str, method: str = Query("masked", pattern="^(masked|local)$"), eps: float = Eps):
    i = day_index(date)
    j = i - int(np.flatnonzero(DAYS >= TEST_FROM)[0])
    t = TRUE[DAYS >= TEST_FROM]
    a, b = predictions("raw", 0), predictions(method, eps)
    return {"actual": lst(TRUE[i], 1), "raw": lst(a[j], 1), "private": lst(b[j], 1),
            "year_error_raw": F.wape(t, a), "year_error_private": F.wape(t, b),
            "day_error_raw": F.wape(t[j], a[j]), "day_error_private": F.wape(t[j], b[j])}


@app.get("/api/unusual")
def unusual(date: str, home: int = 0, kind: int = Query(-1, ge=-1, le=3), eps: float = Eps):
    i, h = day_index(date), home_index(home)
    x = X[i - A.WINDOW:i + 1, h:h + 1].copy()
    if kind >= 0:
        x[-1, 0] = A.add_event(x[-1, 0], A.KINDS[kind], X[DAYS < data.VAL_FROM, h].mean(), np.random.default_rng(i + h))
    past, score, limit = x[:-1, 0], float(A.scores(x)[-1, 0]), RESULTS["anomaly"]["threshold"]
    flag = int(score > limit)
    sent = int(P.randomized_response(np.array([flag]), eps, np.random.default_rng([i, h, kind + 1]))[0])
    return {"day": lst(x[-1, 0]), "usual": lst(np.median(past, 0)), "low": lst(np.quantile(past, .1, 0)),
            "high": lst(np.quantile(past, .9, 0)), "score": score, "limit": limit, "flag": flag, "sent": sent,
            "truth_probability": float(np.exp(eps) / (np.exp(eps) + 1))}


app.mount("/", StaticFiles(directory=data.ROOT / "web", html=True))
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
