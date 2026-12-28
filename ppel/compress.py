"""Module 5 experiment on the one real home that has appliance sub-meters.

The meter holds 60 one-minute readings per hour. Useful task: will the NEXT hour be a high-demand
hour? Private facts: did the laundry room / water heater & AC run this hour?
We compare sending all 60 readings with sending a few compressed numbers.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from . import data
from .privacy import compressive_projection

ON_WH = {"laundry": 60, "heater_ac": 100}     # Wh in the hour that counts as "it ran"


def hourly_samples():
    d, days = data.load_home1()
    p = d["power"].reshape(-1, 60)
    ok = ~np.isnan(p).any(1)
    use = ok[:-1] & ok[1:]
    year = np.repeat(days.year.to_numpy(), 24)[:-1][use]
    x = np.sort(p[:-1][use], 1)               # sorted readings: time order inside the hour is not needed
    nxt = p[1:][use].mean(1)
    private = {k: (np.nansum(d[k].reshape(-1, 60)[:-1][use], 1) > w).astype(int) for k, w in ON_WH.items()}
    return x, nxt, private, year


def auc(x, y, tr, te):
    m = LGBMClassifier(n_estimators=150, learning_rate=.05, num_leaves=31, min_child_samples=50, verbose=-1, n_jobs=4)
    return float(roc_auc_score(y[te], m.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]))


def experiment(dims=(1, 2, 4), weights=(0, 1, 10, 100)):
    x, nxt, private, year = hourly_samples()
    tr, te = year <= 2009, year == 2010
    high = (nxt > np.median(nxt[tr])).astype(int)
    level = np.digitize(nxt, np.quantile(nxt[tr], [.2, .4, .6, .8]))   # 5 utility classes -> up to 4 directions
    combo = private["laundry"] + 2 * private["heater_ac"]
    z = (x - x[tr].mean(0)) / x[tr].std(0)

    def row(name, k, f):
        return {"sent": name, "numbers": k, "useful": auc(f, high, tr, te),
                **{f"attack_{p}": auc(f, y, tr, te) for p, y in private.items()}}
    rows = [row("all 60 readings", 60, x), row("hourly total only", 1, x.mean(1, keepdims=True))]
    for k in dims:
        rows.append(row("PCA", k, PCA(k).fit(z[tr]).transform(z)))
        for w in weights:
            rows.append(row(f"compressive (weight {w})", k, z @ compressive_projection(z[tr], level[tr], combo[tr], k, w)))
    return {"train_hours": int(tr.sum()), "test_hours": int(te.sum()),
            "base_rate": {p: float(y[te].mean()) for p, y in private.items()}, "rows": rows}
