"""Usage: python scripts/run_experiments.py forecast|attacks|anomaly|compress   (independent, run in parallel)"""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from ppel import data, privacy as P, forecast as F, anomaly as A, attacks as K

EPS, SEEDS, TEST_FROM, VAL_FROM = [0.5, 1, 2, 4, 8], 5, data.TEST_FROM, data.VAL_FROM
ms = lambda v: {"mean": float(np.mean(v)), "sd": float(np.std(v))}


def forecast():
    x, _, days = data.load_homes()
    true, test = x.sum(1), np.asarray(days >= TEST_FROM)
    score = lambda rel: F.wape(true[test], F.fit_predict(rel, days, TEST_FROM))
    out = {"homes": x.shape[1], "mean_hourly_kwh": float(true.mean()), "test_days": int(test.sum()),
           "raw": score(true), "last_week_raw": F.wape(true[test], F.last_week(true, days, TEST_FROM)),
           "clipping_only": score(P.clip_day(x).sum(1)), "rows": [], "scale": []}
    for eps in EPS:
        dp, ld, naive = [], [], []
        for s in range(SEEDS):
            r = np.random.default_rng(1000 + s)
            rel = P.dp_totals(x, eps, r)
            dp.append(score(rel)); naive.append(F.wape(true[test], F.last_week(rel, days, TEST_FROM)))
            ld.append(score(P.ldp_totals(x, eps, r)))
        out["rows"].append({"eps": eps, "sigma": P.gaussian_sigma(eps, P.DAY_NORM),
                            "central": ms(dp), "local": ms(ld), "central_last_week": ms(naive)})
    n = x.shape[1]
    for m in sorted({25, 50, 100, n}):
        e = {"raw": [], "central": [], "local": []}
        for s in range(SEEDS):
            r = np.random.default_rng(2000 + s)
            sub = x[:, r.choice(n, m, replace=False)]
            t = sub.sum(1)
            sc = lambda rel: F.wape(t[test], F.fit_predict(rel, days, TEST_FROM))
            e["raw"].append(sc(t)); e["central"].append(sc(P.dp_totals(sub, 2, r))); e["local"].append(sc(P.ldp_totals(sub, 2, r)))
        out["scale"].append({"homes": m, **{k: ms(v) for k, v in e.items()}})
    out["noise_share_by_homes"] = [{"homes": m, "share": P.gaussian_sigma(2, P.DAY_NORM) / (m * float(x.mean()))}
                                   for m in (100, 1000, 10000)]
    return out


def attacks():
    x, _, days = data.load_homes()
    n = x.shape[1]
    starts = [pd.Timestamp(d) for d in ("2012-08-06", "2012-10-29", "2013-02-25", "2013-05-06")]   # Mondays
    span = lambda a, w: np.asarray((days >= a) & (days < a + pd.Timedelta(weeks=w)))
    raw, anon, local = {1: [], 4: []}, {k: [] for k in (3, 5, 10, 20)}, {e: [] for e in EPS}
    err = {k: [] for k in anon}
    for i, a in enumerate(starts):
        known = K.profiles(x[span(a - pd.Timedelta(weeks=8), 8)], days[span(a - pd.Timedelta(weeks=8), 8)])
        for w in raw:
            raw[w].append((K.link(known, K.profiles(x[span(a, w)], days[span(a, w)])) == np.arange(n)).mean())
        m = span(a, 4)
        now = K.profiles(x[m], days[m])
        for k in anon:
            pub, g = P.k_anonymous_profiles(now, k)
            anon[k].append(K.link_groups(known, pub, g))
            err[k].append(np.abs(pub - now).sum() / now.sum())
        for e in EPS:
            for s in range(3):
                rep = P.ldp_reports(x[m], e, np.random.default_rng(100 * i + s))
                est = (rep + 1) * P.HOUR_CAP / 2                      # attacker removes the known bias
                local[e].append((K.link(known, K.profiles(est, days[m])) == np.arange(n)).mean())
    r = np.random.default_rng(5)
    day = P.clip_day(x[np.flatnonzero(days == "2012-08-08")[0]])
    member = {e: float(np.mean([K.membership_advantage(h, P.gaussian_sigma(e, P.DAY_NORM), r) for h in day])) for e in EPS}
    return {"homes": n, "guess": 1 / n, "raw": {w: ms(v) for w, v in raw.items()},
            "k_anon": [{"k": k, "linked": ms(v), "profile_error": ms(err[k])} for k, v in anon.items()],
            "local_28_days": [{"eps_per_day": e, "linked": ms(v)} for e, v in local.items()],
            "membership": [{"eps": e, "accuracy": v} for e, v in member.items()]}


def anomaly():
    x, _, days = data.load_homes()
    first = int(np.flatnonzero(days >= VAL_FROM)[0])
    train = x[first - 200:first]
    x = x[first - A.WINDOW - 60:]; days = days[first - A.WINDOW - 60:]
    first = A.WINDOW + 60
    val = np.asarray((days >= VAL_FROM) & (days < TEST_FROM)); test = np.asarray(days >= TEST_FROM)
    clean = A.scores(x)
    thr = float(np.quantile(clean[val], 0.98))                        # 2% of ordinary validation days
    ctr_thr = float(np.quantile(A.central_scores(train, x[val]), 0.98))
    runs, ctr = [], []
    for s in range(3):
        xi, kind = A.with_events(x, first, 0.03, np.random.default_rng(s))
        sc = A.scores(xi); y, f = kind[test] >= 0, sc[test] > thr
        runs.append({"auc": roc_auc_score(y.ravel(), sc[test].ravel()), "ap": average_precision_score(y.ravel(), sc[test].ravel()),
                     "precision": y[f].mean(), "recall": f[y].mean(), "false_alarm": f[~y].mean(),
                     **{f"recall_{k}": f[kind[test] == i].mean() for i, k in enumerate(A.KINDS)}})
        cs = A.central_scores(train, xi[test])
        ctr.append({"auc": roc_auc_score(y.ravel(), cs.ravel()), "recall": (cs > ctr_thr)[y].mean(), "false_alarm": (cs > ctr_thr)[~y].mean()})
        if s == 0:
            flags, truth = f.astype(int), y
    # what the utility receives: randomised flags
    rr = []
    for e in EPS:
        week = lambda a: a[:len(a) // 7 * 7].reshape(-1, 7 * a.shape[1])
        rep = [P.randomized_response(flags, e, np.random.default_rng(50 + s)) for s in range(SEEDS)]
        rr.append({"eps": e, "week_rate_error": ms([np.abs(P.rr_estimate_rate(week(q), e, 1) - week(flags).mean(1)).mean() for q in rep]),
                   "home_flag_is_right": ms([flags[q == 1].mean() for q in rep])})
    return {"threshold": thr, "true_flag_rate": float(flags.mean()),
            "detector": {k: ms([r[k] for r in runs]) for k in runs[0]},
            "central": {k: ms([r[k] for r in ctr]) for k in ctr[0]}, "randomised_flags": rr}


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "compress":
        from ppel.compress import experiment as fn
    else:
        fn = {"forecast": forecast, "attacks": attacks, "anomaly": anomaly}[name]
    res = fn()
    (data.ROOT / "reports").mkdir(exist_ok=True)
    (data.ROOT / f"reports/{name}.json").write_text(json.dumps(res, indent=1))
    print(name, json.dumps(res))
