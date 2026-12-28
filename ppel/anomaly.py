"""Unusual-usage detection that runs INSIDE the home (or its meter).

Each home is compared only with its own previous 8 weeks, so no reading has to leave the house.
"""
import numpy as np

WINDOW = 56
KINDS = ("left on overnight", "sudden spike", "supply dropped to zero", "usage halved")


def _three_hour(x):
    c = np.concatenate([np.zeros_like(x[..., :1]), x.cumsum(-1)], -1)
    return c[..., 3:] - c[..., :-3]


def _summaries(x):
    """Log of: night use, busiest 3 hours | lowest 3 hours, lowest 12 hours, quietest 3-hour stretch."""
    low = np.sort(x, -1)
    s = [x[..., :6].sum(-1), _three_hour(x).max(-1), low[..., :3].sum(-1), low[..., :12].sum(-1), _three_hour(x).min(-1)]
    return np.log(np.stack(s, -1) + 0.05)


def scores(x):
    """x: (days, homes, 24). Unusualness per home-day (the first WINDOW days are NaN).

    Each summary is compared with the home's own last 8 weeks, in units of its usual spread. The score
    is the largest of: night too high, peak too high, base load too low.
    """
    s = _summaries(x)
    out = np.full(x.shape[:2], np.nan)
    for d in range(WINDOW, len(x)):
        past = s[d - WINDOW:d]
        med = np.median(past, 0)
        spread = 0.74 * np.median(np.abs(past - med), 0) + 0.5 * past.std(0) + 0.05
        z = (s[d] - med) / spread
        out[d] = np.maximum(z[:, :2].max(-1), -z[:, 2:].min(-1))
    return out


def central_scores(train, x):
    """Comparison only: an Isolation Forest at the utility that sees every home's raw readings."""
    from sklearn.ensemble import IsolationForest
    typical = train.mean((0, 2))[None, :, None]
    f = lambda a: (a / typical).reshape(-1, 24)
    m = IsolationForest(n_estimators=200, max_samples=2048, random_state=0, n_jobs=4).fit(f(train))
    return -m.score_samples(f(x)).reshape(x.shape[:2])


def add_event(day, kind, typical, rng):
    """Return a copy of one home's 24 readings with one labelled event added."""
    day = day.copy()
    if kind == KINDS[0]:
        day[0:6] += rng.uniform(1, 2) * max(typical, .3)
    elif kind == KINDS[1]:
        h = rng.integers(0, 22)
        day[h:h + 3] += rng.uniform(3, 6) * max(typical, .3)
    elif kind == KINDS[2]:
        h = rng.integers(0, 12)
        day[h:h + 12] = 0
    else:
        day *= .5
    return day


def with_events(x, first_day, share, rng):
    """Inject events into a random share of home-days from `first_day` on. Returns (x, kind or -1)."""
    x, kind = x.copy(), np.full(x.shape[:2], -1)
    typical = x[:first_day].mean((0, 2))
    for d, h in np.argwhere(rng.random(x.shape[:2]) < share):
        if d >= first_day:
            kind[d, h] = rng.integers(len(KINDS))
            x[d, h] = add_event(x[d, h], KINDS[kind[d, h]], typical[h], rng)
    return x, kind
