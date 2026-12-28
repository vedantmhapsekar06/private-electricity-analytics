"""What an honest-but-curious data holder can learn. Used to measure protection, not assume it."""
import numpy as np


def profiles(x, days):
    """Average weekday and weekend day per home: (homes, 48)."""
    we = np.asarray(days.dayofweek >= 5)
    return np.concatenate([x[~we].mean(0), x[we].mean(0)], -1)


def link(known, released):
    """For each pseudonymous row, guess the known home with the nearest profile."""
    d = np.abs(np.sqrt(np.maximum(released, 0))[:, None] - np.sqrt(np.maximum(known, 0))[None]).sum(-1)
    return d.argmin(1)


def link_groups(known, published, group):
    """k-anonymous release: match each home to a published group, then guess inside it."""
    means = np.array([published[group == g][0] for g in range(group.max() + 1)])
    size = np.bincount(group)
    hit = link(means, known) == group
    return float((hit / size[group]).mean())


def membership_advantage(home_day, sigma, rng, trials=4000):
    """Strongest attacker: knows every other home, asks 'was this home in the total?'.

    Returns accuracy (0.5 = coin toss). sigma=0 means exact totals were published.
    """
    if sigma == 0:
        return 1.0
    inside = rng.random(trials) < .5
    left = inside[:, None] * home_day + rng.normal(0, sigma, (trials, len(home_day)))
    return float(((left @ home_day > home_day @ home_day / 2) == inside).mean())
