"""Needs data/processed and reports/*.json (see README)."""
import numpy as np
import pytest
from ppel import anomaly as A, data, forecast as F

if not (data.OUT / "homes.npz").exists():
    pytest.skip("run scripts/prepare.py first", allow_module_level=True)
from fastapi.testclient import TestClient
import server
c = TestClient(server.app)


def test_forecast_uses_only_the_past():
    t = server.TRUE.copy(); a = F.features(t, server.DAYS)
    t[500:] += 1000
    b = F.features(t, server.DAYS)
    assert np.array_equal(a[:500 - F.FIRST + 1], b[:500 - F.FIRST + 1])


def test_score_uses_only_the_past():
    x = server.X[:120, :5].copy(); a = A.scores(x)
    x[100:] *= 9
    assert np.array_equal(a[A.WINDOW:100], A.scores(x)[A.WINDOW:100])


def test_endpoints():
    m = c.get("/api/meta").json()
    for d in (m["busy_day"], m["quiet_day"]):
        assert len(c.get("/api/reveal", params={"date": d}).json()["power"]) == 144
    for q in ("share", "forecast", "unusual"):
        for d in (m["first"], m["last"]):
            r = c.get(f"/api/{q}", params={"date": d, "eps": 2}); assert r.status_code == 200, r.text
    for bad in ("2011-05-05", "2031-01-01", "nonsense"):
        assert c.get("/api/share", params={"date": bad}).status_code == 404
    assert c.get("/api/share", params={"date": m["first"], "home": 9999}).status_code == 404
    assert c.get("/api/share", params={"date": m["first"], "eps": 0}).status_code == 422


def test_release_is_fixed():
    """Asking twice must not draw fresh noise, or averaging the answers would undo it."""
    q = lambda: c.get("/api/share", params={"date": "2013-03-04", "home": 3, "eps": 1}).json()
    assert q() == q()
