"""Raw public files -> two small tidy arrays in data/processed.

homes.npz : hourly kWh, shape (days, homes, 24), Ausgrid solar homes, Sydney region
home1.npz : one real home, minute-level, with appliance sub-meters, UCI 235
"""
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
VAL_FROM, TEST_FROM = "2012-01-01", "2012-07-01"      # train before, threshold on the half-year between


def prepare_homes(log=print):
    frames = []
    with zipfile.ZipFile(RAW / "ausgrid/solar.zip") as outer:
        for name in outer.namelist():
            low = name.lower()
            if "monthly" in low or not low.endswith((".zip", ".csv")):
                continue
            if low.endswith(".zip"):
                with outer.open(name) as f, zipfile.ZipFile(io.BytesIO(f.read())) as inner:
                    for n in inner.namelist():
                        if n.lower().endswith(".csv"):
                            frames.append(_ausgrid_year(inner.read(n), log))
            else:
                frames.append(_ausgrid_year(outer.read(name), log))
    df = pd.concat(frames)
    assert not df.index.duplicated().any(), "a home-day appears twice"
    days = pd.date_range("2010-07-01", "2013-06-30")
    homes = df.index.get_level_values(0).unique().sort_values()
    full = df.reindex(pd.MultiIndex.from_product([homes, days]))
    cube = full.to_numpy().reshape(len(homes), len(days), 24)
    missing, zero = np.isnan(cube).any((1, 2)), (np.nansum(cube, 2) == 0).mean(1) >= 0.02
    keep = ~missing & ~zero
    log(f"{len(homes)} homes; {missing.sum()} dropped for missing days, {(zero & ~missing).sum()} for 2%+ zero days; {keep.sum()} kept")
    np.savez_compressed(OUT / "homes.npz", kwh=cube[keep].transpose(1, 0, 2).astype("float32"),
                        ids=homes[keep].to_numpy(str), days=days.strftime("%Y-%m-%d").to_numpy(str))


def _ausgrid_year(raw, log):
    """One yearly file -> hourly kWh per (home, day). General use + controlled load (hot water)."""
    df = pd.read_csv(io.BytesIO(raw), skiprows=1)
    half = list(df.columns[5:53])
    assert half[0] == "0:30" and half[-1] in ("0:00", "24:00"), half
    df = df[df["Consumption Category"].isin(["GC", "CL"])]              # GG is solar output, not use
    text = df["date"].astype(str)
    day = pd.to_datetime(text, format="%d-%b-%y" if "-" in text.iloc[0] else "%d/%m/%Y")
    v = df[half].to_numpy(float)
    hourly = pd.DataFrame(v[:, ::2] + v[:, 1::2], index=pd.MultiIndex.from_arrays([df["Customer"], day]))
    log(f"{day.min():%d %b %Y} to {day.max():%d %b %Y}: {df['Customer'].nunique()} homes, {len(df):,} rows, {np.isnan(v).sum()} blank readings")
    return hourly.groupby(level=[0, 1]).sum(min_count=1)


def prepare_home1(log=print):
    with zipfile.ZipFile(RAW / "household/household.zip") as z:
        with z.open(next(n for n in z.namelist() if n.endswith(".txt"))) as f:
            df = pd.read_csv(f, sep=";", na_values="?")
    df.index = pd.to_datetime(df.Date + " " + df.Time, format="%d/%m/%Y %H:%M:%S")
    log(f"one home: {len(df):,} minutes, {df.Global_active_power.isna().mean():.2%} missing")
    df = df[["Global_active_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].astype("float32")
    df = df.loc["2006-12-17":"2010-11-25"]
    full = df.to_numpy().reshape(-1, 1440, 4)                            # fails loudly if minutes are absent
    np.savez_compressed(OUT / "home1.npz", power=full[..., 0], kitchen=full[..., 1],
                        laundry=full[..., 2], heater_ac=full[..., 3],
                        days=df.index[::1440].strftime("%Y-%m-%d").to_numpy(str))


def load_homes():
    d = np.load(OUT / "homes.npz")
    return d["kwh"].astype(float), d["ids"], pd.DatetimeIndex(d["days"])


def load_home1():
    d = np.load(OUT / "home1.npz")
    return {k: d[k] for k in ("power", "kitchen", "laundry", "heater_ac")}, pd.DatetimeIndex(d["days"])
