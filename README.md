# Privacy-preserving electricity analytics

Forecasts an area's electricity demand and detects unusual usage without collecting any home's raw readings.
Built for *Security and Privacy for Machine Learning* (216H17C701), IA-1.

## Dashboard

**What raw data reveals.** The meter line alone exposes a real home's routine. The bars show which appliances were running.

![Meter readings for one day with appliance activity below](docs/reveal.png)

**What leaves the home.** Raw readings beside the masked upload and the local DP report, and the area total recovered from each.

![Raw, masked and local DP versions of one home's day, with the recovered area totals](docs/share.png)

**Demand forecast.** Predictions made from protected totals only. The app shows one noise draw (9.3%); the results below average five (9.4%).

![Forecast from protected totals against actual demand](docs/forecast.png)

**Unusual usage.** The check runs in the home, and the utility gets a single yes/no answer. This event was added for the demo.

![A day with a supply loss flagged as unusual](docs/unusual.png)

## Run the demo

```
pip install -r requirements.txt
python scripts/prepare.py        # once, needs the raw data below
python server.py                 # then open http://127.0.0.1:8000
```

## Main results (test year July 2012 to June 2013, 299 real homes)

| Question | Result |
|---|---|
| Does removing names protect homes? | No. 61% are re-identified from four weeks of data (0.3% by guessing) |
| Forecast error with exact totals | 8.8% |
| Forecast error with masked uploads + DP, ε = 2 | 9.4% |
| Forecast error with local DP, ε = 2 | 14.5% |
| Unusual usage, checked inside the home | AUC 0.94; finds 53% of added events, flags 1.6% of ordinary days |

![Forecast error against privacy budget and number of homes](reports/fig_tradeoff.png)

## Limits

- ε covers one home for one day. The cost adds up over days, and the demand upload and alert each spend their own.
- Masking is simulated: no key exchange, dropout handling or collusion protection.
- Unusual events were added to real data, because no labels exist. Real faults may be harder to find.
- All 299 homes have solar panels, and the appliance and compression results come from one house.
- Usage caps and the detector were chosen on data before the test year, but first versions had already been scored on it once.

Most of the code was written with Claude Code, an AI coding assistant.

## Course modules

| Module | Code |
|---|---|
| 1 Privacy considerations: inference, linkage, membership attacks | `ppel/attacks.py`, `ppel/compress.py` |
| 2 Differential privacy: Gaussian mechanism, learning from noisy totals | `ppel/privacy.py`, `ppel/forecast.py` |
| 3 Local DP: Piecewise Mechanism, randomised response | `ppel/privacy.py` |
| 4 Privacy-preserving data mining: k-anonymity, one-bit output | `ppel/privacy.py`, `ppel/anomaly.py` |
| 5 Compressive privacy: utility/privacy projection | `ppel/privacy.py`, `ppel/compress.py` |

## Reproduce

```
python scripts/run_experiments.py forecast      # also: attacks, anomaly, compress (about 1 minute each)
python -m pytest -q
```

## Data (not committed)

- `data/raw/ausgrid/solar.zip`: Ausgrid Solar Home Electricity Data, 300 homes, CC BY. Ausgrid no longer hosts it; copy at https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip
- `data/raw/household/household.zip`: Individual Household Electric Power Consumption, UCI, CC BY 4.0, https://archive.ics.uci.edu/dataset/235
