# Strava Archive Analytics Dashboard

**Live demo:** https://justinhojt-stravaviz.streamlit.app/

A Streamlit dashboard that turns a Strava bulk export into training insights: aerobic efficiency, the effect of weather on heart rate, run clustering, and long-term fitness/fatigue trends. It is designed to run locally on your own export.

---

## Key Findings

Example results from 126 steady-state runs, recorded in Singapore:

| Metric | Result |
|---|---|
| Heat coefficient | +0.26 bpm per 1° heat index (95% CI −0.01 to +0.52) |
| 25.5 → 35.3 °HI (coolest 10% to hottest 10% of runs) | +2.5 bpm at the same speed and duration |

Held-out error (mean absolute error in %HRR, converted to bpm, 4 time-ordered folds):

| Model | MAE (bpm) |
|---|---|
| Speed only | 5.71 |
| Speed + heat | 5.65 |
| Speed + duration | 5.25 |
| Speed + duration + heat | **5.08** |

- **Heat effect is small.** The interval just touches zero, and adding heat to speed and duration cut held-out error by only 0.17 bpm (better in 3 of 4 folds). The OLS interval assumes independent errors, so it is probably somewhat too narrow.
- **Run duration matters more than heat.** Adding it cut error by about 0.46 bpm, likely capturing cardiac drift.
- **Why the effect may be small here:** heat index in this dataset varies by about 10° across typical runs, so range is not the problem. Plausible (but untested) reasons include heat acclimatisation and weather being measured only at the start point.
- The weather-adjusted efficiency view is therefore a **modest correction**, not a precise one.

---

## Pages

### Home: Lifetime Overview
Totals for activities, distance, moving time, calories and elevation, plus weekly consistency averages. Includes a monthly distance chart and an activity-type donut chart, filterable by activity type.

### Activity Viewer
Second-by-second view of a single session, parsed from `.gpx` and `.fit` files (including gzipped variants):
- Time in each of 5 heart rate zones (% of max HR)
- Heart rate and elevation charts over elapsed time
- KPIs: Moving time, distance, pace, average heart rate, maximum heart rate and training load (where applicable to activity type)

Requires the raw activity files in `data/activities/`. If a file is missing, the page shows a notice and falls back to summary metrics.

### Aerobic Efficiency Trends
Uses steady-state runs of at least 15 minutes.

**Efficiency = grade-adjusted speed ÷ fraction of heart-rate reserve used (%HRR).** Higher means fitter. It is shown per run with a 42-day rolling average and a comparison against 6 months earlier.

**Raw vs Weather-adjusted view:**
- A multivariate linear model predicts %HRR from speed, run duration and heat index. Heat index combines temperature and humidity into one feature (NWS formula), since the two move together in a warm, humid climate.
- Each run's %HRR is shifted to a reference of 28°C / 80% humidity, holding speed and duration fixed.
- Four feature sets (speed only, +heat, +duration, +duration+heat) are compared with 4-fold time-series cross-validation, so every model is tested on runs later than those it trained on.
- The heat coefficient is reported in bpm per 1° heat index with an OLS 95% interval.
- Requires at least 50 steady-state runs with usable weather. Raw always uses every eligible run.

### Run Clusters
K-means groups steady-state runs by distance, grade-adjusted pace and %HRR (standardised). The best *k* (2–6) is chosen by silhouette score, a heuristic that compares within-cluster tightness to separation from the nearest other cluster. Clusters describe typical run types, not distinct groups. Clusters are named relative to your own medians (e.g. "Long & easy" relative to that particular export data). The page shows cluster profiles, a 42-day efficiency trend per cluster, and the 90-day change in mean efficiency. Needs at least 20 runs.

### Fitness, Fatigue & Form
Banister TRIMP model:

| Metric | Name | Window | Meaning |
|---|---|---|---|
| **CTL** | Chronic Training Load | 42-day EWMA | Fitness |
| **ATL** | Acute Training Load | 7-day EWMA | Fatigue |
| **TSB** | Training Stress Balance | previous day's `CTL − ATL` | Form going into the day |

CTL and ATL are end-of-day values. TSB uses the previous day's values, so it reflects readiness before that day's training. A range selector and date slider let you inspect any day, with TSB plotted against four zones: Fresh / Recovery, Maintenance, Optimal Training and Overtraining Risk.

---

## Data Pipeline

`refine_dataset.py` builds `data/activities_refined.csv` from the raw export:

1. **Clean** `activities.csv`: drop rows with no linked activity file, remove constant and duplicate columns, and keep the distance column in metres.
2. **Localise timestamps:** find the first GPS coordinate in each activity file to resolve its timezone, falling back to a default timezone when there is no GPS data.
3. **Compute TRIMP:** parse each activity file in full to compute heart-rate-based training load. Weight training and workouts use a flat 40 TRIMP/hour.
4. **Fetch weather (runs with GPS only):** query the Open-Meteo archive API at the start point and average temperature, humidity and wind over every hour the run spanned, weighted by overlap.
5. **Classify workout style:** runs are tagged `Steady State` or `Interval` from moving time ÷ elapsed time (below 0.7 = interval).

Rebuilds are incremental: unchanged activities are reused, failed parses or weather fetches are retried, and progress is checkpointed so an interrupted run can resume. TRIMP is recomputed if the HR settings in `config.py` change. Re-run it whenever you add a new export.

---

## Repository Structure

```text
├── data/
│   ├── activities/                 # Individual gpx/fit files
│   ├── activities.csv              # Raw Strava export summary
│   └── activities_refined.csv      # Cleaned dataset with TRIMP, weather, local timestamps
├── pages/
│   ├── 1_Activity_Viewer.py
│   ├── 2_Aerobic_Efficiency_Trends.py
│   ├── 3_Fitness_Fatigue_Form.py
│   └── 4_Run_Clusters.py
├── utils/
│   ├── data_loader.py              # Cached CSV and recording loading
│   ├── parse_recordings.py         # gpx/fit parsing
│   ├── functions.py                # TRIMP, CTL/ATL/TSB, heat index, steady-run filter, cluster naming
│   ├── plots.py                    # Altair charts
│   └── ui.py                       # Page setup, metric cards, styled tables, theme
├── Home.py
├── config.py                       # Colours, HR zones, physiological and model constants
├── refine_dataset.py
├── requirements.txt
└── README.md
```

---

## Getting Started

1. `pip install -r requirements.txt`
2. Request your bulk export from Strava and place `activities.csv` and the activity files folder in `data/`.
3. `python refine_dataset.py`
4. `streamlit run Home.py`

---

## Configuration

Edit `config.py` before trusting any load metric:
- `DEFAULT_HR_MAX`, `DEFAULT_HR_REST`, `DEFAULT_GENDER`: used for TRIMP, %HRR and HR zones. These are fixed estimates, not measured values, and inaccurate ones skew everything downstream.
- `CTL_DAY_SPAN`, `ATL_DAY_SPAN`: rolling windows (default 42 / 7).
- `TIMEZONE_FALLBACK`: timezone used for activities without GPS.
- `ML_*` and `KMEANS_*`: weather-model and clustering settings.

---

## Limitations

- Weather enrichment and the weather-adjusted view apply only to `Run` / `Trail Run` activities with GPS data.
- Weather is hourly air conditions at the start point. It does not capture sun exposure, wind on the route, or changes during the run.
- The heat coefficient is **associative, not causal**. It may absorb fitness drift or time-of-day effects.
- The OLS interval is probably too narrow because runs are not independent.
- Cluster labels ("easy"/"hard") are relative to your own median, and %HRR is one of the clustering inputs.
- Weight training uses a flat TRIMP rate because heart rate underestimates strength effort.
