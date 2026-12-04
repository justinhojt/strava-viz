import numpy as np
import pandas as pd

import config


def calc_trimps(
    df,
    hr_max=config.DEFAULT_HR_MAX,
    hr_rest=config.DEFAULT_HR_REST,
    gender=config.DEFAULT_GENDER,
):
    '''Calculate TRIMP from recorded heart rate and time intervals'''
    if df.empty or 'heart_rate' not in df or 'timestamp' not in df:
        return 0.0

    delta_t_minutes = (
        pd.to_datetime(df['timestamp']).diff().dt.total_seconds()
        .fillna(1.0).clip(upper=config.MAX_GAP_SECONDS) / 60.0
    )
    hr = pd.to_numeric(df['heart_rate'], errors='coerce').ffill().bfill()
    delta_hr = hrr_fraction(hr, hr_max, hr_rest).clip(0.0, 1.0)

    if gender.lower() == 'male':
        weight = 0.64 * np.exp(1.92 * delta_hr)
    else:
        weight = 0.86 * np.exp(1.67 * delta_hr)

    return float((delta_t_minutes * delta_hr * weight).sum())


def get_trimp_for_row(row, time_series_df=None):
    '''Calculate activity TRIMP from strength training duration or recorded heart rate'''
    if row['Activity Type'] in config.STRENGTH_TYPES:
        return (row['Moving Time'] / 3600) * config.STRENGTH_TRIMP_PER_HOUR

    if time_series_df is not None and not time_series_df.empty:
        return calc_trimps(time_series_df)

    return 0.0


def parse_granular(df):
    '''Aggregate daily TRIMP and calculate fitness fatigue and training stress balance'''
    daily = df.groupby(df['Activity Date'].dt.normalize())['trimp'].sum()
    daily = daily[daily > 0].rename('trimps')

    if daily.empty:
        return pd.DataFrame(columns=['Date', 'trimps', 'CTL', 'ATL', 'TSB'])

    full_range = pd.date_range(daily.index.min(), daily.index.max())
    trimps = daily.reindex(full_range, fill_value=0).rename_axis('Date').reset_index()

    trimps['CTL'] = trimps['trimps'].ewm(alpha=1 / config.CTL_DAY_SPAN, adjust=False).mean()
    trimps['ATL'] = trimps['trimps'].ewm(alpha=1 / config.ATL_DAY_SPAN, adjust=False).mean()
    trimps['TSB'] = (trimps['CTL'].shift(1) - trimps['ATL'].shift(1)).fillna(0)
    return trimps


def compute_heat_index(temp_c, rh):
    '''Calculate the NWS heat index in Celsius from temperature and relative humidity'''
    temp_f = np.asarray(temp_c, dtype=float) * 9 / 5 + 32
    rh = np.asarray(rh, dtype=float)

    hi_simple = 0.5 * (temp_f + 61.0 + (temp_f - 68.0) * 1.2 + rh * 0.094)
    hi_screen = (temp_f + hi_simple) / 2

    hi_rothfusz = (
        -42.379 + 2.04901523 * temp_f + 10.14333127 * rh - 0.22475541 * temp_f * rh
        - 0.00683783 * temp_f**2 - 0.05481717 * rh**2
        + 0.00122874 * temp_f**2 * rh + 0.00085282 * temp_f * rh**2
        - 1.99e-6 * temp_f**2 * rh**2
    )

    low_humidity = (rh < 13) & (temp_f >= 80) & (temp_f <= 112)
    # NumPy evaluates both branches so keep the square root input valid
    dry_factor = np.sqrt(np.maximum(0, (17 - np.abs(temp_f - 95)) / 17))
    dry_adjustment = np.where(low_humidity, (13 - rh) / 4 * dry_factor, 0.0)

    high_humidity = (rh > 85) & (temp_f >= 80) & (temp_f <= 87)
    humid_adjustment = np.where(high_humidity, (rh - 85) / 10 * (87 - temp_f) / 5, 0.0)

    hi_f = np.where(
        hi_screen >= 80,
        hi_rothfusz - dry_adjustment + humid_adjustment,
        hi_screen,
    )
    return (hi_f - 32) * 5 / 9


def get_steady_runs(summary_df):
    '''Select valid steady state runs and calculate aerobic efficiency duration and distance'''
    runs = summary_df.loc[
        (summary_df['Activity Type'].isin(config.RUN_TYPES)) & (summary_df['workout_style'] == 'Steady State')
    ]
    runs = runs.loc[
        (runs['Average Grade Adjusted Pace'] > 0)
        & (runs['Average Heart Rate'] > 0)
        & (runs['Moving Time'] >= config.STEADY_MIN_MOVING_SECONDS)
    ].copy()

    runs['hrr'] = hrr_fraction(runs['Average Heart Rate'])
    runs = runs.loc[runs['hrr'] > config.MIN_HRR_FRACTION].copy()
    runs['aero_ratio'] = runs['Average Grade Adjusted Pace'] / runs['hrr']
    runs['duration_min'] = clean_numeric(runs['Moving Time']) / 60
    runs['distance_km'] = clean_numeric(runs['Distance']) / 1000

    required = ['Activity Date', 'Average Grade Adjusted Pace', 'hrr', 'aero_ratio',
                'duration_min', 'distance_km']
    return runs.replace([np.inf, -np.inf], np.nan).dropna(subset=required).copy()


def name_clusters(df):
    '''Name run clusters based on distance and heart rate reserve fraction'''
    med_dist = df['distance_km'].median()
    med_hrr = df['hrr'].median()
    means = df.groupby('Cluster')[['distance_km', 'hrr']].mean()

    names = {}
    for c, row in means.iterrows():
        length = 'Long' if row['distance_km'] > med_dist else 'Short'
        effort = 'hard' if row['hrr'] > med_hrr else 'easy'
        names[c] = f'{length} & {effort}'

    counts = pd.Series(names).value_counts()
    return {c: n if counts[n] == 1 else f'{n} (#{c})' for c, n in names.items()}


def clean_numeric(values):
    '''Convert values to numeric and replace invalid or infinite values with NaN'''
    if isinstance(values, pd.DataFrame):
        numeric = values.apply(pd.to_numeric, errors='coerce')
    else:
        numeric = pd.to_numeric(values, errors='coerce')
    return numeric.replace([np.inf, -np.inf], np.nan)


def rolling_average(frame, value_col, date_col, *, window=None, group_col=None):
    '''Calculate chronological rolling averages aligned to the original rows with optional grouping'''
    if window is None:
        window = config.BASELINE_WINDOW

    positions = pd.RangeIndex(len(frame))
    ordered = (
        frame.reset_index(drop=True)
        .dropna(subset=[date_col])
        .sort_values(date_col, kind='stable')
    )
    if ordered.empty:
        return pd.Series(index=frame.index, dtype=float, name=value_col)

    if group_col is None:
        averages = ordered.rolling(window, on=date_col)[value_col].mean()
    else:
        averages = pd.concat([
            group.rolling(window, on=date_col)[value_col].mean()
            for _, group in ordered.groupby(
                group_col, sort=False, observed=True, dropna=False,
            )
        ])

    return pd.Series(
        averages.reindex(positions).to_numpy(),
        index=frame.index,
        name=value_col,
    )


def heart_rate_reserve(hr_max=None, hr_rest=None):
    '''Calculate the difference between maximum and resting heart rate'''
    if hr_max is None:
        hr_max = config.DEFAULT_HR_MAX
    if hr_rest is None:
        hr_rest = config.DEFAULT_HR_REST
    return hr_max - hr_rest


def hrr_fraction(heart_rate, hr_max=None, hr_rest=None):
    '''Calculate heart rate as a fraction of heart rate reserve above resting heart rate'''
    if hr_rest is None:
        hr_rest = config.DEFAULT_HR_REST
    return (heart_rate - hr_rest) / heart_rate_reserve(hr_max, hr_rest)


def tsb_zone(value):
    '''Return the training stress balance zone containing the given value'''
    return next(z for z in config.TSB_ZONES if z.lower <= value < z.upper)


def format_clock(seconds):
    '''Format seconds as minutes and seconds'''
    minutes, seconds = divmod(int(seconds), 60)
    return f'{minutes}:{seconds:02d}'
