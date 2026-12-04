import logging
import os
import re
import time

import numpy as np
import pandas as pd
import requests
from timezonefinder import TimezoneFinder
from tqdm import tqdm

import config
from utils.functions import get_trimp_for_row
from utils.parse_recordings import read_recording, first_coords

# Suppress noisy library logs without hiding other warnings
for _name in ('gpxpy', 'streamlit'):
    logging.getLogger(_name).setLevel(logging.ERROR)

RAW_CSV = os.path.join(config.DATA_DIR, 'activities.csv')
OUTPUT_PATH = config.ACTIVITIES_CSV
_root, _ext = os.path.splitext(OUTPUT_PATH)
PARTIAL_PATH = f'{_root}.partial{_ext}'  # Checkpoint removed after a complete run

# Required by the app and protected during cleaning
REQUIRED_COLUMNS = ['Filename', 'Activity Date', 'Activity Type', 'Moving Time', 'Elapsed Time']
# Keep these columns even when their values are constant
OPTIONAL_APP_COLUMNS = ['Activity Name', 'Average Heart Rate', 'Max Heart Rate', 'Average Speed',
                        'Average Grade Adjusted Pace', 'Calories', 'Elevation Gain']
PROTECTED_COLUMNS = {*REQUIRED_COLUMNS, *OPTIONAL_APP_COLUMNS, 'Distance'}
WEATHER_COLUMNS = ['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']
HR_SETTING_COLUMNS = ['trimp_hr_max', 'trimp_hr_rest', 'trimp_gender']
# Reuse these columns when an activity needs no reprocessing
CACHED_COLUMNS = ['Activity Date', 'local_tz', 'has_gps', 'trimp', *WEATHER_COLUMNS, *HR_SETTING_COLUMNS]

CHECKPOINT_EVERY = 100  # Save progress after this many newly processed activities


def current_hr_settings():
    '''Return current heart rate settings used for TRIMP calculation'''
    return {
        'trimp_hr_max': config.DEFAULT_HR_MAX,
        'trimp_hr_rest': config.DEFAULT_HR_REST,
        'trimp_gender': config.DEFAULT_GENDER.lower(),
    }


def clean_csv(file_path):
    '''Cleans raw Strava activity export'''
    if not os.path.exists(file_path):
        raise FileNotFoundError(f'Could not find activities CSV at {file_path}')

    df = pd.read_csv(file_path)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f'The Strava export is missing required columns: {missing}')

    df = df.dropna(subset=['Filename'])
    if df.empty:
        raise ValueError('No activities in the export have a linked activity file.')

    # The first distance column has inconsistent units, second distance column always uses meters
    if 'Distance.1' in df.columns:
        df = df.drop(columns=['Distance'], errors='ignore').rename(columns={'Distance.1': 'Distance'})
    elif 'Distance' not in df.columns:
        raise KeyError('Expected a "Distance" column in the Strava export, but none was found.')

    # Remove duplicate columns given numeric suffixes by pandas
    df = df.drop(columns=[col for col in df.columns if re.search(r'\.\d+$', col)])

    # Preserve activity type even when the export contains only runs
    constant = [col for col in df.columns if df[col].nunique() <= 1 and col not in PROTECTED_COLUMNS]
    df = df.drop(columns=constant)

    return df.reset_index(drop=True)


def classify_style(row):
    '''Classify an activity as interval or steady state based on the ratio of moving time to elapsed time'''
    avg_speed = row.get('Average Speed')
    moving, elapsed = row.get('Moving Time'), row.get('Elapsed Time')
    if pd.isna(avg_speed) or avg_speed == 0 or pd.isna(elapsed) or elapsed == 0 or pd.isna(moving):
        return 'Unknown'
    return 'Interval' if moving / elapsed < config.STEADY_MOVING_RATIO else 'Steady State'


def localize_date(raw_date, tz_name):
    '''Convert a UTC date to local time without timezone information'''
    if pd.isna(raw_date):
        return raw_date
    if raw_date.tzinfo is None:
        raw_date = raw_date.tz_localize('UTC')
    return raw_date.tz_convert(tz_name or config.TIMEZONE_FALLBACK).tz_localize(None)


def _num(value):
    '''Convert a value to a float or return NaN if the value is None'''
    return np.nan if value is None else float(value)


def get_weather(session, lat, lon, activity_start, duration_seconds, retries=3):
    '''Fetch weather and compute averages weighted by hourly activity overlap'''
    empty = {'temp': np.nan, 'humidity': np.nan, 'wind': np.nan}
    url = 'https://archive-api.open-meteo.com/v1/archive'

    activity_end = activity_start + pd.Timedelta(seconds=duration_seconds)
    start_date = activity_start.strftime('%Y-%m-%d')
    params = {
        'latitude': lat,
        'longitude': lon,
        'start_date': start_date,
        'end_date': activity_end.strftime('%Y-%m-%d'),  # May differ if the run crosses midnight
        'hourly': ['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m'],
        'timezone': 'auto',
    }

    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=15)

            if response.status_code == 429:
                if attempt < retries - 1:
                    tqdm.write('⚠️ API rate limit hit. Sleeping for 60 seconds...')
                    time.sleep(60)
                    continue
                tqdm.write(f'❌ Still rate-limited after {retries} attempts for {start_date}.')
                break

            response.raise_for_status()
            hourly = response.json()['hourly']
            times = pd.to_datetime(hourly['time'])
            temps, hums, winds = (
                hourly['temperature_2m'], hourly['relative_humidity_2m'], hourly['wind_speed_10m'],
            )

            totals = {'temp': 0.0, 'humidity': 0.0, 'wind': 0.0}
            total_weight = 0.0
            for i, hour_start in enumerate(times):
                overlap = (
                    min(activity_end, hour_start + pd.Timedelta(hours=1))
                    - max(activity_start, hour_start)
                ).total_seconds()
                if overlap > 0 and None not in (temps[i], hums[i], winds[i]):
                    totals['temp'] += temps[i] * overlap
                    totals['humidity'] += hums[i] * overlap
                    totals['wind'] += winds[i] * overlap
                    total_weight += overlap

            if total_weight > 0:
                return {key: value / total_weight for key, value in totals.items()}

            # Use the nearest hour when there is no overlap
            nearest = (times - activity_start).abs().argmin()
            return {'temp': _num(temps[nearest]), 'humidity': _num(hums[nearest]), 'wind': _num(winds[nearest])}

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                tqdm.write(f'   ⏳ Timeout on attempt {attempt + 1}. Retrying in 2 seconds...')
                time.sleep(2)
            else:
                tqdm.write(f'   ❌ Weather API timed out after {retries} attempts for {start_date}.')
        except Exception as e:
            tqdm.write(f'   ❌ Weather fetch failed for {start_date}: {e}')
            break

    return empty


def load_previous():
    '''Load previous output and checkpoint rows keyed by filename'''
    frames = [pd.read_csv(path) for path in (OUTPUT_PATH, PARTIAL_PATH) if os.path.exists(path)]
    if not frames:
        return {}
    previous = pd.concat(frames, ignore_index=True)
    if 'Filename' not in previous.columns:
        return {}
    # Prefer checkpoint rows over older output rows
    previous = previous.drop_duplicates('Filename', keep='last')
    return previous.set_index('Filename').to_dict('index')


def settings_match(prev, settings):
    '''Check whether the previous heart rate settings match the current settings'''
    return all(prev.get(key) == value for key, value in settings.items())


def is_current(prev, is_run, settings):
    '''Check whether a previous activity row can be reused'''
    if prev is None:
        return False
    if pd.isna(prev.get('trimp')) or pd.isna(prev.get('local_tz')):  # Retry previously failed processing
        return False
    if not settings_match(prev, settings):
        return False
    if is_run and prev.get('has_gps') == 1:
        if any(pd.isna(prev.get(col)) for col in WEATHER_COLUMNS):  # Retry failed weather requests
            return False
    return True


def save_csv(df, results, path):
    '''Save processed activity data to a CSV file using an atomic write'''
    if not results:
        return
    extras = pd.DataFrame.from_dict(results, orient='index')
    out = df.loc[extras.index].copy()
    for col in extras.columns:
        out[col] = extras[col]
    tmp_path = f'{path}.tmp'
    out.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def refine_row(row, prev, tzf, session, settings):
    '''Process an individual activity to determine its local time GPS availability TRIMP and weather conditions'''
    filename = row['Filename']
    activity_type = str(row['Activity Type'])
    is_run = activity_type in config.RUN_TYPES
    is_strength = activity_type in config.STRENGTH_TYPES

    # Reuse the same parsed recording for TRIMP and GPS coordinates
    try:
        recording = read_recording(filename)
        parsed_ok = True
    except Exception as e:
        tqdm.write(f'   ❌ Could not parse {filename}: {e}')
        recording, parsed_ok = None, False

    lat, lon = first_coords(recording)
    has_gps = lat is not None

    tz_name = tzf.timezone_at(lng=lon, lat=lat) if has_gps else None
    localized = localize_date(pd.to_datetime(row['Activity Date']), tz_name)

    trimp = get_trimp_for_row(row, recording)
    if not parsed_ok and not is_strength:
        trimp = np.nan  # Leave TRIMP missing so the next run retries it

    weather = {col: np.nan for col in WEATHER_COLUMNS}
    if is_run and has_gps:
        cached = [prev.get(col) for col in WEATHER_COLUMNS] if prev else []
        if cached and not any(pd.isna(value) for value in cached):
            weather = dict(zip(WEATHER_COLUMNS, cached))
        else:
            duration = row.get('Elapsed Time')
            if pd.isna(duration):
                duration = row.get('Moving Time')
            fetched = get_weather(session, lat, lon, localized, 0 if pd.isna(duration) else duration)
            weather = dict(zip(WEATHER_COLUMNS, (fetched['temp'], fetched['humidity'], fetched['wind'])))
            time.sleep(0.1)  # Respect API rate limits

    return {
        'Activity Date': None if pd.isna(localized) else str(localized),
        'local_tz': tz_name or config.TIMEZONE_FALLBACK,
        'has_gps': int(has_gps),
        'trimp': trimp,
        **weather,
        **settings,
    }


def main():
    settings = current_hr_settings()

    print(f'Loading and cleaning {RAW_CSV}...')
    df = clean_csv(RAW_CSV)

    previous = load_previous()
    outdated = sum(not settings_match(prev, settings) for prev in previous.values())
    if outdated:
        print(f'HR settings are new or changed for {outdated} earlier activities: recomputing their TRIMP.')

    tzf = TimezoneFinder()
    results = {}
    reused = fresh = 0

    try:
        with requests.Session() as session:  # Reuse the connection for weather requests
            for index, row in tqdm(df.iterrows(), total=len(df), desc='Processing activities'):
                is_run = str(row['Activity Type']).lower() in config.RUN_TYPES
                style = classify_style(row) if is_run else 'Unknown'
                prev = previous.get(row['Filename'])

                if is_current(prev, is_run, settings):
                    results[index] = {**{col: prev.get(col) for col in CACHED_COLUMNS}, 'workout_style': style}
                    reused += 1
                    continue

                results[index] = {**refine_row(row, prev, tzf, session, settings), 'workout_style': style}
                fresh += 1
                if fresh % CHECKPOINT_EVERY == 0:
                    save_csv(df, results, PARTIAL_PATH)
    except KeyboardInterrupt:
        save_csv(df, results, PARTIAL_PATH)
        print(f'\nInterrupted. Progress saved to {PARTIAL_PATH}; re-run to resume.')
        return
    except Exception:
        save_csv(df, results, PARTIAL_PATH)
        print(f'\nFailed. Progress saved to {PARTIAL_PATH}; re-run to resume.')
        raise

    save_csv(df, results, OUTPUT_PATH)
    if os.path.exists(PARTIAL_PATH):
        os.remove(PARTIAL_PATH)

    unresolved = sum(pd.isna(result['trimp']) for result in results.values())
    print(f'\nDone: {fresh} processed, {reused} reused. Saved to {OUTPUT_PATH}')
    if unresolved:
        print(f'⚠️ {unresolved} activities have no TRIMP (file missing or unreadable); they will be retried next run.')


if __name__ == '__main__':
    main()
