import gzip
import os

import gpxpy
import pandas as pd
import streamlit as st
from fitparse import FitFile

import config


def parse_utc(values):
    """Timestamps from GPS files: always timezone-aware UTC."""
    return pd.to_datetime(values, format='mixed', errors='coerce', utc=True)


def parse_local_dates(values):
    """CSV dates: naive local wall-clock time, as written by refine_dataset.py."""
    parsed = pd.to_datetime(values, format='mixed', errors='coerce')
    if parsed.dt.tz is not None:      # defensive: strip tz, keep wall time
        parsed = parsed.dt.tz_localize(None)
    return parsed


@st.cache_data
def _load_csv(path, mtime):
    # mtime is part of the cache key, so re-running refine_dataset.py
    # invalidates the cache without restarting the app
    df = pd.read_csv(path)
    df['Activity Date'] = parse_local_dates(df['Activity Date'])
    return df


def get_summary():
    path = config.ACTIVITIES_CSV
    if not os.path.exists(path):
        raise FileNotFoundError(f'Could not find activities dataset at {path}')
    return _load_csv(path, os.path.getmtime(path))


def process_timestamps(df):
    """Keep GPS timestamps as UTC; localize only for display."""
    if not df.empty:
        df['timestamp'] = parse_utc(df['timestamp'])
    return df


def to_local(timestamps, tz):
    """Display helper: pass the activity's own `local_tz` from the CSV."""
    return timestamps.dt.tz_convert(tz).dt.tz_localize(None)


def _open_activity(filename, mode, **kwargs):
    path = os.path.join(config.DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')

    opener = gzip.open if path.lower().endswith('.gz') else open
    return opener(path, mode, **kwargs)


def _gpx_heart_rate(extensions):
    for extension in extensions:
        for element in extension.iter():
            name = element.tag.rsplit('}', 1)[-1].lower()
            if name in ('hr', 'heartrate'):
                try:
                    return int(element.text)
                except (TypeError, ValueError):
                    continue
    return None


@st.cache_data
def parse_gpx(gpx_filename, local_tz=config.TIMEZONE_TARGET):
    with _open_activity(gpx_filename, 'rt', encoding='utf-8') as file:
        gpx = gpxpy.parse(file)

    track_data = []
    for track in gpx.tracks:
        for segment in track.segments:
            for point in segment.points:
                track_data.append({
                    'timestamp': point.time,
                    'latitude': point.latitude,
                    'longitude': point.longitude,
                    'elevation': point.elevation,
                    'heart_rate': _gpx_heart_rate(point.extensions),
                })

    return process_timestamps(pd.DataFrame(track_data), local_tz)


@st.cache_data
def parse_fit(fit_filename, local_tz=config.TIMEZONE_TARGET):
    track_data = []

    with _open_activity(fit_filename, 'rb') as file:
        # FitFile reads record messages lazily.
        fitfile = FitFile(file)
        for record in fitfile.get_messages('record'):
            values = record.get_values()
            if 'timestamp' not in values:
                continue

            elevation = values.get('enhanced_altitude')
            if elevation is None:
                elevation = values.get('altitude')

            latitude = values.get('position_lat')
            longitude = values.get('position_long')
            if latitude is not None and longitude is not None:
                degrees_per_semicircle = 180 / 2**31
                latitude *= degrees_per_semicircle
                longitude *= degrees_per_semicircle

            track_data.append({
                'timestamp': values['timestamp'],
                'latitude': latitude,
                'longitude': longitude,
                'elevation': elevation,
                'heart_rate': values.get('heart_rate'),
            })

    return process_timestamps(pd.DataFrame(track_data), local_tz)

def load_recording(filename):
    # Parse a GPX or FIT file (optionally gzipped); return None for other types.
    name = str(filename).lower()
    if name.endswith(('.gpx', '.gpx.gz')):
        return parse_gpx(filename)
    if name.endswith(('.fit', '.fit.gz')):
        return parse_fit(filename)
    return None
