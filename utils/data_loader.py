import os

import pandas as pd
import streamlit as st

import config
from utils.parse_recordings import read_recording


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


@st.cache_data
def load_recording(filename):
    return read_recording(os.path.join(config.DATA_DIR, filename))
