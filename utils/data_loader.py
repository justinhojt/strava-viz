import os

import pandas as pd
import streamlit as st

import config
from utils.parse_recordings import read_recording


def parse_local_dates(values):
    '''Parse activity dates as local times without timezone information'''
    parsed = pd.to_datetime(values, format='mixed', errors='coerce')

    if parsed.dt.tz is not None:
        # Remove timezone information without changing local time
        parsed = parsed.dt.tz_localize(None)

    return parsed


@st.cache_data
def _load_csv(path, mtime):
    '''Load and cache the activities dataset with parsed activity dates'''
    # Including mtime in the cache key invalidates the cache when the dataset changes
    df = pd.read_csv(path)
    df['Activity Date'] = parse_local_dates(df['Activity Date'])
    return df


def get_summary():
    '''Load the activities dataset and refresh the cache when the file changes'''
    path = config.ACTIVITIES_CSV

    if not os.path.exists(path):
        raise FileNotFoundError(f'Could not find activities dataset at {path}')

    return _load_csv(path, os.path.getmtime(path))


@st.cache_data
def load_recording(filename):
    '''Load and cache an individual activity recording'''
    return read_recording(filename)
