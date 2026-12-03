import gzip
import io
import os

import gpxpy
import pandas as pd
from fitparse import FitFile

import config

COLUMNS = ['timestamp', 'latitude', 'longitude', 'elevation', 'heart_rate']
NUMERIC_COLUMNS = COLUMNS[1:]
DEGREES_PER_SEMICIRCLE = 180 / 2**31    # FIT stores coordinates as semicircles


def parse_utc(values):
    """Timestamps from GPS files: always timezone-aware UTC."""
    return pd.to_datetime(values, format='mixed', errors='coerce', utc=True)


def open_activity(filename, mode, **kwargs):
    """Open an activity file from the data folder, transparently handling .gz."""
    path = os.path.join(config.DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')
    opener = gzip.open if path.lower().endswith('.gz') else open
    return opener(path, mode, **kwargs)


def gpx_heart_rate(extensions):
    for extension in extensions:
        for element in extension.iter():
            if element.tag.rsplit('}', 1)[-1].lower() in ('hr', 'heartrate'):
                try:
                    return int(element.text)
                except (TypeError, ValueError):
                    continue
    return None


def read_gpx(filename):
    with open_activity(filename, 'rt', encoding='utf-8') as file:
        gpx = gpxpy.parse(file)
    return [
        {
            'timestamp': point.time,
            'latitude': point.latitude,
            'longitude': point.longitude,
            'elevation': point.elevation,
            'heart_rate': gpx_heart_rate(point.extensions),
        }
        for track in gpx.tracks for segment in track.segments for point in segment.points
    ]


def read_fit(filename):
    rows = []
    # Read all bytes inside the `with`, then parse from memory: works the same
    # for .fit and .fit.gz and never touches a closed file.
    with open_activity(filename, 'rb') as file:
        fit = FitFile(io.BytesIO(file.read()))
    for record in fit.get_messages('record'):
        values = record.get_values()
        if 'timestamp' not in values:
            continue

        elevation = values.get('enhanced_altitude')
        if elevation is None:
            elevation = values.get('altitude')

        lat, lon = values.get('position_lat'), values.get('position_long')
        rows.append({
            'timestamp': values['timestamp'],
            'latitude': lat * DEGREES_PER_SEMICIRCLE if lat is not None else None,
            'longitude': lon * DEGREES_PER_SEMICIRCLE if lon is not None else None,
            'elevation': elevation,
            'heart_rate': values.get('heart_rate'),
        })
    return rows


def read_recording(filename):
    """Parse a GPX or FIT file (optionally gzipped) into one DataFrame.

    Columns: timestamp (UTC), latitude, longitude, elevation, heart_rate.
    Returns None for unsupported file types; raises on missing or corrupt files.
    """
    name = str(filename).lower()
    if name.endswith(('.gpx', '.gpx.gz')):
        rows = read_gpx(filename)
    elif name.endswith(('.fit', '.fit.gz')):
        rows = read_fit(filename)
    else:
        return None

    df = pd.DataFrame(rows, columns=COLUMNS)
    df['timestamp'] = parse_utc(df['timestamp'])
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    return df.dropna(subset=['timestamp']).reset_index(drop=True)


def first_coords(recording):
    """First plausible GPS coordinate in an already-parsed recording."""
    if recording is None or recording.empty:
        return None, None
    gps = recording.dropna(subset=['latitude', 'longitude'])
    gps = gps[
        gps['latitude'].between(-90, 90)
        & gps['longitude'].between(-180, 180)
        & ~((gps['latitude'] == 0) & (gps['longitude'] == 0))    # (0, 0) = no fix
    ]
    if gps.empty:
        return None, None
    first = gps.iloc[0]
    return float(first['latitude']), float(first['longitude'])
