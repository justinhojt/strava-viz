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
    '''Convert timestamp values to timezone aware UTC datetimes'''
    return pd.to_datetime(values, format='mixed', errors='coerce', utc=True)


def open_activity(filename, mode, **kwargs):
    '''Open an activity file from the data folder with support for gzip compression'''
    path = os.path.join(config.DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')
    opener = gzip.open if path.lower().endswith('.gz') else open
    return opener(path, mode, **kwargs)


def gpx_heart_rate(extensions):
    '''Extract the first valid heart rate value from GPX extensions'''
    for extension in extensions:
        for element in extension.iter():
            if element.tag.rsplit('}', 1)[-1].lower() in ('hr', 'heartrate'):
                try:
                    return int(element.text)
                except (TypeError, ValueError):
                    continue
    return None


def read_gpx(filename):
    '''Extract timestamps coordinates elevation and heart rate from a GPX file'''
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
    '''Extract timestamps coordinates elevation and heart rate from a FIT file'''
    rows = []
    # Read into memory so parsing does not depend on an open file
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
    '''Parse a GPX or FIT recording into a DataFrame with UTC timestamps and numeric activity data'''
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
    '''Return the first valid GPS coordinates from a parsed recording'''
    if recording is None or recording.empty:
        return None, None
    gps = recording.dropna(subset=['latitude', 'longitude'])
    gps = gps[
        gps['latitude'].between(-90, 90)
        & gps['longitude'].between(-180, 180)
        & ~((gps['latitude'] == 0) & (gps['longitude'] == 0))    # Zero latitude and longitude indicate no GPS fix
    ]
    if gps.empty:
        return None, None
    first = gps.iloc[0]
    return float(first['latitude']), float(first['longitude'])
