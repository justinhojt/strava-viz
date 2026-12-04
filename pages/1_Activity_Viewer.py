import logging

import pandas as pd
import streamlit as st

import config
from utils.data_loader import get_summary, load_recording
from utils.functions import format_clock
from utils.plots import plot_ele_series, plot_hr_series, plot_hr_zones
from utils.ui import get_theme, metric_card, setup_page

log = logging.getLogger(__name__)


def optional_metric(value, format_string):
    '''Format a metric value or return a placeholder when the value is missing'''
    return format_string.format(value) if pd.notna(value) else '—'


def prepare_series(recorded):
    '''Clean recording timestamps and calculate elapsed time and recording segments'''
    series = recorded.copy()

    if 'timestamp' not in series:
        return series.iloc[:0]

    series['timestamp'] = pd.to_datetime(series['timestamp'], errors='coerce', utc=True)
    series = series.dropna(subset=['timestamp']).sort_values('timestamp', kind='stable')
    gap_seconds = series['timestamp'].diff().dt.total_seconds()
    series['gap_start'] = gap_seconds.gt(config.MAX_GAP_SECONDS)
    series['segment_id'] = series['gap_start'].cumsum()
    series['Elapsed seconds'] = (series['timestamp'] - series['timestamp'].min()).dt.total_seconds()
    series['Elapsed'] = series['Elapsed seconds'].map(format_clock)

    for field in ('heart_rate', 'elevation'):
        if field in series:
            series[field] = pd.to_numeric(series[field], errors='coerce')

    return series


def load_series(filename):
    '''Load and prepare an activity recording or return a notice when it is unavailable'''
    try:
        recorded = load_recording(filename)
    except FileNotFoundError:
        return None, 'The activity file is not available here, so only summary metrics are shown.'
    except Exception:
        log.warning('Could not read %s', filename, exc_info=True)
        return None, 'The activity file could not be read, so only summary metrics are shown.'

    if recorded is None:
        return None, 'This session needs a GPX or FIT activity file to show charts.'
    if recorded.empty:
        return None, 'The activity file contains no recorded samples.'

    return prepare_series(recorded), None


def zone_bands_and_minutes(series):
    '''Calculate heart rate zone boundaries and minutes spent in each zone'''
    labels = list(config.HR_ZONE_LABELS)
    edges = [pct * config.DEFAULT_HR_MAX for pct in config.HR_ZONE_PCT_BOUNDARIES]
    bands = pd.DataFrame({'Zone': labels, 'Lower': edges[:-1], 'Upper': edges[1:]})

    zone = pd.cut(series['heart_rate'], bins=edges, labels=labels)
    gap_seconds = (
        series['timestamp'].diff().dt.total_seconds().fillna(1).clip(upper=config.MAX_GAP_SECONDS)
    )
    minutes = (
        gap_seconds.groupby(zone, observed=False).sum().div(60)
        .rename_axis('Zone').reset_index(name='Minutes')
    )

    return labels, bands, minutes


def build_metrics(session, selected_type, trimp):
    '''Build formatted session metrics and determine the number of display columns'''
    moving = session['Moving Time']
    distance = session['Distance']
    moving_label = format_clock(moving) if pd.notna(moving) else '—'

    hr_metrics = [
        ('Average heart rate', optional_metric(session['Average Heart Rate'], '{:.0f} bpm')),
        ('Maximum heart rate', optional_metric(session['Max Heart Rate'], '{:.0f} bpm')),
        ('Training load', optional_metric(trimp, '{:.2f}')),
    ]

    if selected_type in config.STRENGTH_TYPES:
        return [('Moving time', moving_label), *hr_metrics], 2

    swim = selected_type == 'Swim'
    pace_distance = 100 if swim else 1000
    pace = (
        format_clock(moving * pace_distance / distance)
        if pd.notna(moving) and pd.notna(distance) and distance > 0 else '—'
    )
    distance_label = (
        optional_metric(distance, '{:,.0f} m') if swim
        else optional_metric(distance / 1000, '{:,.2f} km')
    )

    return [
        ('Distance', distance_label),
        ('Moving time', moving_label),
        ('Pace (min/100 m)' if swim else 'Pace (min/km)', pace),
        *hr_metrics,
    ], 3


setup_page()
theme = get_theme()

summary = get_summary()
activity_types = summary['Activity Type'].dropna().unique() if not summary.empty else []

if len(activity_types) == 0:
    st.info('No activities are available.')
    st.stop()

st.sidebar.header('Activity filter')
selected_type = st.sidebar.selectbox('Activity type', activity_types)
sessions = summary[summary['Activity Type'] == selected_type].reset_index(drop=True)

dates = sessions['Activity Date']
names = sessions['Activity Name'].fillna('Untitled activity')
choices = dates.dt.strftime('%Y-%m-%d').fillna('Date unavailable') + ' · ' + names

duplicate = choices.duplicated(keep=False)
if duplicate.any():
    # Number duplicate labels to distinguish sessions with the same date and name
    occurrence = choices.groupby(choices, sort=False).cumcount() + 1
    choices.loc[duplicate] += ' (' + occurrence.loc[duplicate].astype(str) + ')'

selected = st.sidebar.selectbox(
    'Session', range(len(sessions)), format_func=choices.iloc.__getitem__,
)
session = sessions.iloc[selected]
date, name = dates.iloc[selected], names.iloc[selected]
st.title(f'{name}, {date.day} {date:%b %Y}' if pd.notna(date) else name)

with st.spinner('Loading session data…'):
    series, notice = load_series(session['Filename'])

if notice:
    st.info(notice)

has_hr = series is not None and 'heart_rate' in series and series['heart_rate'].notna().any()
has_elevation = series is not None and 'elevation' in series and series['elevation'].notna().any()

# Use the same saved TRIMP as page 3 and treat missing or zero values as unavailable
trimp = session.get('trimp')
trimp = trimp if pd.notna(trimp) and trimp > 0 else None
metrics, metric_columns = build_metrics(session, selected_type, trimp)

kpis, time_in_zones = st.columns(2, gap='small')

with metric_card(kpis, 'Session metrics'):
    columns = st.columns(metric_columns)
    for i, (label, value) in enumerate(metrics):
        columns[i % metric_columns].metric(label, value)

with metric_card(time_in_zones, 'Time in heart rate zones'):
    if has_hr:
        labels, bands, zone_minutes = zone_bands_and_minutes(series)
        st.altair_chart(plot_hr_zones(zone_minutes, labels, theme=theme), width='stretch')
    else:
        st.caption('No timed heart rate data for this session.')

if has_hr:
    st.header('Heart rate')
    st.altair_chart(plot_hr_series(series, bands=bands, theme=theme), width='stretch')

if has_elevation:
    st.header('Elevation')
    st.altair_chart(plot_ele_series(series, theme=theme), width='stretch')
