from html import escape
from itertools import cycle

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from utils.data_loader import get_summary
from utils.functions import get_steady_runs, name_clusters, rolling_average
from utils.plots import plot_cluster_efficiency, plot_silhouette
from utils.ui import setup_page, styled_table, get_theme

PACE = 'Average Grade Adjusted Pace'
CLUSTER = 'Cluster Name'
FEATURES = ['distance_km', PACE, 'hrr']


# Fits K-means for every k and keeps the silhouette score of each valid fit
@st.cache_data(show_spinner=False)
def score_clusters(X, max_k):
    assignments, scores = {}, []
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        if len(np.unique(labels)) == k:    # skip fits where a cluster ended up empty
            assignments[k] = labels
            scores.append({'k': k, 'score': silhouette_score(X, labels)})
    return assignments, pd.DataFrame(scores)


# % change in mean efficiency: last N days vs the N days before, per cluster
def recent_change(points):
    window = pd.Timedelta(days=config.CLUSTER_RECENT_DAYS)
    cutoff = points['run_time'].max() - window
    recent = points[points['run_time'] > cutoff]
    previous = points[(points['run_time'] > cutoff - window) & (points['run_time'] <= cutoff)]

    recent_stats = recent.groupby(CLUSTER)['aero_ratio'].agg(['mean', 'size'])
    previous_stats = previous.groupby(CLUSTER)['aero_ratio'].agg(['mean', 'size'])
    both = recent_stats.join(previous_stats, lsuffix='_recent', rsuffix='_previous', how='inner')
    min_runs = config.CLUSTER_MIN_RUNS_PER_WINDOW
    both = both[(both['size_recent'] >= min_runs) & (both['size_previous'] >= min_runs)]
    return (both['mean_recent'] / both['mean_previous'] - 1) * 100


setup_page()
theme = get_theme()

st.title('Run Clusters')
st.caption('Steady-state runs grouped by distance, grade-adjusted pace, and heart-rate reserve.')

summary_df = get_summary()
if summary_df.empty:
    st.info('No activities are available.')
    st.stop()

# ---------- Prepare runs ----------
runs = get_steady_runs(summary_df)    # adds hrr, aero_ratio, distance_km

if len(runs) < config.KMEANS_MIN_RUNS:
    st.info(
        f'Need at least {config.KMEANS_MIN_RUNS} steady-state runs to cluster. '
        f'{len(runs)} qualify.'
    )
    st.stop()

# ---------- Scale, then cluster for every k ----------
# Scaling puts km, pace and %HRR on the same footing so no feature dominates
X = StandardScaler().fit_transform(runs[FEATURES])
max_k = min(config.KMEANS_MAX_K, len(runs) - 1)
assignments, scores_df = score_clusters(X, max_k)

if scores_df.empty:
    st.info('The qualifying runs have too little variation to form distinct clusters.')
    st.stop()

best_k = int(scores_df.loc[scores_df['score'].idxmax(), 'k'])
k = st.segmented_control(
    'Number of clusters', list(assignments), default=best_k,
) or best_k

runs['Cluster'] = assignments[k]
runs[CLUSTER] = runs['Cluster'].map(name_clusters(runs))
runs['run_time'] = runs['Activity Date']

# ---------- Cluster profiles ----------
profiles = (
    runs.groupby(CLUSTER)
    .agg(
        Runs=('Cluster', 'size'),
        **{
            'Distance (km)': ('distance_km', 'mean'),
            'Avg HR (bpm)': ('Average Heart Rate', 'mean'),
            'Efficiency ratio': ('aero_ratio', 'mean'),
        },
    )
    .sort_values('Distance (km)')
    .reset_index()
)
profiles.insert(2, 'Share of runs', profiles['Runs'] / len(runs))

# Same colour per cluster in the table order and in the chart
colors = dict(zip(profiles[CLUSTER], cycle(config.CHART_CATEGORICAL_COLORS)))

st.header('Cluster profiles')
table = profiles.assign(**{CLUSTER: profiles[CLUSTER].map(escape)})
formats = {
    'Runs': '{:,.0f}',
    'Share of runs': '{:.0%}',
    'Distance (km)': '{:.2f}',
    'Avg HR (bpm)': '{:.0f}',
    'Efficiency ratio': '{:.2f}',
}
with st.container(border=True):
    st.html(styled_table(table, formats, theme))
st.caption(
    '"Easy" and "hard" are relative to your own median effort. Heart-rate reserve is '
    'one of the clustering inputs, so the labels are partly defined by heart rate itself.'
)

# ---------- Efficiency over time ----------
st.header('Efficiency over time by cluster')
points = runs[['run_time', CLUSTER, 'aero_ratio']].dropna()

if points.empty:
    st.info('No clustered runs have both a date and an efficiency value.')
else:
    focus = st.selectbox('Highlight cluster', ['All clusters', *profiles[CLUSTER]])
    shown = (points if focus == 'All clusters' else points[points[CLUSTER] == focus]).copy()
    shown['rolling_ratio'] = rolling_average(shown, 'aero_ratio', 'run_time', group_col=CLUSTER)

    change = recent_change(shown)
    days = config.CLUSTER_RECENT_DAYS
    if change.empty:
        st.write(
            f'A recent comparison needs at least {config.CLUSTER_MIN_RUNS_PER_WINDOW} runs '
            f'per cluster in each {days}-day window.'
        )
    else:
        st.write(
            f'Mean efficiency, last {days} days vs the {days} days before: '
            + ', '.join(f'**{name}** {value:+.1f}%' for name, value in change.items())
        )

    st.altair_chart(
        plot_cluster_efficiency(shown, colors, theme=theme), width='stretch',
    )
    st.caption(
        'Dots are individual runs. Lines are f'{config.BASELINE_LABEL}'-day rolling averages per cluster. '
        'Efficiency here is raw and not weather-adjusted, so changes over time, including the '
        f'{days}-day comparison above, may partly reflect hotter or cooler conditions rather than fitness.'
    )

# ---------- Choosing k ----------
with st.expander('Choosing k'):
    st.altair_chart(plot_silhouette(scores_df, best_k, theme=theme), width='stretch')
    st.caption(
        'Higher silhouette scores mean tighter, better-separated clusters. '
        f'The best tested score was {scores_df["score"].max():.3f} at k = {best_k}.'
    )
