import math
from itertools import cycle

import altair as alt
import pandas as pd

import config

H = config.CHART_HEIGHT
CLUSTER = 'cluster_name'


def style_chart(chart, theme, *, height, legend_orient='bottom'):
    font = config.CHART_FONT
    direction = 'vertical' if legend_orient in ('left', 'right') else 'horizontal'
    return (
        chart.properties(height=height)
        .configure(font=font)
        .configure_axis(
            labelFont=font, titleFont=font, labelColor=theme['text'],
            titleColor=theme['text'], labelFontSize=12, titleFontSize=12,
            gridColor=theme['grid'], tickColor=theme['grid'], domain=False,
        )
        .configure_legend(
            labelFont=font, labelColor=theme['text'], labelFontSize=12,
            orient=legend_orient, direction=direction,
        )
        .configure_view(stroke=None)
    )


# ---------- Home ----------
def plot_donut(df, *, theme):
    counts = (
        df['Activity Type'].astype('string').fillna('Unspecified').value_counts()
        .rename_axis('activity')
        .reset_index(name='activities')
    )
    total = counts['activities'].sum()
    counts['share'] = counts['activities'] / total
    counts['slice_order'] = range(len(counts))
    counts['slice_label'] = counts['share'].map(
        lambda share: f'{share:.0%}' if share >= 0.07 else ''
    )
    counts['legend_label'] = [
        f'{activity} · {share:.1%}'
        for activity, share in zip(counts['activity'], counts['share'])
    ]

    colors = config.ACTIVITY_MIX_COLORS.copy()
    extra_colors = cycle(config.ACTIVITY_MIX_EXTRA_COLORS)
    for activity in sorted(set(counts['activity']) - colors.keys()):
        colors[activity] = next(extra_colors)

    base = alt.Chart(counts).encode(
        theta=alt.Theta('activities:Q').stack(True),
        order=alt.Order('slice_order:Q', sort='ascending'),
        detail='activity:N',
    )
    arcs = base.mark_arc(
        innerRadius=46, outerRadius=68, padAngle=0.025, strokeWidth=0,
    ).encode(
        color=alt.Color(
            'legend_label:N',
            scale=alt.Scale(
                domain=counts['legend_label'].tolist(),
                range=counts['activity'].map(colors).tolist(),
            ),
            legend=alt.Legend(
                title=None, orient='right', direction='vertical', labelLimit=190,
            ),
        ),
        tooltip=[
            alt.Tooltip('activity:N', title='Activity'),
            alt.Tooltip('activities:Q', title='Activities', format=',d'),
            alt.Tooltip('share:Q', title='Share', format='.1%'),
        ],
    )
    labels = base.mark_text(radius=83, size=11, color=theme['text']).encode(
        text='slice_label:N',
    )

    center = alt.Chart(pd.DataFrame({'total': [f'{total:,}']}))
    count = center.mark_text(
        dy=-8, size=25, fontWeight=600, color=theme['text'],
    ).encode(text='total:N')
    caption = center.mark_text(dy=13, size=11, color=theme['muted']).encode(
        text=alt.value('activities'),
    )
    return style_chart(
        alt.layer(arcs, labels, count, caption), theme, height=H['compact'],
    )


def plot_monthly_distance(distance_runs, months, *, theme):
    """`distance_runs` needs: Activity Date, distance_km."""
    monthly = (
        distance_runs.assign(
            month=distance_runs['Activity Date'].dt.to_period('M').dt.to_timestamp(),
        )
        .groupby('month')['distance_km']
        .sum()
        .reindex(months, fill_value=0)
        .rename_axis('month')
        .reset_index()
    )
    chart = alt.Chart(monthly).mark_bar(
        color=config.ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3,
    ).encode(
        x=alt.X(
            'yearmonth(month):T', title=None,
            axis=alt.Axis(format='%b %y', tickCount=6, labelOverlap='greedy', grid=False),
        ),
        y=alt.Y('distance_km:Q', title='km', axis=alt.Axis(tickCount=4)),
        tooltip=[
            alt.Tooltip('month:T', title='Month', format='%b %Y'),
            alt.Tooltip('distance_km:Q', title='Distance (km)', format=',.1f'),
        ],
    )
    return style_chart(chart, theme, height=H['compact'])


# ---------- Activity viewer ----------
def _elapsed_axis(duration):
    if duration < 60:
        step = max(1, math.ceil(duration / 5))
    elif duration < 300:
        step = 60
    elif duration <= 2700:
        step = 300
    else:
        step = 600 * math.ceil(duration / 7200)

    return alt.Axis(
        values=list(range(0, int(duration) + 1, step)),
        labelExpr="floor(datum.value / 60) + ':' + format(datum.value % 60, '02d')",
        labelPadding=8,
        grid=False,
    )


def _hr_zone_color(labels):
    return alt.Color(
        'zone:N',
        scale=alt.Scale(domain=list(labels), range=list(config.HR_ZONE_COLORS)),
        legend=None,
    )


def _plot_activity_series(data, metric, unit, *, theme, bands=None):
    """Draw recorded segments and dotted connections across gaps.

    `data` needs: elapsed_seconds, elapsed, and `metric`; optionally segment_id.
    `bands` needs: zone, lower, upper.
    """
    data = data.sort_values('elapsed_seconds', kind='stable')
    segments = (
        data['segment_id'] if 'segment_id' in data
        else data['elapsed_seconds'].diff().gt(config.MAX_GAP_SECONDS).cumsum()
    )
    # A sensor can miss readings even while the recording itself continues.
    samples = data[['elapsed_seconds', 'elapsed', metric]].assign(
        plot_segment=segments + data[metric].isna().cumsum(),
    ).dropna(subset=[metric])
    previous_segment = samples['plot_segment'].shift()
    bridges = samples.assign(
        previous_seconds=samples['elapsed_seconds'].shift(),
        previous_value=samples[metric].shift(),
    ).loc[previous_segment.notna() & samples['plot_segment'].ne(previous_segment)]

    duration = max(1, float(data['elapsed_seconds'].max()))
    x = alt.X(
        'elapsed_seconds:Q',
        title='Elapsed time (m:ss)',
        scale=alt.Scale(domain=[0, duration], nice=False),
        axis=_elapsed_axis(duration),
    )

    y_scale = alt.Scale(zero=False)
    if bands is not None and not samples.empty:
        low = max(0, math.floor((samples[metric].min() - 4) / 5) * 5)
        high = math.ceil((samples[metric].max() + 4) / 5) * 5
        y_scale = alt.Scale(domain=[low, high], nice=False)
        visible = bands.assign(
            lower=bands['lower'].clip(lower=low),
            upper=bands['upper'].clip(upper=high),
        )
        visible = visible.loc[visible['lower'] < visible['upper']]

    y = alt.Y(
        f'{metric}:Q', title=unit, scale=y_scale,
        axis=alt.Axis(tickCount=5, grid=True),
    )
    dotted = alt.Chart(bridges).mark_rule(
        color=theme['text'], strokeWidth=2.1, strokeDash=[1, 5],
        strokeCap='round', clip=True,
    ).encode(x=x, x2='previous_seconds:Q', y=y, y2='previous_value:Q')

    solid = alt.Chart(samples).mark_line(
        color=theme['text'], strokeWidth=2.1, clip=True,
    ).encode(
        x=x,
        y=y,
        detail='plot_segment:N',
        tooltip=[
            alt.Tooltip('elapsed:N', title='Elapsed'),
            alt.Tooltip(f'{metric}:Q', title=unit, format='.0f'),
        ],
    )
    if bands is None or samples.empty:
        return style_chart(dotted + solid, theme, height=H['standard'])

    shading = alt.Chart(visible).mark_rect(opacity=0.15).encode(
        x=alt.value(0),
        x2=alt.value('width'),
        y=alt.Y('lower:Q', scale=y_scale, title=unit),
        y2='upper:Q',
        color=_hr_zone_color(config.HR_ZONE_LABELS),
    )
    return style_chart(shading + dotted + solid, theme, height=H['standard'])


def plot_hr_series(df, *, theme, bands=None):
    return _plot_activity_series(
        df, 'heart_rate', 'Heart rate (bpm)', theme=theme, bands=bands,
    )


def plot_ele_series(df, *, theme):
    return _plot_activity_series(df, 'elevation', 'Elevation (m)', theme=theme)


def plot_hr_zones(zone_counts, labels, *, theme):
    """`zone_counts` needs: zone, minutes."""
    zones = zone_counts.assign(
        label=zone_counts['minutes'].map(lambda minutes: f'{minutes:.1f} min'),
    )
    base = alt.Chart(zones).encode(
        y=alt.Y('zone:N', sort=labels,
                axis=alt.Axis(title=None, ticks=False, domain=False, labelPadding=8)),
        x=alt.X('minutes:Q', axis=None,
                scale=alt.Scale(domain=[0, max(1, zones['minutes'].max() * 1.28)], nice=False)),
    )
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=_hr_zone_color(labels),
        tooltip=[
            alt.Tooltip('zone:N', title='Zone'),
            alt.Tooltip('minutes:Q', title='Minutes', format='.2f'),
        ],
    )
    values = base.mark_text(
        align='left', baseline='middle', dx=6, size=12, color=theme['text'],
    ).encode(text='label:N')
    return style_chart(bars + values, theme, height=H['zone_row'] * len(labels))


# ---------- Aerobic efficiency ----------
def plot_aero(runs, *, theme):
    """`runs` needs: run_time, aero_ratio, rolling_ratio."""
    average_label = f'{config.BASELINE_LABEL} average'
    trend = (
        runs.sort_values('run_time', kind='stable')
        .drop_duplicates('run_time', keep='last')
    )

    series = alt.Color(
        'series:N',
        scale=alt.Scale(
            domain=['Individual run', average_label],
            range=[theme['muted'], config.ACCENT],
        ),
        legend=alt.Legend(title=None),
    )
    x = alt.X('run_time:T', title=None,
              axis=alt.Axis(format='%b %Y', tickCount=7, labelAngle=0, grid=False))
    y_axis = alt.Axis(titleAngle=0, titleAlign='left', titleX=0, titleY=-10)
    scale = alt.Scale(zero=False)

    points = (
        alt.Chart(runs)
        .transform_calculate(series="'Individual run'")
        .mark_circle(size=32, opacity=0.45)
        .encode(
            x=x,
            y=alt.Y('aero_ratio:Q', title='Efficiency ratio', scale=scale, axis=y_axis),
            color=series,
            tooltip=[
                alt.Tooltip('run_time:T', title='Run date', format='%d %b %Y'),
                alt.Tooltip('aero_ratio:Q', title='Efficiency ratio', format='.2f'),
            ],
        )
    )
    average = (
        alt.Chart(trend)
        .transform_calculate(series=f"'{average_label}'")
        .mark_line(strokeWidth=2.8, point=alt.OverlayMarkDef(size=13, filled=True))
        .encode(
            x=x,
            y=alt.Y('rolling_ratio:Q', title='Efficiency ratio', scale=scale, axis=y_axis),
            color=series,
            tooltip=[
                alt.Tooltip('run_time:T', title='Run date', format='%d %b %Y'),
                alt.Tooltip('rolling_ratio:Q', title=average_label, format='.2f'),
            ],
        )
    )
    return style_chart(points + average, theme, height=H['tall'])


def plot_prediction_error(mean_mae, *, theme):
    """`mean_mae` is a Series of MAE (bpm) indexed by model name."""
    errors = mean_mae.rename_axis('model').reset_index(name='mae')
    errors['label'] = errors['mae'].map('{:.2f}'.format)
    displayed = errors['mae'].round(2)
    errors['lowest_error'] = displayed.eq(displayed.min())

    # Reserve room for the longest label, so nothing is truncated
    label_width = errors['model'].str.len().max() * 6.5 + 8

    base = alt.Chart(errors).encode(
        y=alt.Y(
            'model:N', sort=errors['model'].tolist(),
            axis=alt.Axis(
                title=None, ticks=False, domain=False,
                labelAlign='left', labelPadding=label_width, labelLimit=0,
            ),
        ),
        x=alt.X('mae:Q', axis=None,
                scale=alt.Scale(domain=[0, max(1, errors['mae'].max() * 1.18)], nice=False)),
    )
    bars = base.mark_bar(size=23, cornerRadiusEnd=4).encode(
        color=alt.condition(
            alt.datum.lowest_error, alt.value(config.ACCENT), alt.value(theme['muted']),
        ),
        tooltip=[
            alt.Tooltip('model:N', title='Model'),
            alt.Tooltip('mae:Q', title='MAE (bpm)', format='.2f'),
        ],
    )
    labels = base.mark_text(align='left', dx=6, color=theme['text'], size=12).encode(
        text='label:N',
    )
    return style_chart(bars + labels, theme, height=H['standard'])


def plot_heat_effect(heat_index, adjusted_bpm, fitted_bpm, *, theme):
    points = pd.DataFrame({
        'heat_index': heat_index.to_numpy(),
        'heart_rate': adjusted_bpm.to_numpy(),
    })
    fitted = pd.DataFrame({
        'heat_index': heat_index.to_numpy(),
        'heart_rate': fitted_bpm.to_numpy(),
    }).sort_values('heat_index')

    x = alt.X('heat_index:Q', title='Heat index (°HI)', scale=alt.Scale(zero=False),
              axis=alt.Axis(tickCount=5, grid=False))
    y = alt.Y('heart_rate:Q', title='Heart rate (bpm)', scale=alt.Scale(zero=False))

    dots = alt.Chart(points).mark_circle(
        color=theme['muted'], opacity=0.55, size=35,
    ).encode(
        x=x, y=y,
        tooltip=[
            alt.Tooltip('heat_index:Q', title='Heat index', format='.2f'),
            alt.Tooltip('heart_rate:Q', title='Adjusted heart rate (bpm)', format='.2f'),
        ],
    )
    line = alt.Chart(fitted).mark_line(color=config.ACCENT, strokeWidth=2.5).encode(x=x, y=y)
    return style_chart(dots + line, theme, height=H['standard'])


# ---------- Fitness, fatigue & form ----------
LOAD_LABELS = {'ctl': 'Fitness (CTL)', 'atl': 'Fatigue (ATL)'}


def _load_date_axis():
    return alt.X(
        'date:T', title=None,
        axis=alt.Axis(format='%d %b %y', tickCount=7, labelOverlap='greedy', grid=False),
    )


def _date_marker(selected_date, x, theme):
    return alt.Chart(pd.DataFrame({'date': [pd.Timestamp(selected_date)]})).mark_rule(
        color=theme['text'], strokeDash=[4, 4], strokeWidth=1.5, opacity=0.7,
    ).encode(x=x)


def plot_fitness_fatigue(days, selected_date=None, *, theme):
    """`days` needs: date, ctl, atl."""
    data = days[['date', *LOAD_LABELS]].melt(
        id_vars='date', var_name='metric', value_name='load',
    )
    data['metric'] = data['metric'].map(LOAD_LABELS)

    x = _load_date_axis()
    line = alt.Chart(data).mark_line(strokeWidth=2.4, point=len(days) == 1).encode(
        x=x,
        y=alt.Y('load:Q', title='Training load'),
        color=alt.Color(
            'metric:N', title=None,
            scale=alt.Scale(domain=list(LOAD_LABELS.values()), range=list(config.LOAD_LINE_COLORS)),
        ),
        tooltip=[
            alt.Tooltip('date:T', title='Date', format='%d %b %Y'),
            alt.Tooltip('metric:N', title='Metric'),
            alt.Tooltip('load:Q', title='Load', format='.2f'),
        ],
    )
    if selected_date is not None:
        line = line + _date_marker(selected_date, x, theme)
    return style_chart(line, theme, height=H['tall'])


def plot_tsb_zones(days, selected_date=None, *, theme):
    """`days` needs: date, tsb."""
    data = days[['date', 'tsb']]
    values = data['tsb'].dropna()

    zones = config.TSB_ZONES
    balance = zones[-1].lower    # the line between "maintenance" and "fresh"
    low = high = balance
    if not values.empty:
        low, high = min(values.min(), balance), max(values.max(), balance)
    padding = max(2, (high - low) * 0.08)
    low, high = low - padding, high + padding
    scale = alt.Scale(domain=[low, high], nice=False, zero=False)

    bands = pd.DataFrame([
        {'zone': z.label, 'lower': max(low, z.lower), 'upper': min(high, z.upper)}
        for z in zones
    ])
    bands = bands.loc[bands['lower'] < bands['upper']]

    shading = alt.Chart(bands).mark_rect(opacity=0.30).encode(
        x=alt.value(0),
        x2=alt.value('width'),
        y=alt.Y('lower:Q', title='Training stress balance', scale=scale),
        y2='upper:Q',
        color=alt.Color(
            'zone:N', title=None,
            scale=alt.Scale(domain=[z.label for z in zones], range=[z.color for z in zones]),
            legend=alt.Legend(symbolType='square', symbolOpacity=1, columns=2),
        ),
    )

    x = _load_date_axis()
    trace = alt.Chart(data).mark_line(
        color=theme['text'], strokeWidth=2.6, point=len(values) == 1,
    ).encode(
        x=x,
        y=alt.Y('tsb:Q', title='Training stress balance', scale=scale),
        tooltip=[
            alt.Tooltip('date:T', title='Date', format='%d %b %Y'),
            alt.Tooltip('tsb:Q', title='Form (TSB)', format='.2f'),
        ],
    )
    chart = shading
    if selected_date is not None:
        chart = chart + _date_marker(selected_date, x, theme)
    return style_chart(chart + trace, theme, height=H['tall'])


# ---------- Run clusters ----------
def plot_cluster_efficiency(points, colors, *, theme):
    """`points` needs: run_time, aero_ratio, rolling_ratio, cluster_name."""
    average_label = f'{config.BASELINE_LABEL} average'
    trend = (
        points.sort_values('run_time', kind='stable')
        .drop_duplicates([CLUSTER, 'run_time'], keep='last')
    )

    active = set(points[CLUSTER])
    names = [name for name in colors if name in active]
    color = alt.Color(
        f'{CLUSTER}:N', title=None,
        scale=alt.Scale(domain=names, range=[colors[name] for name in names]),
        legend=alt.Legend(symbolType='square', symbolOpacity=1),
    )
    x = alt.X('run_time:T', title=None,
              axis=alt.Axis(format='%b %Y', tickCount=7, labelAngle=0,
                            labelOverlap='greedy', grid=False))
    y_scale = alt.Scale(zero=False)

    dots = alt.Chart(points).mark_circle(size=33, opacity=0.40).encode(
        x=x,
        y=alt.Y('aero_ratio:Q', title='Efficiency ratio', scale=y_scale),
        color=color,
        tooltip=[
            alt.Tooltip('run_time:T', title='Run date', format='%d %b %Y'),
            alt.Tooltip(f'{CLUSTER}:N', title='Cluster'),
            alt.Tooltip('aero_ratio:Q', title='Efficiency ratio', format='.2f'),
        ],
    )
    lines = alt.Chart(trend).mark_line(strokeWidth=2.6).encode(
        x=x,
        y=alt.Y('rolling_ratio:Q', title='Efficiency ratio', scale=y_scale),
        color=color,
        tooltip=[
            alt.Tooltip('run_time:T', title='Run date', format='%d %b %Y'),
            alt.Tooltip(f'{CLUSTER}:N', title='Cluster'),
            alt.Tooltip('rolling_ratio:Q', title=average_label, format='.2f'),
        ],
    )
    return style_chart(dots + lines, theme, height=H['tall'])


def plot_silhouette(scores, best_k, *, theme):
    base = alt.Chart(scores).encode(
        x=alt.X(
            'k:Q', title='Number of clusters (k)',
            scale=alt.Scale(domain=[scores['k'].min() - 0.5, scores['k'].max() + 0.5], nice=False),
            axis=alt.Axis(values=scores['k'].tolist(), format='d', grid=False),
        ),
        y=alt.Y('score:Q', title='Silhouette score', scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('k:Q', title='k', format='d'),
            alt.Tooltip('score:Q', title='Silhouette score', format='.3f'),
        ],
    )
    line = base.mark_line(color=config.CHART_SECONDARY, point=True)
    best = base.transform_filter(alt.datum.k == best_k)
    point = best.mark_circle(color=config.ACCENT, size=120, opacity=1)
    label = best.mark_text(dy=-15, color=theme['text'], size=12).encode(
        text=alt.value(f'Best k = {best_k}'),
    )
    chart = (line + point + label).properties(padding={'top': 20})
    return style_chart(chart, theme, height=H['standard'])
