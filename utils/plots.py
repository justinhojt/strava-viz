import math
from itertools import cycle

import altair as alt
import pandas as pd

import config

HEIGHT = config.CHART_HEIGHT
CLUSTER = 'Cluster Name'


def style_chart(chart, theme, *, height, legend_orient='bottom'):
    '''Apply shared chart styling using the specified theme height and legend orientation'''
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


def plot_donut(df, *, theme):
    '''Plot the distribution of activity types with counts and percentage shares'''
    counts = (
        df['Activity Type'].astype('string').fillna('Unspecified').value_counts()
        .rename_axis('Activity')
        .reset_index(name='Count')
    )
    total = counts['Count'].sum()
    counts['Share'] = counts['Count'] / total
    counts['Order'] = range(len(counts))
    counts['Slice label'] = counts['Share'].map(
        lambda share: f'{share:.0%}' if share >= 0.07 else ''
    )
    counts['Legend'] = [
        f'{activity} · {share:.1%}'
        for activity, share in zip(counts['Activity'], counts['Share'])
    ]

    colors = config.ACTIVITY_MIX_COLORS.copy()
    extra_colors = cycle(config.ACTIVITY_MIX_EXTRA_COLORS)
    for activity in sorted(set(counts['Activity']) - colors.keys()):
        colors[activity] = next(extra_colors)

    base = alt.Chart(counts).encode(
        theta=alt.Theta('Count:Q').stack(True),
        order=alt.Order('Order:Q', sort='ascending'),
        detail='Activity:N',
    )
    arcs = base.mark_arc(
        innerRadius=46, outerRadius=68, padAngle=0.025, strokeWidth=0,
    ).encode(
        color=alt.Color(
            'Legend:N',
            scale=alt.Scale(
                domain=counts['Legend'].tolist(),
                range=counts['Activity'].map(colors).tolist(),
            ),
            legend=alt.Legend(
                title=None, orient='right', direction='vertical', labelLimit=190,
            ),
        ),
        tooltip=[
            alt.Tooltip('Activity:N'),
            alt.Tooltip('Count:Q', title='Activities', format=',d'),
            alt.Tooltip('Share:Q', format='.1%'),
        ],
    )
    labels = base.mark_text(radius=83, size=11, color=theme['text']).encode(
        text='Slice label:N',
    )

    center = alt.Chart(pd.DataFrame({'Total': [f'{total:,}']}))
    count = center.mark_text(
        dy=-8, size=25, fontWeight=600, color=theme['text'],
    ).encode(text='Total:N')
    caption = center.mark_text(dy=13, size=11, color=theme['muted']).encode(
        text=alt.value('activities'),
    )
    return style_chart(
        alt.layer(arcs, labels, count, caption), theme, height=HEIGHT['compact'],
    )


def plot_monthly_distance(distance_runs, months, *, theme):
    '''Plot total distance for each month including months without activities'''
    monthly = (
        distance_runs.assign(
            Month=distance_runs['Activity Date'].dt.to_period('M').dt.to_timestamp(),
        )
        .groupby('Month')['Distance km']
        .sum()
        .reindex(months, fill_value=0)
        .rename_axis('Month')
        .reset_index()
    )
    chart = alt.Chart(monthly).mark_bar(
        color=config.ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3,
    ).encode(
        x=alt.X(
            'yearmonth(Month):T', title=None,
            axis=alt.Axis(format='%b %y', tickCount=6, labelOverlap='greedy', grid=False),
        ),
        y=alt.Y('Distance km:Q', title='km', axis=alt.Axis(tickCount=4)),
        tooltip=[
            alt.Tooltip('Month:T', format='%b %Y'),
            alt.Tooltip('Distance km:Q', title='Distance (km)', format=',.1f'),
        ],
    )
    return style_chart(chart, theme, height=HEIGHT['compact'])


def _elapsed_axis(duration):
    '''Create an elapsed time axis with tick intervals based on activity duration'''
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
    '''Create a color encoding for heart rate zones'''
    return alt.Color(
        'Zone:N',
        scale=alt.Scale(domain=list(labels), range=list(config.HR_ZONE_COLORS)),
        legend=None,
    )


def _plot_activity_series(data, metric, unit, *, theme, bands=None):
    '''Plot recorded activity segments with dotted connections across gaps and optional zone shading'''
    data = data.sort_values('Elapsed seconds', kind='stable')
    segments = (
        data['segment_id'] if 'segment_id' in data
        else data['Elapsed seconds'].diff().gt(config.MAX_GAP_SECONDS).cumsum()
    )
    # Missing sensor readings also split continuous recording segments
    samples = data[['Elapsed seconds', 'Elapsed', metric]].assign(
        plot_segment=segments + data[metric].isna().cumsum(),
    ).dropna(subset=[metric])
    previous_segment = samples['plot_segment'].shift()
    bridges = samples.assign(
        previous_seconds=samples['Elapsed seconds'].shift(),
        previous_value=samples[metric].shift(),
    ).loc[previous_segment.notna() & samples['plot_segment'].ne(previous_segment)]

    duration = max(1, float(data['Elapsed seconds'].max()))
    x = alt.X(
        'Elapsed seconds:Q',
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
            Lower=bands['Lower'].clip(lower=low),
            Upper=bands['Upper'].clip(upper=high),
        )
        visible = visible.loc[visible['Lower'] < visible['Upper']]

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
            alt.Tooltip('Elapsed:N'),
            alt.Tooltip(f'{metric}:Q', title=unit, format='.0f'),
        ],
    )
    if bands is None or samples.empty:
        return style_chart(dotted + solid, theme, height=HEIGHT['standard'])

    shading = alt.Chart(visible).mark_rect(opacity=0.15).encode(
        x=alt.value(0),
        x2=alt.value('width'),
        y=alt.Y('Lower:Q', scale=y_scale, title=unit),
        y2='Upper:Q',
        color=_hr_zone_color(config.HR_ZONE_LABELS),
    )
    return style_chart(shading + dotted + solid, theme, height=HEIGHT['standard'])


def plot_hr_series(df, *, theme, bands=None):
    '''Plot heart rate over elapsed time with optional heart rate zone shading'''
    return _plot_activity_series(
        df, 'heart_rate', 'Heart rate (bpm)', theme=theme, bands=bands,
    )


def plot_ele_series(df, *, theme):
    '''Plot elevation over elapsed time'''
    return _plot_activity_series(df, 'elevation', 'Elevation (m)', theme=theme)


def plot_hr_zones(zone_counts, labels, *, theme):
    '''Plot the time spent in each heart rate zone'''
    zones = zone_counts.assign(
        Label=zone_counts['Minutes'].map(lambda minutes: f'{minutes:.1f} min'),
    )
    base = alt.Chart(zones).encode(
        y=alt.Y('Zone:N', sort=labels,
                axis=alt.Axis(title=None, ticks=False, domain=False, labelPadding=8)),
        x=alt.X('Minutes:Q', axis=None,
                scale=alt.Scale(domain=[0, max(1, zones['Minutes'].max() * 1.28)], nice=False)),
    )
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=_hr_zone_color(labels),
        tooltip=[alt.Tooltip('Zone:N'), alt.Tooltip('Minutes:Q', format='.2f')],
    )
    values = base.mark_text(
        align='left', baseline='middle', dx=6, size=12, color=theme['text'],
    ).encode(text='Label:N')
    return style_chart(bars + values, theme, height=30 * len(labels))


def plot_aero(runs, *, theme):
    '''Plot individual run efficiency ratios and their rolling average over time'''
    average_label = f'{config.BASELINE_LABEL} average'
    trend = (
        runs.sort_values('Date', kind='stable')
        .drop_duplicates('Date', keep='last')
    )

    series = alt.Color(
        'Series:N',
        scale=alt.Scale(
            domain=['Individual run', average_label],
            range=[theme['muted'], config.ACCENT],
        ),
        legend=alt.Legend(title=None),
    )
    x = alt.X(
        'Date:T', title=None,
        axis=alt.Axis(
            format='%b %Y', tickCount=7, labelAngle=0, grid=False
        ),
    )
    y_axis = alt.Axis(titleAngle=0, titleAlign='left', titleX=0, titleY=-10)
    scale = alt.Scale(zero=False)

    points = (
        alt.Chart(runs)
        .transform_calculate(Series="'Individual run'")
        .mark_circle(size=32, opacity=0.45)
        .encode(
            x=x,
            y=alt.Y(
                'Efficiency ratio:Q',
                title='Efficiency ratio', scale=scale, axis=y_axis,
            ),
            color=series,
            tooltip=[
                alt.Tooltip('Date:T', title='Run date', format='%d %b %Y'),
                alt.Tooltip('Efficiency ratio:Q', format='.2f'),
            ],
        )
    )
    average = (
        alt.Chart(trend)
        .transform_calculate(Series=f"'{average_label}'")
        .mark_line(strokeWidth=2.8, point=alt.OverlayMarkDef(size=13, filled=True))
        .encode(
            x=x,
            y=alt.Y(
                'Rolling average:Q',
                title='Efficiency ratio', scale=scale, axis=y_axis,
            ),
            color=series,
            tooltip=[
                alt.Tooltip('Date:T', title='Run date', format='%d %b %Y'),
                alt.Tooltip('Rolling average:Q', title=average_label, format='.2f'),
            ],
        )
    )
    return style_chart(points + average, theme, height=HEIGHT['tall'])


def plot_prediction_error(mean_mae, *, theme):
    '''Compare mean absolute prediction errors and highlight the lowest displayed error'''
    errors = mean_mae.rename_axis('Model').reset_index(name='MAE')
    errors['Label'] = errors['MAE'].map('{:.2f}'.format)
    displayed = errors['MAE'].round(2)
    errors['Lowest error'] = displayed.eq(displayed.min())

    # Reserve enough space to prevent truncation of the longest label
    label_width = errors['Model'].str.len().max() * 6.5 + 8

    base = alt.Chart(errors).encode(
        y=alt.Y(
            'Model:N', sort=errors['Model'].tolist(),
            axis=alt.Axis(
                title=None, ticks=False, domain=False,
                labelAlign='left', labelPadding=label_width, labelLimit=0,
            ),
        ),
        x=alt.X('MAE:Q', axis=None,
                scale=alt.Scale(domain=[0, max(1, errors['MAE'].max() * 1.18)], nice=False)),
    )
    bars = base.mark_bar(size=23, cornerRadiusEnd=4).encode(
        color=alt.condition(
            alt.datum['Lowest error'], alt.value(config.ACCENT), alt.value(theme['muted']),
        ),
        tooltip=[alt.Tooltip('Model:N'), alt.Tooltip('MAE:Q', title='MAE (bpm)', format='.2f')],
    )
    labels = base.mark_text(align='left', dx=6, color=theme['text'], size=12).encode(
        text='Label:N',
    )
    return style_chart(bars + labels, theme, height=HEIGHT['standard'])


def plot_heat_effect(heat_index, adjusted_bpm, fitted_bpm, *, theme):
    '''Plot adjusted heart rate and fitted heart rate against heat index'''
    points = pd.DataFrame({
        'Heat index': heat_index.to_numpy(),
        'Heart rate': adjusted_bpm.to_numpy(),
    })
    fitted = pd.DataFrame({
        'Heat index': heat_index.to_numpy(),
        'Heart rate': fitted_bpm.to_numpy(),
    }).sort_values('Heat index')

    x = alt.X('Heat index:Q', title='Heat index (°HI)', scale=alt.Scale(zero=False),
              axis=alt.Axis(tickCount=5, grid=False))
    y = alt.Y('Heart rate:Q', title='Heart rate (bpm)', scale=alt.Scale(zero=False))

    dots = alt.Chart(points).mark_circle(
        color=theme['muted'], opacity=0.55, size=35,
    ).encode(
        x=x, y=y,
        tooltip=[
            alt.Tooltip('Heat index:Q', format='.2f'),
            alt.Tooltip('Heart rate:Q', title='Adjusted heart rate (bpm)', format='.2f'),
        ],
    )
    line = alt.Chart(fitted).mark_line(color=config.ACCENT, strokeWidth=2.5).encode(x=x, y=y)
    return style_chart(dots + line, theme, height=HEIGHT['standard'])


def _load_date_axis():
    '''Create a shared date axis for training load charts'''
    return alt.X(
        'Date:T', title=None,
        axis=alt.Axis(format='%d %b %y', tickCount=7, labelOverlap='greedy', grid=False),
    )


def _date_marker(selected_date, x, theme):
    '''Create a vertical reference line for the selected date'''
    return alt.Chart(pd.DataFrame({'Date': [pd.Timestamp(selected_date)]})).mark_rule(
        color=theme['text'], strokeDash=[4, 4], strokeWidth=1.5, opacity=0.7,
    ).encode(x=x)


def plot_fitness_fatigue(days, selected_date=None, *, theme):
    '''Plot fitness and fatigue over time with an optional selected date marker'''
    metrics = ['Fitness (CTL)', 'Fatigue (ATL)']
    data = (
        days[['Date', 'CTL', 'ATL']]
        .rename(columns={'CTL': metrics[0], 'ATL': metrics[1]})
        .melt(id_vars='Date', var_name='Metric', value_name='Load')
    )
    x = _load_date_axis()
    line = alt.Chart(data).mark_line(strokeWidth=2.4, point=len(days) == 1).encode(
        x=x,
        y=alt.Y('Load:Q', title='Training load'),
        color=alt.Color(
            'Metric:N', title=None,
            scale=alt.Scale(domain=metrics, range=list(config.LOAD_LINE_COLORS)),
        ),
        tooltip=[
            alt.Tooltip('Date:T', format='%d %b %Y'),
            alt.Tooltip('Metric:N'),
            alt.Tooltip('Load:Q', format='.2f'),
        ],
    )
    if selected_date is not None:
        line = line + _date_marker(selected_date, x, theme)
    return style_chart(line, theme, height=HEIGHT['tall'])


def plot_tsb_zones(days, selected_date=None, *, theme):
    '''Plot training stress balance over shaded form zones with an optional selected date marker'''
    data = days[['Date', 'TSB']]
    values = data['TSB'].dropna()

    zones = config.TSB_ZONES
    balance = zones[-1].lower  # Boundary between maintenance and fresh zones
    low = high = balance
    if not values.empty:
        low, high = min(values.min(), balance), max(values.max(), balance)
    padding = max(2, (high - low) * 0.08)
    low, high = low - padding, high + padding
    scale = alt.Scale(domain=[low, high], nice=False, zero=False)

    bands = pd.DataFrame([
        {'Zone': z.label, 'Lower': max(low, z.lower), 'Upper': min(high, z.upper)}
        for z in zones
    ])
    bands = bands.loc[bands['Lower'] < bands['Upper']]

    shading = alt.Chart(bands).mark_rect(opacity=0.30).encode(
        x=alt.value(0),
        x2=alt.value('width'),
        y=alt.Y('Lower:Q', title='Training stress balance', scale=scale),
        y2='Upper:Q',
        color=alt.Color(
            'Zone:N', title=None,
            scale=alt.Scale(domain=[z.label for z in zones], range=[z.color for z in zones]),
            legend=alt.Legend(symbolType='square', symbolOpacity=1, columns=2),
        ),
    )

    x = _load_date_axis()
    trace = alt.Chart(data).mark_line(
        color=theme['text'], strokeWidth=2.6, point=len(values) == 1,
    ).encode(
        x=x,
        y=alt.Y('TSB:Q', title='Training stress balance', scale=scale),
        tooltip=[
            alt.Tooltip('Date:T', format='%d %b %Y'),
            alt.Tooltip('TSB:Q', title='Form (TSB)', format='.2f'),
        ],
    )
    chart = shading
    if selected_date is not None:
        chart = chart + _date_marker(selected_date, x, theme)
    return style_chart(chart + trace, theme, height=HEIGHT['tall'])


def plot_cluster_efficiency(points, colors, *, theme):
    '''Plot individual run efficiency ratios and rolling averages by cluster'''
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
            alt.Tooltip(f'{CLUSTER}:N'),
            alt.Tooltip('aero_ratio:Q', title='Efficiency ratio', format='.2f'),
        ],
    )
    lines = alt.Chart(trend).mark_line(strokeWidth=2.6).encode(
        x=x,
        y=alt.Y('rolling_ratio:Q', title='Efficiency ratio', scale=y_scale),
        color=color,
        tooltip=[
            alt.Tooltip('run_time:T', title='Run date', format='%d %b %Y'),
            alt.Tooltip(f'{CLUSTER}:N'),
            alt.Tooltip('rolling_ratio:Q', title=average_label, format='.2f'),
        ],
    )
    return style_chart(dots + lines, theme, height=HEIGHT['tall'])


def plot_silhouette(scores, best_k, *, theme):
    '''Plot silhouette scores by cluster count and highlight the selected cluster count'''
    base = alt.Chart(scores).encode(
        x=alt.X(
            'k:Q', title='Number of clusters (k)',
            scale=alt.Scale(domain=[scores['k'].min() - 0.5, scores['k'].max() + 0.5], nice=False),
            axis=alt.Axis(values=scores['k'].tolist(), format='d', grid=False),
        ),
        y=alt.Y('score:Q', title='Silhouette score', scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip('k:Q', format='d'), alt.Tooltip('score:Q', format='.3f')],
    )
    line = base.mark_line(color=config.CHART_SECONDARY, point=True)
    best = base.transform_filter(alt.datum.k == best_k)
    point = best.mark_circle(color=config.ACCENT, size=120, opacity=1)
    label = best.mark_text(dy=-15, color=theme['text'], size=12).encode(
        text=alt.value(f'Best k = {best_k}'),
    )
    chart = (line + point + label).properties(padding={'top': 20})
    return style_chart(chart, theme, height=HEIGHT['standard'])
