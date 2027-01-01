"""Batter decision value -- 2026 dashboard.

    uv sync --group dashboard
    uv run python dashboard/build_data.py      # after notebooks/final_models.ipynb
    uv run streamlit run dashboard/app.py

Reads the tables in dashboard/data/ (built from models/). Values are
`signed_edge`, the run value of the action a hitter chose minus the
alternative, shown per 100 pitches. Only the At-bat page's what-if mode runs the
saved models (`what_if.py`).
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import what_if as W  # noqa: E402
from src.decomposition import load_output  # noqa: E402

DATA, MODELS = ROOT / 'dashboard' / 'data', ROOT / 'models'
SEASON = 2026
# The personalized output only: the most accurate model, and the one this app is about.
# The generic output (a typical hitter) answers a different question; see the About page.
OUT = 'personalized'
PLATE_HALF_WIDTH = 17 / 24
MIN_CELL = 3          # hide map cells with fewer pitches than this
ROLL_GAMES = 15
# Leaderboard geometry, fixed so the page script knows where the names are drawn:
# rank and hitter are pinned first, at these widths (px).
RANK_WIDTH, NAME_WIDTH, ROW_HEIGHT = 70, 210, 40
FONT = 16             # chart text, px; the page's base size is in .streamlit/config.toml
# Savant's percentile palette: blue (poor) through grey to red (great).
PCT_COLORS = [[0, '#3661ad'], [0.5, '#c8c8c8'], [1, '#d82129']]
WORSE, BETTER = PCT_COLORS[0][1], PCT_COLORS[2][1]
INK, MUTED, FADED = '#262730', '#8a8d93', '#b9bbc0'
# What-if map: which choice is better, in hues the page does not use for good and bad.
TAKE_COLOR, SWING_COLOR = '#7b6bb5', '#e08214'
CHOICE_COLORS = [[0, TAKE_COLOR], [0.5, '#f4f4f4'], [1, SWING_COLOR]]
MAP_LIMIT = 0.15      # runs at which the map's colour is full

st.set_page_config(page_title='Batter Decision Value', layout='wide')


@st.cache_data
def load() -> dict[str, pd.DataFrame]:
    missing = [n for n in ('hitters', 'location', 'counts', 'dates', 'top_decisions', 'league', 'at_bats', 'surfaces', 'arsenals')
               if not (DATA / f'{n}.parquet').exists()]
    if missing:
        st.error(f'Missing {missing} in {DATA}. Run `uv run python dashboard/build_data.py` first.')
        st.stop()
    return {n: pd.read_parquet(DATA / f'{n}.parquet')
            for n in ('hitters', 'location', 'counts', 'dates', 'top_decisions', 'league', 'arsenals')}


@st.cache_data(max_entries=50)
def hitter_pitches(b: int, version: float) -> pd.DataFrame:
    """One hitter's at-bats; `version` is the file's timestamp, so a rebuild is picked up."""
    return pd.read_parquet(DATA / 'at_bats.parquet', filters=[('batter', '==', b)])


@st.cache_data(max_entries=50)
def hitter_surface(b: int, version: float) -> pd.DataFrame:
    return pd.read_parquet(DATA / 'surfaces.parquet', filters=[('batter', '==', b)]).sort_values('node')


@st.cache_resource(max_entries=1)
def saved_models(version: float):
    return load_output(MODELS, OUT)


T = load()
H = T['hitters'].sort_values('name').reset_index(drop=True)
NAMES = dict(zip(H['batter'], H['name'].fillna(H['batter'].astype(str))))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

st.sidebar.title('Batter Decision Value')
st.sidebar.caption(f'{SEASON} regular season · {len(H)} qualified hitters (≥500 pitches)')
# Streamlit forgets a picker that is not on the page; keep the last hitter viewed.
if 'hitter' in st.session_state:
    st.session_state['hitter'] = st.session_state['hitter']
page = st.sidebar.radio('Page', ['Leaderboard', 'Hitter', 'At-bat', 'Compare', 'About'], key='page')
st.sidebar.caption('Scores: 100 = average qualified hitter, 10 points = one standard deviation.')

# Streamlit keeps the scroll position across reruns; start a newly opened page at the top.
if st.session_state.get('shown_page') != page:
    st.session_state['shown_page'] = page
    st.session_state['page_views'] = st.session_state.get('page_views', 0) + 1
    st.html(f'''<script>(() => {{  // view {st.session_state['page_views']}
      window.__scrollRuns = (window.__scrollRuns || 0) + 1;
      const main = document.querySelector('[data-testid="stMain"]');
      [0, 100, 300].forEach(t => setTimeout(() => {{ if (main) main.scrollTo(0, 0); }}, t));
    }})();</script>''', unsafe_allow_javascript=True)


def hitter_picker(label: str, key: str, default: str | None = None) -> int:
    ids = list(NAMES)
    if st.session_state.get(key) not in NAMES:     # first visit, or set from the leaderboard
        st.session_state[key] = next((b for b, n in NAMES.items() if n == default), ids[0])
    return st.selectbox(label, ids, format_func=NAMES.get, key=key)


def open_hitter(batters: list[int]) -> None:
    """Leaderboard click on a name: switch to that hitter's page."""
    cells = st.session_state['leaderboard'].selection.cells
    if cells and cells[0][1] == 'hitter':
        st.session_state['hitter'] = batters[cells[0][0]]
        st.session_state['page'] = 'Hitter'


def open_at_bat(b: int, key: str, rows: list[tuple[int, int, int]]) -> None:
    """Click on a best or costliest decision: open its at-bat with that pitch selected."""
    cells = st.session_state[key].selection.cells
    if cells:
        game, pa, pitch = rows[cells[0][0]]
        st.session_state['hitter'] = b
        st.session_state[f'game_{b}'] = game
        st.session_state[f'pa_{b}_{game}'] = pa
        st.session_state[f'pitch_{b}_{game}_{pa}'] = pitch
        st.session_state['page'] = 'At-bat'


def open_page(name: str) -> None:
    st.session_state['page'] = name


def pick_pitch(chart: str, target: str) -> None:
    points = st.session_state[chart].selection.points
    if points:
        st.session_state[target] = int(points[0]['customdata'][0])


def move_pitch(chart: str, target: str) -> None:
    """Click on the what-if map: put the pitch there."""
    points = st.session_state[chart].selection.points
    if points:
        st.session_state[target] = (float(points[0]['x']), float(points[0]['y']))


def reset_pitch(spot: str, real: dict[str, str]) -> None:
    """Back to the original pitch: its own spot, and its value in each menu of `real`."""
    st.session_state.pop(spot, None)
    st.session_state.update(real)


def pick_row(table: str, target: str, numbers: list[int]) -> None:
    cells = st.session_state[table].selection.cells
    if cells:
        st.session_state[target] = numbers[cells[0][0]]


def styled(fig: go.Figure, **layout) -> go.Figure:
    # Streamlit's chart theme resets the layout font; size each text element explicitly.
    fig.update_layout(font=dict(size=FONT), legend_font_size=FONT, **layout)
    fig.update_xaxes(tickfont_size=FONT, title_font_size=FONT)
    fig.update_yaxes(tickfont_size=FONT, title_font_size=FONT)
    fig.update_annotations(font_size=FONT + 1)      # subplot titles and side values
    return fig


def score_cards(b: int, cols=None) -> None:
    r = H.set_index('batter').loc[b]
    cols = cols or st.columns(5)
    cols[0].metric('Decision score', f"{r[OUT]:.1f}",
                   help='100 = average qualified hitter; 10 points = one standard deviation')
    cols[1].metric('Rank', f"{int(r[f'rank_{OUT}'])} / {len(H)}", f"{r[f'pct_{OUT}']:.0f}th percentile",
                   delta_color='off')
    cols[2].metric('Chase rate', f"{r['chase_rate']:.1%}", help='Swings at pitches outside the zone')
    cols[3].metric('Zone-swing rate', f"{r['zone_swing_rate']:.1%}", help='Swings at pitches in the zone')
    cols[4].metric('Whiff rate', f"{r['whiff_rate']:.1%}", help='Swings and misses per swing')


def percentile_chart(b: int) -> go.Figure:
    """Savant-style percentile rankings among qualified hitters (100 = best)."""
    r = H.set_index('batter').loc[b]
    runs = lambda v: f'{v * 100:+.2f}'
    rows = [  # label, percentile column, value shown
        ('Decision score', f'pct_{OUT}', f'{r[OUT]:.1f}'),
        ('Decisions in the zone', f'pct_zone_value_{OUT}', runs(r[f'zone_value_{OUT}'])),
        ('Decisions out of the zone', f'pct_chase_value_{OUT}', runs(r[f'chase_value_{OUT}'])),
        ('Two-strike decisions', f'pct_two_strike_value_{OUT}', runs(r[f'two_strike_value_{OUT}'])),
        ('Chase %', 'pct_chase_rate', f"{r['chase_rate']:.1%}"),
        ('Whiff %', 'pct_whiff_rate', f"{r['whiff_rate']:.1%}"),
    ]
    labels = [lab for lab, _, _ in rows][::-1]
    pct = [r[c] for _, c, _ in rows][::-1]
    vals = [v for _, _, v in rows][::-1]
    fig = go.Figure()
    for y in labels:   # the grey track
        fig.add_shape(type='line', x0=0, x1=100, y0=y, y1=y, line=dict(color='#e3e3e3', width=10), layer='below')
    fig.add_trace(go.Bar(x=pct, y=labels, orientation='h', width=0.18, showlegend=False, hoverinfo='skip',
                         marker=dict(color=pct, cmin=0, cmax=100, colorscale=PCT_COLORS)))
    fig.add_trace(go.Scatter(
        x=pct, y=labels, mode='markers+text', text=[f'{p:.0f}' for p in pct], showlegend=False,
        textfont=dict(color='white', size=FONT - 2),
        marker=dict(size=34, color=pct, cmin=0, cmax=100, colorscale=PCT_COLORS, line=dict(color='white', width=2)),
        customdata=vals, hovertemplate='%{y}: %{customdata} · %{x:.0f}th percentile<extra></extra>'))
    for y, v in zip(labels, vals):
        fig.add_annotation(x=106, y=y, text=v, showarrow=False, xanchor='left')
    fig.update_xaxes(range=[-4, 122], showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(showgrid=False, automargin=True, ticksuffix='  ')
    return styled(fig, height=60 * len(rows) + 40, margin=dict(t=10, b=10, l=230, r=10), bargap=0)


def decision_map(b: int, title: str = '') -> go.Figure:
    """Mean decision value per location, swings and takes side by side."""
    loc = T['location']
    d = loc[(loc['batter'] == b) & (loc['n'] >= MIN_CELL)]
    xs = np.sort(loc['x'].unique()); zs = np.sort(loc['z'].unique())
    fig = make_subplots(1, 2, subplot_titles=('When he swung', 'When he took'), horizontal_spacing=0.08)
    for k, action in enumerate(['swing', 'take'], start=1):
        a = d[d['action'] == action]
        grid = a.pivot_table(index='z', columns='x', values=f'value_{OUT}').reindex(index=zs, columns=xs) * 100
        n = a.pivot_table(index='z', columns='x', values='n').reindex(index=zs, columns=xs)
        fig.add_trace(go.Heatmap(
            x=xs, y=zs, z=grid.values, customdata=n.values, zmid=0, zmin=-12, zmax=12,
            colorscale='RdBu_r', colorbar=dict(title='runs / 100', len=0.8) if k == 2 else None,
            showscale=k == 2,
            hovertemplate='x %{x:.1f} ft · height %{y:.2f} of zone<br>value %{z:+.1f} runs / 100 pitches'
                          '<br>%{customdata} pitches<extra></extra>'), 1, k)
        fig.add_shape(type='rect', x0=-PLATE_HALF_WIDTH, x1=PLATE_HALF_WIDTH, y0=0, y1=1,
                      line=dict(color='black', width=2), row=1, col=k)
        fig.update_xaxes(title_text='← outside   ·   inside → (ft)', range=[-2.2, 2.2], row=1, col=k)
        fig.update_yaxes(title_text='height (0 = bottom, 1 = top of zone)', range=[-1.25, 2.0], row=1, col=k)
    return styled(fig, height=500, margin=dict(t=60, b=70), title=title)


def count_chart(b: int) -> go.Figure:
    c = T['counts']
    d = c[c['batter'] == b].set_index('count')
    order = ['0-0', '1-0', '2-0', '3-0', '0-1', '1-1', '2-1', '3-1', '0-2', '1-2', '2-2', '3-2']
    d = d.reindex(order)
    fig = go.Figure([
        go.Bar(x=order, y=d[f'value_{OUT}'] * 100, name=NAMES[b],
               customdata=d['n'], hovertemplate='%{x}: %{y:+.2f} runs / 100 (%{customdata} pitches)<extra></extra>'),
        go.Scatter(x=order, y=d[f'league_{OUT}'] * 100, name='league', mode='markers',
                   marker=dict(symbol='line-ew-open', size=24, color='black', line=dict(width=2))),
    ])
    return styled(fig, height=360, yaxis_title='runs / 100 pitches', margin=dict(t=30, b=20),
                  legend=dict(orientation='h', y=1.12))


def trend_chart(b: int) -> go.Figure:
    d = T['dates'][T['dates']['batter'] == b].sort_values('game_date')
    roll = d[f'sum_{OUT}'].rolling(ROLL_GAMES, min_periods=5).sum() / d['n'].rolling(ROLL_GAMES, min_periods=5).sum()
    league = T['league'][f'value_{OUT}'].iloc[0]
    fig = go.Figure([go.Scatter(x=d['game_date'], y=roll * 100, mode='lines', name=f'{ROLL_GAMES}-game rolling'),
                     go.Scatter(x=d['game_date'], y=[league * 100] * len(d), mode='lines', name='league',
                                line=dict(dash='dot', color='grey'))])
    return styled(fig, height=360, yaxis_title='runs / 100 pitches', margin=dict(t=30, b=20),
                  legend=dict(orientation='h', y=1.15))


def show_decisions(b: int, kind: str) -> None:
    """A best / costliest table; clicking a row opens that at-bat."""
    d = T['top_decisions']
    d = d[(d['batter'] == b) & (d['output'] == OUT) & (d['kind'] == kind)]
    d = d.sort_values('over_typical', ascending=(kind == 'worst'))
    table = pd.DataFrame({
        'date': pd.to_datetime(d['game_date']).dt.date, 'count': d['count'], 'pitch': d['pitch_type'],
        'zone': np.where(d['in_zone'], 'in', 'out'), 'decision': np.where(d['swing'], 'swing', 'take'),
        'outcome': d['outcome'], 'league swing %': (d['league_p_swing'] * 100).round(0),
        'over a typical hitter': d['over_typical'].round(3), 'decision value': d['signed_edge'].round(3),
        'value of swinging': d['q_swing'].round(3), 'value of taking': d['q_take'].round(3)})
    key = f'decisions_{kind}'
    rows = [tuple(map(int, r)) for r in d[['game_pk', 'at_bat_number', 'pitch_number']].to_numpy()]
    st.dataframe(table.style.format(precision=3).format('{:.0f}', subset=['league swing %'])
                 .set_properties(subset=['date'], color='#1c62c4'), hide_index=True, width='stretch', key=key,
                 on_select=partial(open_at_bat, b, key, rows), selection_mode='single-cell')


def runs(v: float) -> str:
    """A run value to three decimals, with a real minus sign and no signed zero."""
    return '0.000' if abs(v) < 5e-4 else f'{v:+.3f}'.replace('-', '\u2212')


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def zone_frame(fig: go.Figure, pa: pd.DataFrame, layer: str = 'below', ink: str = MUTED) -> go.Figure:
    """The catcher's view: his strike zone, the plate and the batter's side, with room for every pitch."""
    d = pa.dropna(subset=['x', 'z'])
    reach = max(2.3, d['x'].abs().max() + 0.3) if len(d) else 2.3
    low, high = (min(0, d['z'].min() - 0.3), max(4.5, d['z'].max() + 0.3)) if len(d) else (0, 4.5)
    w = PLATE_HALF_WIDTH
    fig.add_shape(type='rect', x0=-w, x1=w, y0=pa['zone_bot'].iloc[0], y1=pa['zone_top'].iloc[0],
                  line=dict(color=INK, width=2), layer=layer)
    fig.add_shape(type='path', path=f'M {-w} 0.32 L {w} 0.32 L {w} 0.2 L 0 0.06 L {-w} 0.2 Z', layer=layer,
                  line=dict(color=MUTED, width=1.5), fillcolor='#f3f3f3')
    side = -1 if pa['stand'].iloc[0] == 'R' else 1          # catcher's view: a righty stands on the left
    fig.add_annotation(x=side * 1.95, y=2.4, text='batter<br>stands<br>here', showarrow=False,
                       font=dict(size=FONT - 2, color=ink), bgcolor='rgba(255,255,255,0.75)')
    fig.update_xaxes(range=[-reach, reach], visible=False, fixedrange=True)
    fig.update_yaxes(range=[low, high], visible=False, fixedrange=True, scaleanchor='x')
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=0, b=0), dragmode=False)
    return fig


def zone_chart(pa: pd.DataFrame, chosen: int) -> go.Figure:
    """The at-bat's pitches from the catcher's view; each one can be clicked."""
    d = pa.dropna(subset=['x', 'z'])
    fig = zone_frame(go.Figure(), pa)
    for r in sorted(d.itertuples(), key=lambda r: r.pitch_number == chosen):      # the chosen one on top
        now = r.pitch_number == chosen
        ink = INK if now else FADED
        value = f'Decision {runs(r.signed_edge)} runs' if r.scored else 'Not scored'
        speed = '' if pd.isna(r.mph) else f', {r.mph:.0f} mph'
        fig.add_trace(go.Scatter(
            x=[r.x], y=[r.z], mode='markers+text', text=[str(r.pitch_number)], customdata=[[r.pitch_number]],
            showlegend=False, selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            textfont=dict(size=FONT if now else FONT - 2, color='white' if r.swing else ink),
            marker=dict(size=36 if now else 28, color=ink if r.swing else 'white', line=dict(color=ink, width=2.5)),
            hovertemplate=f"Pitch {r.pitch_number}, {r.count}<br>{r.pitch}{speed}<br>"
                          f"{'Swing' if r.swing else 'Take'}: {r.result}<br>{value}<extra></extra>"))
    return fig.update_layout(hoverdistance=5)


def better_choice(edge: float) -> str:
    return 'Too close to call' if abs(edge) < 5e-4 else 'Swing' if edge > 0 else 'Take'


def what_if_chart(r: pd.Series, spot: tuple[float, float], values: pd.DataFrame) -> go.Figure:
    """Which choice is better at every location, with the pitch on top; any spot can be clicked."""
    edge = values['edge'].to_numpy()
    fig = go.Figure(go.Heatmap(
        x=W.MAP_X, y=W.MAP_Z, z=edge.reshape(len(W.MAP_Z), len(W.MAP_X)), zmin=-MAP_LIMIT, zmax=MAP_LIMIT,
        colorscale=CHOICE_COLORS, hoverinfo='skip',
        colorbar=dict(orientation='h', y=-0.02, yanchor='top', len=0.9, thickness=12, tickfont=dict(size=FONT - 2, color=INK),
                      tickvals=[-0.75 * MAP_LIMIT, 0, 0.75 * MAP_LIMIT], ticks='', ticktext=['Taking is better', 'even', 'Swinging is better'])))
    # Heatmap cells cannot be clicked in Streamlit, so an invisible marker on each one takes the click.
    x, z = W.map_spots()
    hover = [f'<b>{better_choice(e)}</b>' + (f' by {abs(e):.3f} runs' if abs(e) >= 5e-4 else '')
             + f'<br>Swinging {runs(s)}, taking {runs(t)}<br>Click to move the pitch here'
             for e, s, t in zip(edge, values['q_swing'], values['q_take'])]
    fig.add_trace(go.Scatter(
        x=x, y=z, mode='markers', showlegend=False, text=hover,
        marker=dict(symbol='square', size=11, color=INK, opacity=0), hovertemplate='%{text}<extra></extra>',
        selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0))))
    moved = spot != (r['x'], r['z'])
    marks = [(r['x'], r['z'], 'Where it was thrown', moved)] + ([(*spot, 'Where you put it', False)] if moved else [])
    for px, pz, label, hollow in marks:
        fig.add_trace(go.Scatter(
            x=[px], y=[pz], mode='markers+text', text=[str(r['pitch_number'])], showlegend=False, hoverinfo='skip',
            name=label, textfont=dict(size=FONT, color=INK if hollow else 'white'),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            marker=dict(size=30 if hollow else 34, color='white' if hollow else INK,
                        line=dict(color=INK if hollow else 'white', width=2))))
    zone_frame(fig, r.to_frame().T.infer_objects(), layer='above', ink=INK)
    return fig.update_layout(height=540, margin=dict(b=45), hoverdistance=8)


def swing_value_chart(r: pd.Series, limit: float) -> go.Figure:
    """What a whiff, a foul and a ball in play each add to the value of swinging.

    `limit` sets the axis, shared by the whole at-bat so its pitches compare.
    """
    rows = [(f'{name}  {r[p]:.0%}', r[v]) for name, p, v in
            (('Whiff', 'p_whiff', 'runs_whiff'), ('Foul', 'p_foul', 'runs_foul'), ('In play', 'p_bip', 'runs_bip'))]
    rows.append(('<b>Swinging</b>', r['q_swing']))
    labels, values = [lab for lab, _ in rows][::-1], [v for _, v in rows][::-1]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation='h', width=0.42,
                           marker=dict(color=[BETTER if v >= 0 else WORSE for v in values]),
                           hovertemplate='%{y}: %{x:+.3f} runs<extra></extra>'))
    for y, v in zip(labels, values):
        fig.add_annotation(xref='paper', x=1, xanchor='left', y=y, showarrow=False, font=dict(size=FONT, color=INK),
                           text=f'<b>{runs(v)}</b>' if 'Swinging' in y else runs(v))
    fig.add_shape(type='line', xref='paper', x0=0, x1=1.15, y0=0.5, y1=0.5, line=dict(color='#d5d6da', width=1))
    fig.update_xaxes(range=[-limit, limit], showgrid=False, showticklabels=False, zeroline=True,
                     zerolinecolor=MUTED, fixedrange=True)
    fig.update_yaxes(showgrid=False, ticksuffix='   ', automargin=True, tickfont=dict(size=FONT, color=INK),
                     fixedrange=True)
    fig.update_layout(height=210, margin=dict(l=0, r=80, t=5, b=5))
    return fig


def pitch_details(r: pd.Series, limit: float) -> None:
    speed = '' if pd.isna(r['mph']) else f", {r['mph']:.0f} mph"
    if not r['scored']:
        thrown = pd.notna(r['x'])
        st.subheader(f"{r['count']} · {r['pitch']}{speed}" if thrown else f"{r['count']} · Pitch {r['pitch_number']}")
        st.info(f"**Not scored.** {r['result']}. {r['why_not']} It doesn't count toward his score.")
        return
    action = 'swing' if r['swing'] else 'take'
    st.subheader(f"{r['count']} · {r['pitch']}{speed}")
    c1, c2 = st.columns(2)
    c1.metric('Decision', action.capitalize())
    c2.metric('Result (not part of the score)', r['result'])
    if r['bunt']:
        st.caption('Bunt attempt, scored as a swing')
    c1, c2, c3 = st.columns(3)
    c1.metric('This decision (runs)', runs(r['signed_edge']), 'better choice' if r['signed_edge'] > 0 else 'worse choice',
              delta_color='off', delta_arrow='off', help='Value of what he did minus the alternative')
    c2.metric('Value of swinging (runs)', runs(r['q_swing']))
    c3.metric('Value of taking (runs)', runs(r['q_take']))
    same = r['league_p_swing'] if r['swing'] else 1 - r['league_p_swing']
    st.markdown(f"**{same:.0%}** of hitters would also **{action}** here.")
    st.markdown('**Where the value of swinging comes from**')
    st.plotly_chart(swing_value_chart(r, limit), width='stretch', config={'displayModeBar': False})
    st.caption('How likely each result is, and the runs it adds. The three add up to the value of swinging, apart from rounding.')


def what_if_details(r: pd.Series, now: pd.Series, typical: pd.Series | None, moved: bool) -> None:
    """The changed pitch's values, then one table against the original.

    `typical` is the pitcher's other pitch, if one is chosen.
    """
    name = r['pitch'] if typical is None else typical['pitch']
    st.subheader(f"What if: {now['count']} · {name}, {now['release_speed']:.0f} mph")
    if not moved:
        st.caption('This is the original pitch. Click a spot on the map, or change the count or pitch type.')
    c1, c2, c3 = st.columns(3)
    close = abs(now['edge']) < 5e-4
    c1.metric('Better choice', 'Even' if close else better_choice(now['edge']),
              None if close else f"by {abs(now['edge']):.3f} runs", delta_color='off', delta_arrow='off')
    c2.metric('Value of swinging', runs(now['q_swing']))
    c3.metric('Value of taking', runs(now['q_take']))
    st.markdown('**Where the value of swinging comes from**')
    limit = 1.1 * now[['runs_whiff', 'runs_foul', 'runs_bip', 'q_swing']].abs().max()
    st.plotly_chart(swing_value_chart(now, limit), width='stretch', config={'displayModeBar': False})
    if moved:
        st.markdown('**Compared with the original pitch**')
        was = r.to_dict() | {'edge': r['q_swing'] - r['q_take']}
        by = lambda e: better_choice(e) + (f' by {abs(e):.3f}' if abs(e) >= 5e-4 else '')
        rows = {'Better choice (runs)': lambda v: by(v['edge']),
                'Value of swinging': lambda v: runs(v['q_swing']), 'Value of taking': lambda v: runs(v['q_take']),
                'Chance of a whiff': lambda v: f"{v['p_whiff']:.0%}", 'Chance of a foul': lambda v: f"{v['p_foul']:.0%}",
                'Chance of a ball in play': lambda v: f"{v['p_bip']:.0%}"}
        st.table(pd.DataFrame({
            f"Original: {r['count']}, {r['pitch'].lower()}, {r['release_speed']:.0f} mph": [f(was) for f in rows.values()],
            f"What if: {now['count']}, {name.lower()}, {now['release_speed']:.0f} mph": [f(now) for f in rows.values()],
        }, index=list(rows)))
    source = ''
    if typical is not None:
        side = 'left' if r['stand'] == 'L' else 'right'
        source = (f"This is {r['pitcher_name']}'s typical {name.lower()} to {side}-handed hitters, from "
                  f"{typical['thrown']:,} pitches in {SEASON}. ")
    st.caption(f'{source}All values are model estimates for this hitter, less certain for pitches rarely seen in this '
               'count. Each pitch is valued on its own, without the ones before it.')


def what_if_view(b: int, r: pd.Series, target: str, left, right) -> None:
    """Move the chosen pitch or change its count or type, and score it live."""
    spot_key, count_key, type_key = f'spot_{target}', f'count_{target}', f'type_{target}'
    thrown = {count_key: r['count'], type_key: r['pitch_type']}
    if count_key not in st.session_state:               # opened fresh: start from the original pitch
        reset_pitch(spot_key, thrown)
    real = (r['x'], r['z'])
    a = T['arsenals']
    others = a[(a['pitcher'] == r['pitcher']) & (a['p_throws'] == r['p_throws']) & (a['stand'] == r['stand'])
               & (a['pitch_type'] != r['pitch_type'])].sort_values('thrown', ascending=False).set_index('pitch_type', drop=False)
    with left:
        st.markdown('**Click anywhere to move the pitch there**')
        c1, c2, c3 = st.columns([5, 9, 5], vertical_alignment='bottom')
        count = c1.selectbox('Count', W.COUNTS, key=count_key)
        kind = c2.selectbox('Pitch type', [r['pitch_type'], *others.index], key=type_key,
                            format_func=lambda k: r['pitch'] if k == r['pitch_type'] else others.at[k, 'pitch'],
                            help=f"{r['pitcher_name']}'s other pitches to hitters on this side of the plate, "
                                 f'if thrown at least {W.MIN_THROWN} times in {SEASON}')
        typical = None if kind == r['pitch_type'] else others.loc[kind]
        spot = st.session_state.get(spot_key, real)
        moved = spot != real or count != r['count'] or typical is not None
        c3.button('Reset', on_click=reset_pitch, args=(spot_key, thrown), disabled=not moved, width='stretch',
                  help='Back to the original pitch')

        x, z = W.map_spots()
        now = r if typical is None else W.as_type(r, typical)
        pitches = pd.concat([W.moved(r, *real, r['count']), W.moved(now, *spot, count), W.moved(now, x, z, count)],
                            ignore_index=True)
        values = W.score(pitches, hitter_surface(b, (DATA / 'surfaces.parquet').stat().st_mtime),
                         saved_models((MODELS / OUT / 'meta.json').stat().st_mtime))
        if abs(values['edge'][0] - (r['q_swing'] - r['q_take'])) > 1e-4:
            st.warning('The saved models have changed since this page\'s data was built. '
                       'Run `uv run python dashboard/build_data.py` again.')
        chart = f'map_{target}_{spot}_{count}_{kind}'
        st.plotly_chart(what_if_chart(r, spot, values.iloc[2:]), width='stretch', config={'displayModeBar': False},
                        key=chart, on_select=partial(move_pitch, chart, spot_key), selection_mode='points')
        st.caption("Catcher's view, with his own strike zone. The color shows the better choice for him "
                   f'at each spot, for this pitch at {count}; full color means {MAP_LIMIT} runs or more.'
                   + (' White circle = where the original pitch was.' if spot != real else ''))
    with right:
        what_if_details(r, pd.concat([values.iloc[1], pitches.loc[1, ['x', 'z', 'count', 'release_speed']]]), typical, moved)


def at_bat_view(pa: pd.DataFrame, chosen: int, target: str, left, right) -> None:
    """The at-bat as it happened: its pitches, and the chosen one's values."""
    with left:
        # A new key for each pitch clears the last click, so any pitch can be clicked again.
        chart = f'zone_{target}_{chosen}'
        st.markdown('**Click a pitch to see its details**')
        st.plotly_chart(zone_chart(pa, chosen), width='stretch', config={'displayModeBar': False}, key=chart,
                        on_select=partial(pick_pitch, chart, target), selection_mode='points')
        st.caption("Catcher's view, with his own strike zone. Filled = swing, hollow = take. Dark = the pitch shown. "
                   'The maps on the Hitter page are flipped so inside is always on the right.')
    with right:
        scored = pa[pa['scored']]
        pieces = scored[['runs_whiff', 'runs_foul', 'runs_bip', 'q_swing']].abs().to_numpy()
        pitch_details(pa[pa['pitch_number'] == chosen].iloc[0], 1.1 * pieces.max() if len(pieces) else 0.1)


def at_bat_page(b: int, games_col, pa_col) -> None:
    d = hitter_pitches(b, (DATA / 'at_bats.parquet').stat().st_mtime)
    games = d.drop_duplicates('game_pk').sort_values(['game_date', 'game_pk'], ascending=False)
    # Two games on one date (a doubleheader) need telling apart; game ids run in order.
    nth = games.sort_values('game_pk').groupby('game_date').cumcount() + 1
    twice = games.groupby('game_date')['game_pk'].transform('size') > 1
    game_names = {int(g.game_pk): f"{g.game_date:%b} {g.game_date.day} {g.opponent}" + (f' (game {nth[g.Index]})' if twice[g.Index] else '')
                  for g in games.itertuples()}
    game = games_col.selectbox('Game', list(game_names), format_func=game_names.get, key=f'game_{b}')

    g = d[d['game_pk'] == game]
    ends = g.drop_duplicates('at_bat_number', keep='last')
    pa_names = {int(r.at_bat_number): f'{ordinal(r.inning)} inning vs. {r.pitcher_name} · {r.ending}' for r in ends.itertuples()}
    number = pa_col.selectbox('At-bat', list(pa_names), format_func=pa_names.get, key=f'pa_{b}_{game}')

    pa = g[g['at_bat_number'] == number].reset_index(drop=True)
    numbers = pa['pitch_number'].astype(int).tolist()
    target = f'pitch_{b}_{game}_{number}'
    st.session_state.setdefault(target, numbers[0])
    c1, c2 = st.columns([3, 1], vertical_alignment='bottom')
    chosen = c1.segmented_control('Pitch', numbers, key=target, required=True)
    r = pa[pa['pitch_number'] == chosen].iloc[0]
    what_if = c2.toggle('What if?', key='what_if', disabled=not (MODELS / OUT / 'meta.json').exists(),
                        help='Move this pitch or change its count or type, and see what swinging and taking would be worth')
    left, right = st.columns([5, 6], gap='large')
    scored = pa[pa['scored']]
    if what_if and r['scored']:
        what_if_view(b, r, f'{target}_{chosen}', left, right)
    else:
        at_bat_view(pa, chosen, target, left, right)

    st.divider()
    if what_if:
        st.caption('Below is the at-bat as it happened.')
    if len(scored):
        st.markdown(f"**At-bat total: {runs(scored['signed_edge'].sum())} runs** over {len(scored)} "
                    f"decision{'s' if len(scored) != 1 else ''}")
    else:
        st.markdown('**No scored decisions in this at-bat**')
    table = pd.DataFrame({
        'pitch': pa['pitch_number'], 'count': pa['count'], 'type': pa['pitch'].where(pa['x'].notna(), '–'),
        'decision': np.where(pa['scored'], np.where(pa['swing'], 'swing', 'take'), 'not scored'),
        'result': pa['result'],
        'decision value (runs)': [runs(v) if ok else '–' for v, ok in zip(pa['signed_edge'], pa['scored'])]})
    key = f'pitches_{target}_{chosen}'
    with st.container(key='pitch_table'):
        st.dataframe(table, hide_index=True, width='stretch', key=key, selection_mode='single-cell',
                     on_select=partial(pick_row, key, target, numbers))
    st.caption('Values are averages for the count; they ignore runners and outs.')


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

if page == 'Leaderboard':
    st.title(f'{SEASON} leaderboard')
    st.caption('Click a name to open the hitter\'s page.')
    c1, c2 = st.columns([2, 1])
    query = c1.text_input('Search hitter', '')
    min_p = c2.slider('Minimum pitches', 500, int(H['pitches'].max()), 500, step=100)
    t = H[(H['pitches'] >= min_p) & H['name'].fillna('').str.contains(query, case=False)]
    t = t.sort_values(OUT, ascending=False)
    board = pd.DataFrame({
        'rank': t[f'rank_{OUT}'], 'hitter': t['name'], 'score': t[OUT],
        'percentile': t[f'pct_{OUT}'].astype(int), 'pitches': t['pitches'],
        'chase %': t['chase_rate'] * 100, 'zone swing %': t['zone_swing_rate'] * 100,
        'whiff %': t['whiff_rate'] * 100,
    })
    # Names in link colour: a click on one opens that hitter (single-cell selection, no checkboxes).
    st.dataframe(board.style.format(precision=1).set_properties(subset=['hitter'], color='#1c62c4'),
                 hide_index=True, width='stretch', height=640, key='leaderboard', row_height=ROW_HEIGHT,
                 column_config={'rank': st.column_config.NumberColumn(width=RANK_WIDTH, pinned=True),
                                'hitter': st.column_config.TextColumn(width=NAME_WIDTH, pinned=True)},
                 on_select=partial(open_hitter, t['batter'].tolist()), selection_mode='single-cell')
    # The table is drawn on a canvas, so CSS cannot target a column: show the pointer
    # cursor while the mouse is over a name, from the pinned geometry above. The cursor
    # you see is the one on the grid's scroll layer, which sits over the canvas.
    st.html(f'''<script>(() => {{
      const cells = {{left: {RANK_WIDTH}, right: {RANK_WIDTH + NAME_WIDTH},
                     top: {ROW_HEIGHT}, bottom: {ROW_HEIGHT * (len(board) + 1)}}};
      // Replace any earlier version's listener, so an open tab picks up changes.
      if (window.__nameHover && window.__nameHover.onMove) {{
        document.removeEventListener('mousemove', window.__nameHover.onMove);
        window.__nameHover.observer.disconnect();
      }}
      // The grid sets its own cursor as the mouse moves; watch for that and
      // put the pointer back while the mouse is over a name.
      let want = false, watched = null;
      const apply = el => {{ if (want && el.style.cursor !== 'pointer') el.style.cursor = 'pointer'; }};
      const observer = new MutationObserver(() => watched && apply(watched));
      const onMove = e => {{
        const layer = document.querySelector('.st-key-leaderboard .dvn-scroller');
        if (!layer) return;
        if (layer !== watched) {{
          observer.disconnect();
          observer.observe(layer, {{attributes: true, attributeFilter: ['style']}});
          watched = layer;
        }}
        const r = layer.getBoundingClientRect();
        const x = e.clientX - r.left, y = e.clientY - r.top;
        const on = x >= cells.left && x < cells.right && y >= cells.top && y < Math.min(cells.bottom, r.height);
        if (on) {{ want = true; apply(layer); }}
        else if (want) {{ want = false; layer.style.cursor = 'default'; }}
      }};
      document.addEventListener('mousemove', onMove);
      window.__nameHover = {{onMove, observer}};
    }})();</script>''', unsafe_allow_javascript=True)

elif page == 'Hitter':
    b = hitter_picker('Hitter', 'hitter', default=H.sort_values(OUT, ascending=False)['name'].iloc[0])
    st.title(NAMES[b])
    score_cards(b)
    st.subheader('Percentile rankings')
    st.caption(f'Among the {len(H)} qualified hitters; 100 = best. Decision values are runs per 100 pitches '
               'gained over the alternative action.')
    st.plotly_chart(percentile_chart(b), width='stretch')
    st.subheader('Where his decisions gained or cost runs')
    st.caption('Average value of the chosen action over the alternative, per 100 pitches, by location '
               '(batter\'s view; the box is the strike zone). Red = better than the alternative, '
               f'blue = worse. Cells with fewer than {MIN_CELL} pitches are hidden.')
    st.plotly_chart(decision_map(b), width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('By count')
        st.plotly_chart(count_chart(b), width='stretch')
    with c2:
        st.subheader('Through the season')
        st.plotly_chart(trend_chart(b), width='stretch')
    st.subheader('Best and costliest decisions')
    st.caption('Ranked by runs over what a typical hitter would have gained on the same pitch, so a choice '
               'nearly everyone makes (taking ball four a foot outside) earns almost nothing. '
               '"League swing %" is how often hitters swing at a pitch like it in this count.')
    st.markdown('Click a row to open that at-bat.')
    st.html('<style>.st-key-decisions_best .dvn-scroller, .st-key-decisions_worst .dvn-scroller '
            '{cursor: pointer !important}</style>')
    st.markdown('**Best**')
    show_decisions(b, 'best')
    st.markdown('**Costliest**')
    show_decisions(b, 'worst')

elif page == 'At-bat':
    st.html('<style>.st-key-pitch_table .dvn-scroller {cursor: pointer !important}</style>')
    heading = st.container()
    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        b = hitter_picker('Hitter', 'hitter', default=H.sort_values(OUT, ascending=False)['name'].iloc[0])
    with heading:
        st.title('At-bat')
        st.button(f"← {NAMES[b]}'s season page", on_click=open_page, args=('Hitter',), type='tertiary')
    at_bat_page(b, c2, c3)

elif page == 'Compare':
    st.title('Compare two hitters')
    ranked = H.sort_values(OUT, ascending=False)['name']
    c1, c2 = st.columns(2)
    with c1:
        a = hitter_picker('First hitter', 'cmp_a', default=ranked.iloc[0])
    with c2:
        b = hitter_picker('Second hitter', 'cmp_b', default=ranked.iloc[-1])
    cols = st.columns(2)
    for i, (col, who) in enumerate(zip(cols, (a, b))):
        with col:
            st.subheader(NAMES[who])
            st.plotly_chart(percentile_chart(who), width='stretch', key=f'pct_{i}')
    for i, who in enumerate((a, b)):
        st.subheader(NAMES[who])
        score_cards(who)
        st.plotly_chart(decision_map(who), width='stretch', key=f'map_{i}')

else:
    st.title('About')
    st.markdown(f'''
**What the score measures.** For every pitch, two models estimate what swinging
and what taking would be worth in runs, given the pitch (location, count,
handedness, velocity, movement, type, release point). A decision's value is the action the
hitter chose minus the alternative. A hitter's score is his average decision
value, scaled so that 100 is the average qualified hitter and 10 points is one
standard deviation.

**Good for this hitter.** The swing model knows the hitter: his hot zone and
his whiff and foul tendencies from the two previous seasons, kept at about 70%
strength. A slugger gains when he attacks pitches he damages; a contact
hitter is not punished for swings that suit him. This was the most accurate
model on held-out seasons. The project also has a generic version, which asks
whether a decision was good for a typical hitter; it answers a different
question and is not shown here.

**What if?** On the At-bat page, the "What if?" switch lets you move a real
pitch or change its count or type and see what swinging and taking would be
worth. The same models score the changed pitch. Its speed, movement and release
point stay as thrown, unless you pick another type: then they become that
pitcher's typical ones for it. It never affects a hitter's score.

**Caveats.**
- {SEASON} is the first season under the automated ball-strike system. The
  models were trained on 2021–2025 and checked on held-out seasons; {SEASON}
  is reported as an out-of-regime season, not a clean test.
- The score is partly sensitive to the pitches a hitter is thrown: being thrown
  more obvious balls makes good decisions easier. This is a known limitation
  shared by published decision metrics.
- Individual outcomes are mostly luck; the models value the decision, not
  whether the ball found a hole.

Methods and results: `FINDINGS.md` in the repository.
''')
