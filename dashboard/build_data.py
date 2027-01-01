"""Pre-aggregate the saved 2026 scores into the small tables the dashboard reads.

Reads `models/hitter_scores_2026.parquet` and `models/pitch_values_2026.parquet`
(written by `notebooks/final_models.ipynb`), plus the season's cached pitches for
the at-bat page's context (teams, inning, pitcher, unscored pitches) and the two
seasons before it for each hitter's location surfaces (the what-if mode), and
writes `dashboard/data/*.parquet`. It ends by scoring every pitch through the
what-if code and requiring the saved values back.
Re-run whenever the final models are refitted:

    uv run python dashboard/build_data.py            # under a minute once the propensity is saved
    uv run python dashboard/build_data.py --refit    # refit the propensity too (~1 min)

The league swing propensity depends only on the pitches, not on the final
models, so it is fitted once and saved to `dashboard/data/league_p_swing.parquet`.
It is refitted when that file is missing, when it does not cover exactly this
season's pitches (a re-fetch), or with `--refit`.

Every value is per pitch in runs, from `signed_edge` -- the value of the chosen
action minus the alternative -- for the personalized output, the only one the
dashboard shows. The location grid is in the
batter's frame (positive x = inside) with height normalised to his common zone
(0 = bottom, 1 = top), so maps are comparable across hitters.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard import what_if as W  # noqa: E402
from src import data as D, features as F  # noqa: E402
from src.baselines import SEED, _dmatrix, train_early_stopped  # noqa: E402
from src.decomposition import load_output  # noqa: E402
from src.evaluate import BINARY, PITCH_KEY  # noqa: E402

SEASON = 2026
MODEL_DIR = ROOT / 'models'
OUT = Path(__file__).resolve().parent / 'data'
OUTPUTS = ('personalized',)

#: Location grid, batter frame: x in feet, height as a fraction of the zone.
X_EDGES = np.round(np.arange(-2.2, 2.2001, 0.4), 3)
Z_EDGES = np.round(np.arange(-1.25, 2.0001, 0.25), 3)
TOP_N = 10
#: League swing propensity: what a typical hitter does with this pitch.
PROPENSITY_FEATURES = ['plate_x_bat', 'plate_z_norm', 'count', 'pitch_type', 'stand', 'p_throws']
CROSS_FIT = 5

#: Labels for the at-bat page.
PITCH_NAMES = {
    'FF': 'Four-seamer', 'SI': 'Sinker', 'FC': 'Cutter', 'SL': 'Slider', 'ST': 'Sweeper', 'SV': 'Slurve',
    'CU': 'Curveball', 'KC': 'Knuckle curve', 'CS': 'Slow curve', 'CH': 'Changeup', 'FS': 'Splitter',
    'FO': 'Forkball', 'SC': 'Screwball', 'KN': 'Knuckleball', 'EP': 'Eephus', 'FA': 'Fastball', 'PO': 'Pitchout',
}
RESULT_NAMES = {
    'ball': 'Ball', 'blocked_ball': 'Ball', 'pitchout': 'Ball', 'called_strike': 'Called strike',
    'foul': 'Foul', 'foul_bunt': 'Foul', 'foul_pitchout': 'Foul', 'swinging_strike': 'Whiff',
    'swinging_strike_blocked': 'Whiff', 'swinging_pitchout': 'Whiff', 'missed_bunt': 'Whiff',
    'foul_tip': 'Foul tip', 'bunt_foul_tip': 'Foul tip', 'hit_by_pitch': 'Hit by pitch',
    'automatic_ball': 'Automatic ball', 'automatic_strike': 'Automatic strike', 'hit_into_play': 'In play',
}
EVENT_NAMES = {
    'field_out': 'out in play', 'force_out': 'force out', 'grounded_into_double_play': 'double play',
    'double_play': 'double play', 'triple_play': 'triple play', 'fielders_choice': "fielder's choice",
    'fielders_choice_out': "fielder's choice", 'field_error': 'reached on error', 'home_run': 'home run',
    'sac_fly': 'sacrifice fly', 'sac_fly_double_play': 'sacrifice fly, double play', 'sac_bunt': 'sacrifice bunt',
    'sac_bunt_double_play': 'sacrifice bunt, double play', 'strikeout_double_play': 'strikeout, double play',
    'intent_walk': 'intentional walk', 'hit_by_pitch': 'hit by pitch', 'catcher_interf': 'catcher interference',
    'truncated_pa': 'not finished',
}
BUNTS = {'foul_bunt', 'missed_bunt', 'bunt_foul_tip'}
PROPENSITY_FILE = OUT / 'league_p_swing.parquet'


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    hitters = pd.read_parquet(MODEL_DIR / f'hitter_scores_{SEASON}.parquet')
    p = pd.read_parquet(MODEL_DIR / f'pitch_values_{SEASON}.parquet')
    p = D.add_zone_frame(p)                       # plate_x_bat, plate_z_norm on the common zone
    p['in_zone'] = D.in_rulebook_zone(p, ball_edge=True)
    p['count'] = p['count'].astype(str)
    return hitters, p


def percentile(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Percentile rank 1-100 among qualified hitters, as Savant shows it; 100 is best."""
    return np.ceil(s.rank(ascending=higher_is_better, pct=True) * 100)


def hitter_table(hitters: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """One row per qualified hitter: score, rank, percentiles, swing rates."""
    h = hitters.drop(columns=['raw_generic', 'generic'])
    for out in OUTPUTS:
        h[f'rank_{out}'] = h[out].rank(ascending=False, method='min').astype(int)
        h[f'pct_{out}'] = percentile(h[out])
    g = p.groupby('batter')
    swings = p[p['swing']]
    two_strike = p[p['count'].str.endswith('-2')]
    rates = pd.DataFrame({
        'chase_rate': p[~p['in_zone']].groupby('batter')['swing'].mean(),
        'zone_swing_rate': p[p['in_zone']].groupby('batter')['swing'].mean(),
        'swing_rate': g['swing'].mean(),
        'whiff_rate': swings.groupby('batter')['outcome'].apply(lambda o: o.eq('swinging_strike').mean()),
        'zone_pct': g['in_zone'].mean(),
    })
    for out in OUTPUTS:
        v = f'signed_edge_{out}'
        rates[f'zone_value_{out}'] = p[p['in_zone']].groupby('batter')[v].mean()
        rates[f'chase_value_{out}'] = p[~p['in_zone']].groupby('batter')[v].mean()
        rates[f'two_strike_value_{out}'] = two_strike.groupby('batter')[v].mean()
    h = h.merge(rates, left_on='batter', right_index=True, how='left')
    for col in [c for c in h if c.startswith(('zone_value_', 'chase_value_', 'two_strike_value_'))]:
        h[f'pct_{col}'] = percentile(h[col])
    for col in ('chase_rate', 'whiff_rate'):                  # lower is better
        h[f'pct_{col}'] = percentile(h[col], higher_is_better=False)
    return h


def location_grid(p: pd.DataFrame) -> pd.DataFrame:
    """Hitter x location cell x action: pitches and mean signed_edge, with the league's."""
    q = p.assign(cx=pd.cut(p['plate_x_bat'], X_EDGES, labels=False),
                 cz=pd.cut(p['plate_z_norm'], Z_EDGES, labels=False)).dropna(subset=['cx', 'cz'])
    q['cx'], q['cz'] = q['cx'].astype(int), q['cz'].astype(int)
    q['action'] = np.where(q['swing'], 'swing', 'take')
    vals = {f'value_{o}': (f'signed_edge_{o}', 'mean') for o in OUTPUTS}
    cell = q.groupby(['batter', 'action', 'cx', 'cz']).agg(n=('swing', 'size'), **vals).reset_index()
    league = (q.groupby(['action', 'cx', 'cz'])
                .agg(league_n=('swing', 'size'), **{f'league_{o}': (f'signed_edge_{o}', 'mean') for o in OUTPUTS})
                .reset_index())
    cell = cell.merge(league, on=['action', 'cx', 'cz'], how='left')
    cell['x'] = (X_EDGES[cell['cx']] + X_EDGES[cell['cx'] + 1]) / 2
    cell['z'] = (Z_EDGES[cell['cz']] + Z_EDGES[cell['cz'] + 1]) / 2
    # how often hitters swing at this location, for context
    swing_share = q.groupby(['cx', 'cz'])['swing'].mean().rename('league_swing_rate').reset_index()
    return cell.merge(swing_share, on=['cx', 'cz'], how='left')


def count_table(p: pd.DataFrame) -> pd.DataFrame:
    """Hitter x count: pitches, swing rate and mean signed_edge, with the league's."""
    vals = {f'value_{o}': (f'signed_edge_{o}', 'mean') for o in OUTPUTS}
    c = p.groupby(['batter', 'count']).agg(n=('swing', 'size'), swing_rate=('swing', 'mean'), **vals).reset_index()
    league = (p.groupby('count').agg(league_swing_rate=('swing', 'mean'),
                                     **{f'league_{o}': (f'signed_edge_{o}', 'mean') for o in OUTPUTS})
                .reset_index())
    return c.merge(league, on='count', how='left')


def date_table(p: pd.DataFrame) -> pd.DataFrame:
    """Hitter x game date: pitches and summed signed_edge, for rolling trends."""
    sums = {f'sum_{o}': (f'signed_edge_{o}', 'sum') for o in OUTPUTS}
    return p.groupby(['batter', 'game_date']).agg(n=('swing', 'size'), **sums).reset_index()


def league_swing_probability(p: pd.DataFrame) -> pd.Series:
    """League `P(swing | pitch)` on the season itself, cross-fitted by game.

    Each pitch is scored by a model fitted on the other folds' games, so a
    hitter's own decision never informs what "a typical hitter" would do.
    Fitted on this season rather than earlier ones because swing behaviour
    moved with the ABS zone.
    """
    X = p[PROPENSITY_FEATURES].copy()
    for c in ('pitch_type', 'stand', 'p_throws'):
        X[c] = X[c].astype('category')
    X['game_pk'] = p['game_pk']
    games = p['game_pk'].unique()
    fold = pd.Series(np.random.default_rng(SEED).permutation(len(games)) % CROSS_FIT, index=games)
    k = p['game_pk'].map(fold).to_numpy()
    out = np.empty(len(p))
    for i in range(CROSS_FIT):
        tr = k != i
        booster = train_early_stopped(X[tr], PROPENSITY_FEATURES, p['swing'].to_numpy()[tr].astype(int), BINARY)
        out[~tr] = booster.predict(_dmatrix(X[~tr], PROPENSITY_FEATURES))
    return pd.Series(out, index=p.index, name='league_p_swing')


def saved_swing_probability(p: pd.DataFrame, refit: bool = False) -> pd.Series:
    """The saved propensity if it covers exactly these pitches; otherwise fit and save it."""
    if not refit and PROPENSITY_FILE.exists():
        saved = pd.read_parquet(PROPENSITY_FILE)
        if len(saved) == len(p):
            m = p[PITCH_KEY].merge(saved, on=PITCH_KEY, how='left')['league_p_swing']
            if m.notna().all():
                print(f'league swing propensity: loaded {PROPENSITY_FILE.name}')
                return pd.Series(m.to_numpy(), index=p.index, name='league_p_swing')
    print('league swing propensity: fitting (5 cross-fitted models) ...')
    s = league_swing_probability(p)
    pd.concat([p[PITCH_KEY], s], axis=1).to_parquet(PROPENSITY_FILE, index=False)
    return s


def top_decisions(p: pd.DataFrame, qualified) -> pd.DataFrame:
    """Each qualified hitter's best and costliest decisions, per output.

    Ranked by value over a typical hitter, not by `signed_edge` itself. Ranked
    by `signed_edge`, the best list is almost all 3-2 takes of pitches well off
    the plate: the most is at stake there, but everyone takes them. A typical
    hitter swings with probability `p`, so his expected decision value is
    `(2p - 1) * edge`; the credit is the hitter's `signed_edge` minus that, which
    is near zero for a choice nearly everyone makes, and largest for a right
    call most hitters get wrong.
    """
    cols = ['batter', 'game_date', 'count', 'pitch_type', 'plate_x_bat', 'plate_z_norm',
            'in_zone', 'swing', 'outcome', 'league_p_swing', 'game_pk', 'at_bat_number', 'pitch_number']
    q = p[p['batter'].isin(qualified)]
    frames = []
    for out in OUTPUTS:
        v = f'signed_edge_{out}'
        q = q.assign(over_typical=q[v] - (2 * q['league_p_swing'] - 1) * q[f'edge_{out}'])
        keep = cols + [f'q_swing_{out}', f'q_take_{out}', v, 'over_typical']
        best = q.sort_values('over_typical', ascending=False).groupby('batter').head(TOP_N)[keep]
        worst = q.sort_values('over_typical').groupby('batter').head(TOP_N)[keep]
        frames.append(pd.concat([best.assign(kind='best'), worst.assign(kind='worst')]).rename(columns={
            v: 'signed_edge', f'q_swing_{out}': 'q_swing', f'q_take_{out}': 'q_take'}).assign(output=out))
    return pd.concat(frames, ignore_index=True)


def at_bat_table(p: pd.DataFrame, qualified) -> pd.DataFrame:
    """Every pitch each qualified hitter saw, scored or not, for the at-bat page.

    Starts from the season's cached pitches rather than the scored ones, so a
    pitch with nothing to judge still takes its place in the at-bat. `why_not`
    says why it has no score. Sorted by hitter, so one hitter can be read
    without loading the rest. A hitter who came in mid at-bat gets only the
    pitches he saw.
    """
    raw = pd.read_parquet(D.CACHE_DIR / f'{SEASON}.parquet')
    raw = F.add_release_angle(D.add_common_zone(raw[raw['batter'].isin(qualified)]))
    scores = p[PITCH_KEY + ['league_p_swing', 'p_whiff', 'p_foul', 'p_bip', 'runs_whiff', 'runs_foul', 'runs_bip',
                            'q_swing_personalized', 'q_take_personalized', 'signed_edge_personalized']]
    t = raw.merge(scores.rename(columns=lambda c: c.removesuffix('_personalized')),
                  on=PITCH_KEY, how='left', validate='one_to_one').sort_values(['batter'] + PITCH_KEY)
    desc, event = t['description'].astype(str), t['events'].astype('object')
    event = event.where(event.notna() & (event.astype(str) != 'nan'))
    ending = event.map(lambda e: EVENT_NAMES.get(e, str(e).replace('_', ' ')), na_action='ignore')
    result = desc.map(RESULT_NAMES).fillna(desc)
    in_play = desc.eq('hit_into_play') & ending.notna()
    alone = ending.isna() | event.eq('truncated_pa') | (ending.str.capitalize() == result)
    result = result.where(alone, result + ', ' + ending.fillna(''))
    result = result.where(~in_play, ending.str.capitalize())

    scored = t['signed_edge'].notna()
    auto = desc.isin(D.NON_DECISION)
    why = np.select([scored, auto, t['plate_x'].isna(), t['release_extension'].isna()],
                    ['', 'No pitch was thrown, so there was no decision to judge.',
                     'This pitch was not tracked, so its value cannot be estimated.',
                     'The release point was not tracked, so its value cannot be estimated.'],
                    default='This pitch could not be scored.')
    home = t['inning_topbot'].astype(str).eq('Bot')
    last_first = t['player_name'].astype(str).str.split(', ', n=1)
    pa = [t['batter'], t['game_pk'], t['at_bat_number']]
    out = pd.DataFrame({
        'batter': t['batter'], 'pitcher': t['pitcher'], 'game_pk': t['game_pk'], 'game_date': t['game_date'],
        'at_bat_number': t['at_bat_number'], 'pitch_number': t['pitch_number'], 'inning': t['inning'],
        'opponent': np.where(home, 'vs. ' + t['away_team'].astype(str), 'at ' + t['home_team'].astype(str)),
        'pitcher_name': last_first.map(lambda n: ' '.join(n[::-1])), 'stand': t['stand'].astype(str),
        'count': t['balls'].astype(int).astype(str) + '-' + t['strikes'].astype(int).astype(str),
        'pitch': t['pitch_type'].astype('object').map(PITCH_NAMES).fillna('Unknown pitch'),
        'mph': t['release_speed'], 'x': t['plate_x'], 'z': t['plate_z'],
        'zone_top': t['zone_top'], 'zone_bot': t['zone_bot'],
        'swing': desc.isin(D.SWING_DESCRIPTIONS), 'result': result,
        'ending': ending.groupby(pa).transform('last').fillna('not finished'),
        'bunt': desc.isin(BUNTS) | event.isin(['sac_bunt', 'sac_bunt_double_play']),
        'scored': scored, 'why_not': why,
        **{c: t[c] for c in ('q_swing', 'q_take', 'signed_edge', 'p_whiff', 'p_foul', 'p_bip',
                             'runs_whiff', 'runs_foul', 'runs_bip', 'league_p_swing')},
        **{c: t[c] for c in W.AS_THROWN},          # what the what-if mode keeps as thrown
    })
    # Locations keep full precision: a rounded one can land on the next grid node or tree split.
    small = out.select_dtypes('float').columns.difference(['x', 'z', 'zone_top', 'zone_bot'])
    out[small] = out[small].astype('float32')
    return out.reset_index(drop=True)


def surface_table(qualified) -> pd.DataFrame:
    """Each qualified hitter's hot zone and contact tendencies by location, as the models saw them."""
    history = D.drop_pitchers_batting(D.load_seasons(range(SEASON - F.PRIOR_WINDOW, SEASON)))
    return W.hitter_surfaces(D.add_zone_frame(history.dropna(subset=['plate_x_mid', 'plate_z_mid'])), qualified)


def arsenal_table() -> pd.DataFrame:
    """Every pitcher's typical pitches this season, for the what-if mode's pitch type menu."""
    t = W.arsenals(F.add_release_angle(pd.read_parquet(D.CACHE_DIR / f'{SEASON}.parquet')))
    return t.assign(pitch=t['pitch_type'].map(PITCH_NAMES))


def main(refit: bool = False) -> None:
    hitters, p = load()
    OUT.mkdir(exist_ok=True)
    p['league_p_swing'] = saved_swing_probability(p, refit)
    tables = {
        'hitters': hitter_table(hitters, p),
        'location': location_grid(p),
        'counts': count_table(p),
        'dates': date_table(p),
        'top_decisions': top_decisions(p, hitters['batter']),
        'at_bats': at_bat_table(p, hitters['batter']),
        'surfaces': surface_table(hitters['batter']),
        'arsenals': arsenal_table(),
    }
    gap = W.check(tables['at_bats'], tables['surfaces'], load_output(MODEL_DIR, 'personalized'))
    assert gap < 1e-5, f'the what-if mode does not reproduce the saved values (off by up to {gap:.2g} runs)'
    print(f'what-if check: unmoved pitches match their saved values to within {gap:.1g}')
    # League averages per pitch, for reference lines.
    tables['league'] = pd.DataFrame([{f'value_{o}': p[f'signed_edge_{o}'].mean() for o in OUTPUTS}
                                     | {'season': SEASON, 'pitches': len(p)}])
    for name, t in tables.items():
        t.to_parquet(OUT / f'{name}.parquet', index=False)
        print(f'{name:14s} {len(t):>8,} rows')


if __name__ == '__main__':
    main(refit='--refit' in sys.argv[1:])
