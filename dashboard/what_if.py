"""Score a real pitch again after moving it, or changing its count or type.

Runs the saved personalized output live, for the At-bat page's what-if mode.
Everything about the pitch that is not changed -- speed, movement, type, release
point, handedness -- stays as thrown. Another pitch type brings its own speed,
movement and release point: what that pitcher typically threw (`arsenals`), since
a new label on the same flight would describe a pitch that does not exist. The hitter's hot zone and his whiff and
foul tendencies do change, because they depend on location; `build_data.py`
saves them on the grid `src.features` builds them on.

An unmoved pitch gets exactly its saved values. `check` tests that, and
`build_data.py` runs it on every build.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import data as D, features as F
from src.decomposition import RUN_PIECES

COUNTS = ['0-0', '1-0', '2-0', '3-0', '0-1', '1-1', '2-1', '3-1', '0-2', '1-2', '2-2', '3-2']
#: Hitter features that depend on location, one saved column each.
SURFACES = ['hot_zone', 'prior_whiff', 'prior_foul']
#: Pitch features that stay as thrown, beyond the ones the at-bat table already shows.
AS_THROWN = ['pitch_type', 'p_throws', 'release_speed', 'pfx_x', 'pfx_z'] + F.RELEASE_FEATURES
#: What another pitch type replaces, and the fewest pitches a typical one is taken from.
MEASURES = [c for c in AS_THROWN if c not in ('pitch_type', 'p_throws')]
MIN_THROWN = 20
NOT_A_TYPE = ['PO', 'UN']          # pitchouts and unclassified pitches
#: Spots the map is scored at, catcher's view, in feet.
MAP_X = np.round(np.arange(-2.2, 2.2001, 0.1), 1)
MAP_Z = np.round(np.arange(0.1, 4.5001, 0.1), 1)


def hitter_surfaces(history: pd.DataFrame, batters) -> pd.DataFrame:
    """Each hitter's location surfaces at every grid node, from `history`'s seasons.

    `history` is the two seasons before the one being scored, in the batter's
    frame. A hitter without enough of it gets the league value, as in the models.
    """
    batters = [int(b) for b in batters]
    columns = {}
    for rows, values, names in ((F.balls_in_play(history), ['launch_speed'], ['hot_zone']),
                                (F.swings_with_outcome(history), ['_whiff', '_foul'], ['prior_whiff', 'prior_foul'])):
        per_batter, league = F.value_surface(rows, values)
        grids = F.surface_on_grid(({b: v for b, v in per_batter.items() if b in set(batters)}, league))
        everyone = np.concatenate([grids.get(b, np.tile(league, (len(F.GRID_NODES), 1))) for b in batters])
        columns |= {name: everyone[:, k] for k, name in enumerate(names)}
    n = len(F.GRID_NODES)
    return pd.DataFrame({'batter': np.repeat(batters, n), 'node': np.tile(np.arange(n), len(batters)), **columns})


def arsenals(season: pd.DataFrame) -> pd.DataFrame:
    """Each pitcher's typical pitch of every type, separately to left- and right-handed hitters.

    `season` is every pitch of the season, with `add_release_angle`'s columns.
    Typical = the median of each measurement; `thrown` is how many pitches it is
    from. Types thrown fewer than `MIN_THROWN` times to that side are left out.
    """
    d = season.dropna(subset=MEASURES + ['pitch_type'])
    d = d[~d['pitch_type'].astype(str).isin(NOT_A_TYPE)]
    by = ['pitcher', 'p_throws', 'stand', 'pitch_type']
    g = d.assign(**{c: d[c].astype(str) for c in by[1:]}).groupby(by)[MEASURES]
    return g.median().assign(thrown=g.size()).query('thrown >= @MIN_THROWN').reset_index()


def as_type(pitch: pd.Series, typical: pd.Series) -> pd.Series:
    """`pitch` thrown as another type: same spot and count, `typical`'s type and measurements."""
    out = pitch.copy()
    for c in ['pitch_type'] + MEASURES:
        out[c] = typical[c]
    return out


def score(pitches: pd.DataFrame, surface: pd.DataFrame, models) -> pd.DataFrame:
    """Both values and the swing's pieces for `pitches`, all by one hitter.

    `pitches` needs `x`, `z` (catcher's view, feet), `zone_top`, `zone_bot`,
    `stand`, `count` and the `AS_THROWN` columns; `surface` is his rows of
    `hitter_surfaces`, in node order.
    """
    f = D.add_zone_frame(pitches.rename(columns={'x': 'plate_x', 'z': 'plate_z'}))
    node = F.grid_node(f['plate_x_bat'].to_numpy(), f['plate_z_norm'].to_numpy())
    for c in SURFACES:
        f[c] = surface[c].to_numpy()[node]
    f['count'] = pd.Categorical(f['count'].astype(str), categories=sorted(COUNTS))
    for c in ('stand', 'p_throws', 'pitch_type'):
        f[c] = f[c].astype(str).astype('category')      # the saved models match categories by name
    out = models.contributions(f)
    out['q_swing'] = out[RUN_PIECES].sum(axis=1)
    out['q_take'] = models.predict(f, 'take')
    out['edge'] = out['q_swing'] - out['q_take']
    return out


def moved(pitch: pd.Series, x, z, count: str) -> pd.DataFrame:
    """`pitch` repeated at each spot `(x, z)`, in `count`."""
    x, z = np.atleast_1d(x), np.atleast_1d(z)
    f = pd.DataFrame([pitch] * len(x)).reset_index(drop=True).infer_objects()
    return f.assign(x=x, z=z, count=count)


def map_spots() -> tuple[np.ndarray, np.ndarray]:
    """Every map spot as flat `x`, `z` arrays, a row of the map at a time."""
    x, z = np.meshgrid(MAP_X, MAP_Z)
    return x.ravel(), z.ravel()


def check(at_bats: pd.DataFrame, surfaces: pd.DataFrame, models) -> float:
    """Largest gap between the saved values and the same pitches scored here, unmoved."""
    grids = dict(tuple(surfaces.groupby('batter')))
    worst = 0.0
    for batter, pitches in at_bats[at_bats['scored']].groupby('batter'):
        new = score(pitches, grids[batter], models)
        for c in ('q_swing', 'q_take', 'p_whiff', 'p_foul', 'p_bip') + tuple(RUN_PIECES):
            gap = (new[c] - pitches[c]).abs()
            worst = max(worst, float(gap.max()) if gap.notna().all() else np.inf)
    return worst
