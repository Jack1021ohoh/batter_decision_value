# Batter Decision Value

Valuing MLB hitters' swing/take decisions from Statcast pitch data, independently
of how each decision happened to turn out.

At the moment of decision a hitter faces two counterfactual action values —
`Q_swing(s)` and `Q_take(s)`, the expected change in run expectancy from
swinging or taking a given pitch in a given state. Their difference says which
action was better, and the gap between the best action and the chosen one is
the decision's cost:

```
Δ(s)    = Q_swing(s) − Q_take(s)
regret  = max(Q_swing, Q_take) − Q_chosen
```

A hitter can decide correctly and make an out, or decide badly and get a hit.
This framework separates the two.

## What is here

| | |
|---|---|
| Data | 2021–2026 regular seasons, 4.28M pitches, overseas neutral-site games excluded |
| `src/data.py` | loading, caching, cleaning, 2026 harmonization, the common strike zone |
| `src/decomposition.py` | the swing model — whiff / foul / in play — and saving / loading fitted models |
| `src/evaluate.py` | the shared harness — rolling-origin folds, paired held-out accuracy, calibration, guardrail checks |
| `notebooks/eda.ipynb` | exploratory analysis, seven sections, each ending in a decision |
| `notebooks/v1_baseline.ipynb` … `v7_release_angle.ipynb` | one notebook per model version — see [`VERSIONS.md`](VERSIONS.md) |
| **`notebooks/final_models.ipynb`** | the two outputs refitted on every development season, saved, and scored on 2026 |
| **`dashboard/`** | a Streamlit app for the 2026 scores — leaderboard, hitter pages, pitch-by-pitch at-bats, comparisons |

Every model result is **held out**: each of 2023, 2024 and 2025 is scored by a
model that never saw it. 2026 is kept out of model selection, but it is not a
clean test: earlier versions of this project scored it, printed a 2026
leaderboard, and averaged its pairs into the headline figures that informed the
metric and feature choices. It is reported as a previously inspected,
out-of-regime evaluation — the first ABS season. A confirmatory test needs a
season no version has seen, so 2027 is the test season. That does not keep 2026
out of training: once 2027 is complete, 2026 becomes ordinary data — a training
season and an extra held-out fold for model selection, the only one in the ABS
regime — and the final model is fitted through 2026, with every decision
locked before 2027 is scored once.

**Models are chosen by accuracy, not by how the score looks.** Between two
variants, held-out squared error on the same pitches decides, with a 95%
interval from resampling games; calibration checks the winner; the
player-metric checks (below) are guardrails. They show a score is stable and
plausible, but cannot show a model is right.

### The two outputs

| output | question | chase \| zone-swing | zone-swing \| chase | split-half | YoY R² | Zone% \|r\| | next-season partial r |
|---|---|---|---|---|---|---|---|
| **generic** | a good decision for a typical hitter? | −0.911 | 0.693 | 0.822 | 0.585 | 0.281 | 0.085 |
| **personalized** | a good decision for *this* hitter? | −0.888 | 0.627 | 0.838 | 0.603 | 0.227 | 0.135 |

Both model a swing as what it produces — a whiff, a foul, or a ball in play —
and a ball in play as one of six events (single, double, triple, home run, out,
error), each weighted by its run value in the count. Both use the full pitch
frame (batter-frame location, handedness, velocity, movement, pitch type,
release point) and score each decision with `signed_edge`, the value of the
chosen action minus the alternative. The personalized model adds each hitter's
hot zone to the in-play-event model and his whiff and foul tendencies to the
outcome model, and keeps about 70% of what those add (k = 0.70): taken at full
strength they overstated hitters' differences, as noisy two-season estimates do.
It is the most accurate model found; its score is more reliable, less
contaminated and more predictive, and tracks plate discipline a little less — by
design, since the right decision for a hitter who punishes strikes differs from
the right decision for a typical one. The two scores are close: they correlate
0.970 across hitter-seasons (measured in v6).

### The final models

`final_models.ipynb` refits both outputs on every development season — generic
on 2021–2025, personalized on 2022–2025 — saves them to `models/` (gitignored),
and scores 2026 from the reloaded files. On 2026, out of regime, they hold up:

| | swing MSE vs count-only | take MSE vs count-only | swing calibration slope |
|---|---|---|---|
| generic | −2.02% | −74.4% | 1.002 |
| personalized | −2.24% | −74.8% | 1.001 |

The 2026 personalized leaderboard is led by Torres, Soto, Seager, Will Smith and
Nick Kurtz; Báez, Edmundo Sosa and Angel Martínez are at the bottom.

### What to keep in mind

- **The score depends partly on the pitches a hitter is thrown.** Being thrown
  more obvious balls makes good decisions easier. `signed_edge` shares this with
  the published run-value metrics, and this project has not solved it. It is
  worse for the generic output than for the personalized one.
- **The metric is a trade.** A score that only counts right and wrong decisions
  tracks plate discipline better; `signed_edge` is kept because it says how much
  each decision was worth.
- **Calibration is close.** Swing slopes are 0.97–1.03 (personalized) and
  0.97–1.06 (generic) held out, where 1 is ideal.
- **Simple rates are strong benchmarks.** O-Swing% repeats better from year to
  year (R² 0.697, against 0.585 and 0.603), and Z-Swing% − O-Swing% predicts next
  season about as well as the personalized output (0.142 against 0.135) and is
  less affected by the pitches seen.

### Read more

[`VERSIONS.md`](VERSIONS.md) follows the models from v1 to v7: what each version
changed, what it gained and what was decided.
[`FINDINGS.md`](FINDINGS.md) collects what the data established — results, the
metric analysis, what the EDA found (including the 2026 ABS measurement
regime), and the method notes worth carrying forward.
[`mlb_swing_decision_related_work.md`](mlb_swing_decision_related_work.md)
reviews the public and academic work this builds on (Yee–Deshpande, EAGLE,
SEAGER, SwRV, SOTO, Nestico, Creally, Vock & Vock).

## Getting started

```bash
uv sync
brew install libomp          # macOS: LightGBM needs the OpenMP runtime
```

Then fetch the data (slow — a full season per call) and build the cache:

```bash
uv run jupyter lab           # run notebooks/data_fetch.ipynb, editing YEARS
uv run python -c "from src.data import build_cache; build_cache(range(2021, 2027))"
```

```python
from src.data import load_seasons, add_zone_frame
df = add_zone_frame(load_seasons(range(2021, 2027)))
```

`load_seasons()` applies the 2026 harmonization and the cleaning rules, so
every analysis starts from the same definitions.

### Using the saved models

After running `notebooks/final_models.ipynb`:

```python
from src.decomposition import load_output
from src.baselines import predict_both
from src import decision as DEC

model = load_output('models', 'personalized')       # or 'generic'; personalized comes back shrunk
scored = DEC.add_scores(predict_both(pitches, model))   # q_take, q_swing, edge, signed_edge
```

`pitches` needs the model's features — see `models/<output>/meta.json`; the
personalized model also needs the hitter priors from `features.season_hot_zone`
and `features.season_contact_priors`, and both need the release features from
`features.add_release_angle`. The 2026 scores are already in
`models/pitch_values_2026.parquet` (per pitch, both outputs) and
`models/hitter_scores_2026.parquet` (per qualified hitter, with names).

### Dashboard

A Streamlit app over the 2026 personalized scores — the most accurate model: a
searchable leaderboard (click a name to open that hitter); a page per hitter
with Savant-style percentile rankings, his decision value by location (swings
and takes), by count and through the season, and his best and costliest
decisions (ranked against what a typical hitter does with the same pitch, so
obvious takes don't crowd the list); any at-bat pitch by pitch — click a pitch
to see what swinging and taking were worth, and how a whiff, a foul and a ball
in play add up to it, or turn on "What if?" to move the pitch or change its
count or type and score it again; two hitters side by side; and a page explaining the
method.

```bash
uv sync --group dashboard
uv run python dashboard/build_data.py     # after final_models.ipynb; about a minute; longer the first time
uv run streamlit run dashboard/app.py
```

`build_data.py` turns `models/*_2026.parquet` and the cached pitches into the
tables the app reads (`dashboard/data/`, gitignored); re-run it whenever the
final models are refitted. What-if mode also runs the saved models in `models/`
live. Launch from the
repository root: Streamlit reads its theme (the larger base font) from
`.streamlit/config.toml` in the launch directory.

## Layout

```
src/data.py                       loading, caching, cleaning, 2026 harmonization, the common zone
src/features.py                   hitter features (prior-season hull, hot zone, contact priors); release point and approach angle
src/baselines.py                  the two action models (take, swing), the shared learner, how they score a pitch
src/decomposition.py              the whiff / foul / in-play swing model; the shrunk personalized output; save / load
src/decision.py                   the per-pitch decision scores (signed_edge selected)
src/evaluate.py                   folds, paired held-out accuracy, calibration, guardrail checks

notebooks/data_fetch.ipynb        Statcast pulls (Stats API season bounds, overseas games excluded)
notebooks/eda.ipynb               exploratory analysis, §1–§7
notebooks/v1_baseline.ipynb       location + count
notebooks/v2_baseline.ipynb       v1 + nitro zone, de-leaked
notebooks/v3.ipynb                metric choice, pitch frame, take-model check, hot-zone surface
notebooks/v4_decomposition.ipynb  swing decomposition vs direct twin
notebooks/v5_in_play.ipynb        a ball in play valued as events; the two outputs
notebooks/v6_shrink.ipynb         the personalized swing values shrunk toward the generic ones
notebooks/v7_release_angle.ipynb  release point and approach angle
notebooks/final_models.ipynb      final models: fitted, saved, scored on 2026

dashboard/build_data.py           aggregates the 2026 scores into the dashboard's tables
dashboard/app.py                  the Streamlit dashboard
dashboard/what_if.py              scores a moved pitch, or a changed count or type, for the at-bat page
.streamlit/config.toml            the dashboard's theme (base font size)

models/                           saved final models and 2026 scores (gitignored)
dashboard/data/                   the dashboard's tables (gitignored)
data/                             raw CSVs and parquet cache (gitignored)

VERSIONS.md                       what each model version changed, gained and decided
FINDINGS.md                       measured results and method notes
AGENTS.md                         guidance for coding agents (CLAUDE.md imports it)
mlb_swing_decision_related_work.md
```

## Data

MLB Statcast via [pybaseball](https://github.com/jldbc/pybaseball), regular
season only. Games outside the US and Canada are excluded — international
series are played at neutral sites with temporary tracking installations.
Toronto is kept; Rogers Centre is a permanent park.
