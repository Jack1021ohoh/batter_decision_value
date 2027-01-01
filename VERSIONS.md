# Versions

How the models got from v1 to v7: what each version changed, what the held-out
seasons said, and what was decided. The current results are in
[`README.md`](README.md); the evidence by topic is in [`FINDINGS.md`](FINDINGS.md).

## Every version side by side

Held out 2023–25 on the same personalized folds and learner. v1 and v2 score
the value of the action taken, because that is their design; v3–v7 score
`signed_edge`. The model columns compare across every row; the player checks
compare within a metric.

| version | swing MSE vs count-only | swing calibration slope | take MSE vs count-only | chase \| zone-swing | zone-swing \| chase | split-half | YoY R² | Zone% \|r\| | next-season |
|---|---|---|---|---|---|---|---|---|---|
| v1 — location, count | −1.59% | 1.067 | −67.5% | −0.892 | 0.686 | 0.766 | 0.541 | 0.117 | 0.126 |
| v2 — + binary hull (both models) | −1.61% | 1.057 | −67.4% | −0.804 | 0.553 | 0.798 | 0.544 | 0.061 | 0.122 |
| v3 — full pitch frame + hot zone | −1.93% | 1.037 | −70.2% | −0.884 | 0.655 | 0.846 | 0.633 | 0.173 | 0.158 |
| v4 generic — decomposed, pitch frame | −1.93% | 1.056 | −70.2% | −0.915 | 0.711 | 0.818 | 0.586 | 0.272 | 0.094 |
| v4 personalized — + hot zone, contact priors | −2.09% | 0.977 | −70.2% | −0.862 | 0.582 | 0.849 | 0.619 | 0.187 | 0.164 |
| v5 generic (unchanged in v6) — + in-play events | −1.94% | 1.016 | −70.2% | −0.911 | 0.691 | 0.819 | 0.585 | 0.280 | 0.088 |
| v5 personalized — + in-play events | −2.12% | 0.957 | −70.2% | −0.864 | 0.572 | 0.846 | 0.612 | 0.202 | 0.152 |
| v6 personalized — shrunk toward generic | −2.16% | 1.008 | −70.2% | −0.887 | 0.623 | 0.835 | 0.603 | 0.226 | 0.137 |
| **v7 generic** — + release point | −1.98% | 1.014 | −70.3% | −0.911 | 0.693 | 0.822 | 0.585 | 0.281 | 0.085 |
| **v7 personalized** — + release point | −2.19% | 1.005 | −70.3% | −0.888 | 0.627 | 0.838 | 0.603 | 0.227 | 0.135 |

- **Model columns:** squared error against a predictor that knows only the
  count, and the swing model's calibration slope (1 is ideal).
- **chase | zone-swing** and **zone-swing | chase:** partial correlation of the
  score with chase rate and with zone-swing rate, each holding the other fixed.
  A good score has the first strongly negative and the second strongly positive.
- **split-half, YoY R²:** how well the score repeats within a season and from one
  season to the next.
- **Zone% |r|:** how much the score depends on being thrown strikes; lower is
  better.
- **next-season:** correlation with next season's production, holding this
  season's fixed.

## What each step gained

Each step against the one it replaces, on the same held-out swings (negative =
better; takes shown where they move):

| step | swing MSE, paired (95% interval) |
|---|---|
| v1 → v3's full pitch frame | −0.256% (−0.288, −0.229); takes −8.5% |
| + hot-zone surface | −0.081% (−0.113, −0.057) |
| v2's binary hull, vs v1 | −0.015%; takes +0.37% as designed (in both models) |
| decompose the swing, vs direct regression | −0.111% (−0.132, −0.087) |
| + contact priors | −0.054% (−0.070, −0.039) |
| a ball in play as events, vs regression (personalized) | −0.033% (−0.050, −0.012) |
| the same, generic | −0.017% (−0.031, −0.002) |
| keep 70% of personalization (k = 0.70), vs all of it | −0.038% (−0.046, −0.029) |
| + release point (personalized) | −0.050% (−0.065, −0.036); takes −0.23% |
| the same, generic | −0.047% (−0.061, −0.034) |

The swing figures are small because most of a swing's squared error is outcome
luck; the paired comparison cancels it, which is why most intervals sit well
away from zero. Putting hitter features in the take model made it worse every
time — contact skill cannot change an umpire's call.

## v1 — location and count

[`v1_baseline.ipynb`](notebooks/v1_baseline.ipynb)

Two models, one for swings and one for takes, that know only where the pitch was
and the count. It is the simplest design worth measuring, so it sets the floor.

**Result:** both beat a count-only predictor clearly. Its original fixed settings
left the swing model's values about a fifth too compressed.

**Decision:** every version uses early stopping instead of those settings.

## v2 — a binary hot zone: not better

[`v2_baseline.ipynb`](notebooks/v2_baseline.ipynb)

Adds a flag for pitches inside the area where the hitter did his hardest contact
in earlier seasons, in both models.

**Result:** the hull helps the swing model by 0.015% of MSE and hurts the take
model by 0.37%, because it feeds a contact feature to a model of an umpire's
call. The score gains reliability and loses construct validity (zone-swing |
chase 0.686 → 0.553): the flag mostly marks the middle of the zone, so it pulls
the score toward "is he a good hitter" more than it improves the model.

**Decision:** v2 does not replace v1. The idea survives; this estimator does not.

## v3 — the full pitch frame and a smooth hot zone

[`v3.ipynb`](notebooks/v3.ipynb)

Adds batter-frame location, handedness, velocity, movement and pitch type, turns
the binary flag into a smooth surface, and changes the score to `signed_edge`.

**Result:** better than v1 on every model column. The pitch frame cuts take MSE
by 8.5% and swing MSE by 0.26%, and the hot-zone surface, in the swing model
only, cuts swing MSE a further 0.08%. With the metric held at `signed_edge`,
v1's features score YoY 0.598, Zone% 0.301 and next-season 0.081; v3's are more
reliable (0.633), less contaminated (0.173) and more predictive (0.158), at a
construct-validity cost (−0.922 / +0.705 → −0.884 / +0.655) that comes from the
hot zone.

**Decision:** adopted, with hitter features on the swing side only. `signed_edge`
is kept as a trade, not a clean win (see "Choosing the per-pitch score" in
`FINDINGS.md`). v3's row is its selected model as that notebook reports it —
recalibrated on early-stopping games, a step later found not to help; as fitted,
its player checks differ by at most 0.005.

## v4 — the swing in three pieces, and two outputs

[`v4_decomposition.ipynb`](notebooks/v4_decomposition.ipynb)

Models a swing as a whiff, a foul or a ball in play instead of predicting its run
value directly, then adds the hitter's own whiff and foul tendencies.

**Result:** the three-way split, with v3's features unchanged, cuts swing MSE by
0.11% and barely changes the score (without hitter features, the two versions'
hitter values correlate 0.998). The whiff and foul tendencies cut it by a further
0.05%, and pull the score toward contact skill.

**Decision:** two outputs. The generic one drops hitter features and asks whether
a decision was good for a typical hitter; the personalized one keeps them and
asks whether it was good for this one.

## v5 — a ball in play as events

[`v5_in_play.ipynb`](notebooks/v5_in_play.ipynb)

Predicts the odds of each in-play event (single, double, triple, home run, out,
error) rather than regressing the run value of a ball in play.

**Result:** more accurate for the personalized model (−0.033%) and, by a narrow
margin, the generic one (−0.017%). The personalized gain rests mainly on one
fold, and the guardrails move slightly the wrong way (personalized YoY 0.619 →
0.612, Zone% 0.187 → 0.202). It also makes personalization readable: a hitter's
hot zone raises his home-run odds by up to 1.7 points and lowers his out odds by
2.3.

**Decision:** both outputs use it, so they differ only in their hitter features.

## v6 — personalization at about 70% strength

[`v6_shrink.ipynb`](notebooks/v6_shrink.ipynb)

The personalized swing model was steadily over-spread: its differences between
pitches were about 5% too large. v6 pulls its swing value about 30% of the way
back toward the generic one, `q_generic + 0.70 · (q_personalized − q_generic)`.

**Result:** more accurate in every held-out season (−0.038%) and calibrated
(slope 0.96 → 1.01). The share kept was fitted on held-out swings and came out
about the same in each season (0.68–0.74): the hitter priors point the right way
but were believed about 1.4 times too strongly, as noisy two-season estimates
are. Construct validity improves (−0.864 / +0.572 → −0.887 / +0.623); reliability
and next-season validity give a little back.

**Decision:** adopted for the personalized output. The generic one is unchanged.

## v7 — where the ball was released (current)

[`v7_release_angle.ipynb`](notebooks/v7_release_angle.ipynb)

Tests release point (side, height, extension) and the angle at which the pitch
reaches the plate.

**Result:** release point makes both models of both outputs more accurate: swings
by about 0.05%, takes by 0.23%. The angle helps almost as much alone and adds
nothing once release point is in. The scores barely move (r = 0.999). The gain is
not confirmed for pitchers the model has never seen, so part of it may be
recognizing pitchers.

**Decision:** release point joins both models; the angle is left out. This is the
version `final_models.ipynb` fits and the dashboard shows.
