# Findings

What the data established, separate from what we planned to do about it. Every
number here was measured in one of the notebooks and can be reproduced by
running it.

**Every model result is held out.** Each variant is fitted on rolling-origin
folds and each of 2023, 2024 and 2025 is scored by a model that never saw it;
year-over-year and next-season checks use the 2023→24 and 2024→25 pairs.
Generic variants train from 2021; whenever a personalized variant is in a
comparison, every row trains from 2022 and uses 2021 only as prior data. Every
version uses one learner: XGBoost, depth 7, learning rate 0.05, rounds set by
early stopping on 10% of training games.

**2026 is not an untouched test.** It is excluded from everything here, but
earlier versions of the project scored it: they printed a 2026 leaderboard and
averaged the 2025→26 pairs into the headline means that informed the choice of
metric and features. Re-making those decisions on the folds changes the
evidence, not that history. 2026 will be reported as a previously inspected,
out-of-regime evaluation (the first ABS season); the confirmatory test is
2027, a season no version has seen. That does not keep 2026 out of training:
once 2027 is complete, 2026 becomes ordinary data — a training season, and a
held-out fold (train through 2025, score 2026) for model selection, the only
one in the ABS regime. The final model is fitted through 2026 and scores 2027
once, after every decision is locked.

**One data version.** Statcast revised `delta_run_exp`, the source of every
target, between the October 2026 model runs and the 30 December 2026 download:
its values now depend on the ballpark. Everything here, model results included,
is measured on the December download with the corrected pitcher filter (v1–v6 and
the final models were re-run on 31 December 2026). No design decision changed;
figures quoted in older commits differ slightly.

---

## How models are chosen

The player-metric checks — construct partials, split-half, YoY, Zone% and
next-season — show whether a score is stable and plausible. They cannot show a
model estimates well: a score that tracked batting average would pass every
reliability check, and a feature can raise next-season validity simply by
importing hitting ability. So models are chosen by a rule fixed before the
re-runs:

1. **Accuracy decides.** Held-out squared error of two variants on the same
   pitches, with a 95% interval from resampling games. A swing's error is
   mostly outcome luck, but the luck adds the same amount to both variants, so
   the paired difference is the difference in how far each is from the true
   expected run value. A variant wins if it is better on at least one action
   and worse on neither; an interval spanning 0 is a tie, and the simpler model
   stays.
2. **Calibration checks the winner** — observed against predicted, grouped by
   predicted value, with an interval — because the decision score uses the size
   of each value, not only its sign.
3. **Guardrails.** The player checks, with hitter-resampled intervals on each
   difference, flag a change for discussion and never choose a model.

The metric choice is the exception: there the model is held fixed, so accuracy
cannot differ and the player checks are the only evidence.

One choice departs from the rule: `signed_edge` is kept although
`correct_decision` wins the metric criterion (see "Choosing the per-pitch
score"). A second used to: the generic output adopted the in-play event
classifier on a tie (v5). On the revised data it wins, narrowly.

---

## Results

The score is reported two ways (built in `v5_in_play.ipynb`,
`v6_shrink.ipynb` and `v7_release_angle.ipynb`):

| output | question | chase\|zs | zs\|chase | split-half | YoY R² | Zone% \|r\| | next-season |
|---|---|---|---|---|---|---|---|
| **generic** | a good decision for a typical hitter? | −0.911 | 0.693 | 0.822 | 0.585 | 0.281 | 0.085 |
| **personalized** | a good decision for *this* hitter? | −0.888 | 0.627 | 0.838 | 0.603 | 0.227 | 0.135 |

Both value a swing by decomposing it — `P(whiff)·RE(whiff) + P(foul)·RE(foul) +
P(in play)·E[value | in play]` — and a ball in play by the odds of each event,
`Σ P(event)·RE(event, count)`, on the full pitch frame with release point, scored
with `signed_edge`. The personalized model adds the hitter's hot zone to the
in-play-event model and his whiff and foul tendencies to the outcome classifier,
and keeps about 70% of what they add to the swing value (k = 0.70; see
"Shrinking personalization"). It is the most accurate model found (swing MSE
2.19% below a count-only predictor, against 1.98% generic); its score is more
reliable, less contaminated and more predictive, and tracks plate discipline a
little less — by design. The two correlate 0.970 across hitter-seasons
(v6). Both are refitted on every
development season and saved in `final_models.ipynb` (see "Final models and
2026").

**Each version**, held out on the same personalized folds and learner. v1 and
v2 score the value of the action taken, as designed; v3–v7 score
`signed_edge`. The model columns compare across every row; the player checks
compare within a metric.

| version | swing MSE vs count-only | swing calibration slope | take MSE vs count-only | chase\|zs | zs\|chase | split-half | YoY R² | Zone% \|r\| | next-season |
|---|---|---|---|---|---|---|---|---|---|
| v1 — location, count | −1.59% | 1.067 | −67.5% | −0.892 | 0.686 | 0.766 | 0.541 | 0.117 | 0.126 |
| v2 — + binary hull (both models) | −1.61% | 1.057 | −67.4% | −0.804 | 0.553 | 0.798 | 0.544 | 0.061 | 0.122 |
| v3 — full pitch frame + hot zone | −1.93% | 1.037 | −70.2% | −0.884 | 0.655 | 0.846 | 0.633 | 0.173 | 0.158 |
| v4 generic | −1.93% | 1.056 | −70.2% | −0.915 | 0.711 | 0.818 | 0.586 | 0.272 | 0.094 |
| v4 personalized | −2.09% | 0.977 | −70.2% | −0.862 | 0.582 | 0.849 | 0.619 | 0.187 | 0.164 |
| v5 generic — + in-play events | −1.94% | 1.016 | −70.2% | −0.911 | 0.691 | 0.819 | 0.585 | 0.280 | 0.088 |
| v5 personalized — + in-play events | −2.12% | 0.957 | −70.2% | −0.864 | 0.572 | 0.846 | 0.612 | 0.202 | 0.152 |
| v6 personalized — shrunk toward generic | −2.16% | 1.008 | −70.2% | −0.887 | 0.623 | 0.835 | 0.603 | 0.226 | 0.137 |
| **v7 generic** — + release point | −1.98% | 1.014 | −70.3% | −0.911 | 0.693 | 0.822 | 0.585 | 0.281 | 0.085 |
| **v7 personalized** — + release point | −2.19% | 1.005 | −70.3% | −0.888 | 0.627 | 0.838 | 0.603 | 0.227 | 0.135 |

- **v1 → v2: not a better model.** The hull improves the swing model by 0.015%
  of MSE and worsens the take model by 0.37%, since v2 feeds a contact feature
  to a model of an umpire's call. Its score gains reliability and loses
  construct validity (zone-swing | chase 0.686 → 0.553).
- **v1 → v3: better on every model column.** The pitch frame and the hot zone
  together; the step-by-step accuracy is in "The feature ladder". Under
  `signed_edge` the score becomes more reliable, less contaminated and more
  predictive, at a construct cost that comes from the hot zone. v3's row is its
  selected model as that notebook reports it — recalibrated on early-stopping
  games, a step later found not to help; as fitted, its player checks differ by
  at most 0.005.
- **v3 → v4: a better swing model.** Decomposing the swing, with v3's features,
  cuts swing MSE 0.111%; contact priors a further 0.054% (the personalized
  output). The generic output drops hitter features and is about as accurate as
  v3, with the strongest construct validity of any `signed_edge` row.
- **v4 → v5: a ball in play as events.** More accurate for the personalized
  output (−0.033%) and, narrowly, the generic one (−0.017%); both adopt it (see
  "Valuing a ball in play as events").
- **v5 → v6: personalization at about 70% strength.** The personalized swing
  value shrunk toward the generic one is more accurate in every held-out season
  (−0.038%) and calibrated (see "Shrinking personalization"). The generic output
  is unchanged.
- **v6 → v7: release point.** More accurate on swings and takes for both
  outputs, with the scores almost unchanged (see "Release point and approach
  angle").

---

## Choosing the per-pitch score

Every candidate is built from the same counterfactual pair, `q_swing` and
`q_take`, so the models are identical and only the aggregation differs.

| score | definition |
|---|---|
| `chosen_value` | value of the action taken |
| **`signed_edge`** | **`Q_chosen − Q_alternative` — how much better the choice was** |
| `regret` | `max(0, −signed_edge)`; zero whenever the hitter was right |
| `close_weighted` | signed correctness weighted by how close the call was |
| `correct_decision` | ±1, no magnitude |

On v1's features, generic folds:

| score | chase\|zs | zs\|chase | split-half | YoY R² | Zone% \|r\| | next-season |
|---|---|---|---|---|---|---|
| `chosen_value` | −0.892 | 0.691 | 0.767 | 0.541 | 0.124 | 0.122 |
| `signed_edge` | −0.921 | 0.705 | 0.820 | 0.597 | 0.301 | 0.080 |
| `regret` | −0.834 | 0.539 | 0.798 | 0.583 | 0.501 | 0.021 |
| `close_weighted` | −0.720 | 0.817 | 0.604 | 0.327 | 0.042 | 0.099 |
| `correct_decision` | **−0.954** | **0.910** | **0.824** | 0.584 | 0.248 | 0.108 |

**By the criterion fixed before the numbers — construct validity first —
`correct_decision` wins**, and still does with the hot zone added (−0.956 /
+0.908). As `close_weighted`'s kernel widens it converges on `correct_decision`
(correlation 0.997 at scale 0.8). The run-value magnitude carries the pitch-mix
bias: `signed_edge` pays about eight times more per pitch for an obvious take
(+0.084 runs) than for getting a genuinely close call right (+0.011).

**`signed_edge` is selected anyway, as a trade.** It keeps the run-value
magnitude every published metric uses — SwRV, SOTO, Nestico's Decision Value,
Creally's wDV, EAGLE all report run value per 100 pitches. A sign-based score
treats a razor-thin call and an obvious blunder alike and barely registers a
feature that changes how much a swing is worth without flipping the decision. On
these features its Zone%
|r| is 0.301, a hair past the ≈0.3 veto; on the outputs in use it is 0.281 and
0.227.

### The contamination problem

Magnitude-weighted scores can be contaminated by pitch mix. Zone% against the
score, with something held fixed (`v3.ipynb`; "v3" is that notebook's selected
model — the direct regression on the full pitch frame with the hot zone, as
recalibrated there). The two outputs are measured the same way in
`v5_in_play.ipynb` and `v6_shrink.ipynb`, below.

| model | score | raw | \| correct-decision rate | \| chase, zone-swing | \| production |
|---|---|---|---|---|---|
| v1 features | `signed_edge` | 0.301 | 0.181 | 0.003 | 0.399 |
| v1 features | `correct_decision` | 0.248 | *(circular)* | 0.163 | 0.335 |
| v3 | `chosen_value` | −0.169 | −0.418 | −0.452 | −0.037 |
| v3 | `signed_edge` | 0.173 | −0.068 | −0.245 | 0.305 |
| v3 | `regret` | 0.556 | 0.603 | 0.532 | 0.589 |
| v3 | `correct_decision` | 0.229 | *(circular)* | 0.040 | 0.329 |

**The answer depends on the control, so no control settles it.** Each is a
screen: the correct-decision rate comes from the same model's Δ (and *is*
`correct_decision`), and chase and zone-swing rates vary with how hard the
pitches a hitter sees are.

**The raw Zone% test is lenient.** Better hitters are thrown fewer strikes
(corr(Zone%, production) = −0.230), so holding production fixed raises every
score's correlation — `signed_edge`'s from 0.173 to 0.305.

**`correct_decision` is cleaner on v1's features but not on v3's**; the hot zone
closes the gap.

**On the outputs** (`v5_in_play.ipynb`; the shrunk row from `v6_shrink.ipynb`):

| output | score | raw | \| correct-decision rate | \| chase, zone-swing | \| production |
|---|---|---|---|---|---|
| generic | `signed_edge` | 0.280 | 0.136 | −0.034 | 0.383 |
| generic | `correct_decision` | 0.247 | *(circular)* | 0.112 | 0.341 |
| personalized, unshrunk | `signed_edge` | 0.202 | −0.048 | −0.186 | 0.338 |
| personalized, unshrunk | `correct_decision` | 0.259 | *(circular)* | 0.087 | 0.361 |
| **personalized, shrunk** | `signed_edge` | 0.226 | 0.002 | −0.156 | 0.355 |

The same pattern: **without hitter features `signed_edge` is the more
contaminated score** — the generic output's is the highest of any score here,
0.383 with production held fixed — **and with them it is the less contaminated
one** (unshrunk personalized 0.202 raw and 0.338 against 0.259 and 0.361 for
`correct_decision`). The shrunk output sits between the two it blends (0.226 and
0.355); adding release point (v7) leaves raw Zone% unchanged. A hitter's
opportunities feed the magnitude of his edges unless the model knows what that
hitter does with them.

**Rescaling cannot fix it** — z-score, OPS+-style ratio and percentile rank
correlate 0.9997 or more.

**Three attempts to remove it at the source failed:**

1. **`regret`** — its largest losses are hittable pitches taken, so more strikes
   mean more regret: the worst contamination of any candidate (0.501).
2. **Departure weighting** — `(swung − P(league swings)) × edge`. The mean
   payout is ~0 in every region and it is the most reliable score tested
   (split-half 0.866, YoY 0.657), but raw Zone% rises to 0.328 and next-season
   validity falls to 0.091.
3. **Opportunity standardization** — a hitter's mean within region × count
   strata (± pitch family), reweighted to the league mix. It raises raw Zone%
   (0.173 → 0.222 / 0.203) and the production-held figure (0.305 → 0.350 /
   0.335) and costs construct validity; only the behaviour-held figure moves
   toward zero. The mix *across* these strata is not what drives the
   contamination; mix at a finer grain is untested.

The contamination is **a real, unsolved limitation that the published metrics
share** — it is what retired SOTO.

---

## The feature ladder

Personalized folds, `signed_edge`, direct regression as fitted, each rung a
complete feature set (the hull and the surface estimate the same thing, so they
are never combined). Paired accuracy is each rung against the one it replaces;
negative = better.

| rung | swing MSE (95% interval) | take MSE | chase\|zs | zs\|chase | YoY R² | Zone% \|r\| | next-season |
|---|---|---|---|---|---|---|---|
| location, count (v1) | — | — | −0.922 | 0.705 | 0.598 | 0.301 | 0.081 |
| + hull (v2), vs v1 | −0.019% (−0.034, −0.008) | tie | −0.916 | 0.695 | 0.593 | 0.285 | 0.083 |
| full pitch frame, vs v1 | −0.256% (−0.288, −0.229) | −8.5% | −0.918 | 0.714 | 0.590 | 0.275 | 0.098 |
| + hot-zone surface, vs frame | −0.081% (−0.113, −0.057) | tie | −0.881 | 0.656 | 0.633 | 0.168 | 0.160 |
| surface in both models, vs swing-only | tie | +0.40% | −0.876 | 0.647 | 0.635 | 0.158 | 0.162 |

**Every pitch-frame group makes a better model** (generic folds): the batter
frame cuts take MSE 7.3% and swing MSE 0.13%, handedness takes 0.8%, pitch
characteristics takes 0.5% and swings 0.14%. A location-binned check had
suggested pitch characteristics added nothing to the swing model — it could not
see them, because it averages over everything within a location cell.

**The hot zone belongs in the swing model only.** On the same base model
(batter-frame location and count) it improves the swing model over five times
as much as the hull — 0.067% of MSE against 0.012% — and beats the hull head to
head. In the take model it makes that model worse (by 0.46%).

**The guardrails move with the surface**: YoY, Zone% and next-season improve,
while construct validity slips (−0.918 / +0.714 → −0.881 / +0.656), all with
intervals excluding zero. A better estimate of what a swing is worth to this
hitter partly moves the score toward "is he a good hitter". Under
`chosen_value` the same surface collapses construct validity (−0.589 / +0.399).

---

## The swing and take models

**Both beat a count-only predictor decisively** (v1's features, generic
folds): take MSE 67.5% lower, swing MSE 1.6% lower, every interval far from zero.
The swing figure is small because most of a swing's squared error is outcome
luck, not because the model learns little; paired comparisons cancel that luck.

**v1's fixed settings under-trained the swing model.** With learning rate 0.01
and 200 rounds its predictions were compressed — calibration slope, grouped by
predicted value, 1.18–1.26 with every interval above 1. Early stopping brings it
to 1.01–1.10 (`v1_baseline.ipynb`). Hyperparameters are pipeline, not design, so
every version uses the early-stopping learner.

**Calibration: two repairs failed, the third worked.** A linear map fitted on
early-stopping games left swing MSE unchanged and swing calibration worse in two
of three seasons; one fitted on the previous held-out season made MSE
worse — the residual moved from fold to fold, so neither map could
predict it. What did not move was the personalized model's over-spread (slopes
0.940–0.976 held out, 0.953 on 2026), and shrinking toward the generic model
removed it (0.985–1.036 held out, 1.001 on 2026). The generic output is close
(0.98–1.06, slightly compressed in 2023, whose fold trains on one season); take
slopes are 0.99–1.00.

**Where `Q_swing` is extrapolated it is slightly too generous.** It can only be
checked on pitches someone swung at. On swings at pitches the league swings at
less than 10% of the time, both outputs predict about −0.061 runs against
−0.064 observed, so the most obvious chases are penalised slightly less than
they should be.

**The take model is a called-strike probability.** On held-out 2025, regressing
its predictions on a fitted `P(called strike)` within each count gives median R²
0.992, with slopes matching `RE(CS, c) − RE(ball, c)` — on 3-2, −0.584 against
an expected −0.587.

**The events are predictable even though the run value is not.** Whiff
probability predicts at AUC 0.77 held out, with velocity and movement adding
clearly over location and count (0.73 → 0.77; log loss 14.6–14.9% → 17.7–18.3%
better than the base rate).

---

## Personalization is real, and easy to measure wrongly

Hitters cannot cover the whole zone, and they do not cover the same part of it:
at the **same location** they differ by **1.71 mph** of expected exit velocity —
about **0.6× the entire league-wide location effect** (87.3–90.2 mph) — and the
modal "best cell" holds only **21%** of hitter-seasons.

**Estimator matters enormously** (EDA §6):

| estimator | YoY r |
|---|---|
| raw 4×4 bins | 0.28–0.33 |
| kernel-smoothed + empirical-Bayes shrunk | 0.63–0.68 |
| same, predicting from a two-season prior | 0.67–0.69 (one-season prior, same hitters: 0.63–0.66) |

Hitter surfaces are nearly three-dimensional — 3 principal components explain
89% of between-hitter variation — which is why pooling recovers so much.

A binary flag over the same signal — v2's convex hull — is a poor estimator of
it: 95% of the pitches it marks are in the strike zone, so it acts as a coarse
location feature rather than as personalization, and improves the model less than
a quarter as much as the continuous surface.

**And the metric has to be able to see it.** The surface moves `Q_swing` by
about 30% of its own standard deviation but flips the recommended action on only
**2.2%** of pitches. With the model held fixed (batter-frame location and
count, without → with the surface):

| metric | split-half | YoY R² | next-season | construct (chase\|zs / zs\|chase) |
|---|---|---|---|---|
| value of action taken | 0.760 → **0.919** | 0.535 → **0.720** | 0.133 → **0.291** | −0.892 / +0.687 → −0.588 / +0.399 |
| chosen minus counterfactual | 0.824 → 0.851 | 0.596 → 0.639 | 0.098 → 0.164 | −0.927 / +0.724 → −0.885 / +0.652 |
| correct decision (±1) | 0.831 → 0.835 | 0.586 → 0.585 | 0.128 → 0.147 | −0.965 / +0.927 → −0.956 / +0.908 |

**A feature and a metric cannot be evaluated independently.**

---

## Track B: decomposing the swing

`v4_decomposition.ipynb`. The decomposed model is compared with a **direct
twin** sharing everything else — score, pitch features, hitter priors, folds,
learner and the take model itself (asserted identical).

| comparison | swing MSE, paired (95% interval) |
|---|---|
| decomposed vs direct, generic | −0.085% (−0.105, −0.070) — better in every season |
| decomposed vs direct, + hot zone | −0.111% (−0.132, −0.087) |
| + contact priors, direct twin | −0.072% (−0.088, −0.054) |
| + contact priors, decomposed twin | −0.054% (−0.070, −0.039) |

**The decomposition is the better estimator**, generic and personalized, and
more stable: refit on resampled games, its Δ varies less (SD 0.0072 against
0.0086 runs for the generic twins, 0.0072 against 0.0088 with the hot zone). It
barely changes the score: the generic twins' hitter-season values correlate
0.998. An earlier version
called it a tie, because it compared the twins on the player checks alone, which
cannot see an accuracy difference that leaves the score unchanged.

**Contact priors are more accurate and move the score.** A hitter's whiff-rate
surface reproduces year to year (r ≈ 0.66–0.67; foul rate 0.43–0.47) and
improves both twins. In the decomposed twin it shifts the score toward contact
skill: zone-swing | chase 0.652 → 0.582, YoY 0.636 → 0.619, Zone% 0.163 → 0.187.
That is why the score has two outputs: the priors belong in the answer to "was
this good for *this* hitter", not in "was this good for a typical hitter".

### Valuing a ball in play as events (`v5_in_play.ipynb`)

The in-play value was first a regression of run value on balls in play. v5
predicts the odds of each event instead — single, double, triple, home run,
out, error — and weights each by its run value in the count, keeping the count
as a feature. Only that branch changes: the take model and the whiff / foul /
in-play classifier are asserted identical between the two.

| output | swing MSE, paired (95% interval) | balls in play only |
|---|---|---|
| personalized | −0.033% (−0.050, −0.012) | −0.068% (−0.112, −0.024) |
| generic | −0.017% (−0.031, −0.002) | −0.032% (−0.069, +0.003) |

**Better for both outputs, narrowly for the generic one.** The
personalized gain rests mainly on 2023 (−0.082%), whose fold trains on one
season; 2024 and 2025 tie. The guardrails move slightly the wrong way
(personalized YoY 0.619 → 0.612, Zone% 0.187 → 0.202, next-season 0.164 →
0.152), and the personalized swing model is slightly more over-spread. **Both
outputs adopt it** by the rule. On the October data the generic result was a tie
(−0.012%) and it was adopted anyway, so that the two outputs differ only in
their hitter features.

**What it learns.** Log loss improves 1.6–1.8% over the base rates (generic),
1.8–2.1% (personalized). Triples and errors stay near their base rates, as
expected. Personalization moves the event odds as it should: on pitches in a
hitter's hottest zones it raises P(home run) by 1.7 percentage points and
P(double) by 0.7, and lowers P(out) by 2.3.

### Shrinking personalization (`v6_shrink.ipynb`)

The personalized swing model was steadily over-spread: its differences between
pitches about 5% larger than what happened. v6 pulls its swing value part-way
back toward the generic model, shrinking only what personalization adds:

```
q_swing = q_generic + k · (q_personalized − q_generic)
```

k has a closed-form least-squares solution on held-out swings; each held-out
season uses a k fitted on the other two. It is stable — 0.74, 0.69 and 0.68 —
and 0.701 from all three. Refitted with release point in v7 it is 0.703, which
the final model uses.

**Adopted by the rule.** The shrunk model is more accurate in every held-out
season (−0.060%, −0.030%, −0.023%; pooled −0.038%, interval −0.046% to −0.029%)
and on 2026 (−0.053%), and calibrated. The hitter priors point the right way but
were believed about 1.4 times too strongly — two seasons of a hitter's contact
are partly luck, and he regresses toward the typical hitter. Construct validity
improves (−0.864 / +0.572 → −0.887 / +0.623); YoY (0.612 → 0.603), Zone%
contamination (0.202 → 0.226) and next-season validity (0.152 → 0.137) give a
little back.

### Release point and approach angle (`v7_release_angle.ipynb`)

Two groups of pitch features the models lacked: **release** (side in the batter
frame, height, extension) and **angle** (vertical and horizontal approach angle
at the middle of the plate). Each output is compared as it is used — the
personalized one shrunk, with k refitted for every variant — on the same pitches.

| comparison | personalized swings | generic swings |
|---|---|---|
| release vs baseline | −0.050% (−0.065, −0.036) | −0.047% (−0.061, −0.034) |
| angle vs baseline | −0.046% (−0.057, −0.033) | −0.043% (−0.054, −0.031) |
| both vs release | −0.005% (−0.013, +0.004) — a tie | −0.005% (−0.014, +0.003) — a tie |

**Release point joins the swing models.** It helps in every held-out season. The
two groups carry mostly the same information, since location, speed, movement
and release point nearly fix the angle, so the angle adds nothing on top. The
two were not tested against each other; release was chosen on a slightly larger
estimate.

**It joins the take model too**: take MSE −0.229% (−0.383, −0.080). Unlike a
hitter's contact skill, it describes the pitch the umpire is judging.

**A better model, not a different score.** Hitter-season scores correlate 0.999
with the baseline's and move by 0.3 points on average; no guardrail moves by
more than 0.002.

**Not established for new pitchers.** On pitchers absent from the training
seasons the personalized swing gain is 0.030% with an interval that includes
zero (−0.063, +0.011), against 0.054% on pitchers seen in training. A release
point nearly identifies a pitcher, so part of the gain may be recognizing him.

**Benchmarks.** O-Swing% is heavily contaminated (Zone% |r| 0.421) and weakly
predictive (0.069). Z-Swing% − O-Swing% is less contaminated than either output
(0.114) and as predictive as the personalized one (0.142 against 0.135), though
less reliable (YoY 0.557 against 0.603). **O-Swing% is the most reliable of
them all**: YoY R² 0.697, above both outputs (0.585 generic, 0.603
personalized). How often a hitter chases is a steadier trait than how much his
decisions are worth, and reliability alone does not make it the better measure.

---

## Final models and 2026

`final_models.ipynb` refits both outputs once on every development season —
generic on 2021–2025, personalized on 2022–2025 (2026 priors from 2024–25) —
saves them to `models/`, and scores 2026 from the reloaded files. 2026 was
inspected by earlier versions, so this is an **out-of-regime evaluation**, not a
clean test; nothing in the design changes because of it.

| | swing MSE vs count-only | take MSE vs count-only | swing calibration slope (95% interval) |
|---|---|---|---|
| generic | −2.02% | −74.4% | 1.002 (0.979, 1.024) |
| personalized (shrunk) | −2.24% | −74.8% | 1.001 (0.978, 1.022) |

**The models carry over to the first ABS season.** Swing accuracy matches the
held-out 2023–25 seasons; take accuracy is higher (74–75% against ~70%), as
expected when calls follow a fixed zone. Both are calibrated; without the
shrink the personalized slope would be 0.953. The score's split-half
reliability is 0.800 (generic) and 0.818 (personalized); its construct partials
are lower than held out (−0.897 / +0.666 and −0.860 / +0.559), and the two
outputs' hitter scores correlate 0.961.
Pitches whose release point was not tracked (0.07% in 2026) are not scored.

---

## The data (EDA)

Full detail in `notebooks/eda.ipynb`, whose seven sections each end in a
decision; these are the results that shape the models.

**2026 is a different measurement regime.** Statcast moved `plate_x`/`plate_z`
from front-of-plate to middle-of-plate and switched `sz_top`/`sz_bot` to the ABS
zone. The location shift is ~1 inch vertically and depends on pitch type (0.7 in
for a four-seamer, 1.5 in for a curveball), so it must be converted from the
pitch trajectory rather than offset by a constant.

**The ABS zone is exactly 27%–53.5% of batter height.** In 2026 `sz_bot/sz_top`
is 0.5047 for every batter with essentially no spread (27.0/53.5 = 0.5047). The common
zone used throughout applies that band to MLB's listed height, available for
every batter in every season. Listed height is rounded to the inch while ABS
measures it more finely, so the common zone is off by up to ~0.27 in at the top
— far less than the 0.073–0.098 ft within-batter noise of the operator-set
bounds it replaces. Without one zone, cross-era comparisons are confounded: the
ABS zone is ~2.9 in shorter than the operator-set zone it replaced.

**ABS judges "any part of the ball", not its centre** — the same convention as
the rulebook. The empirical 50% called-strike boundary sits one ball radius
outside the nominal zone. The 2026 change is the nominal zone
(2.64 in lower at the top), not the convention.

**The called zone tightened under ABS.** On the common zone the 50% boundary
went 0.190 → 0.121 ft and the effective called area shrank 8.2%, with 2026
landing on the ball radius — the called boundary converging on the true one.
The lefty strike shrank by only ~20%, as expected when a few pitches per game
are challenged. Pitchers also threw more strikes: Zone% rose from 0.441 (2021)
to 0.476 (2026) on the common zone.

**Run values barely drift.** Across all 132 (outcome, count) cells a cell's
value moves by 0.006 runs across six seasons on a pitch-weighted average, and by
at most 0.024 among the cells covering 95% of pitches. The large swings are in
rare cells (a triple or home run on 3-0), where a season holds a handful of
events — sampling noise that a per-season table would feed into the targets.
So one table fitted on each fold's training years is used for training and
held-out seasons alike: the held-out season is then graded against the same
definition of value the model learned, rather than one built from its own
outcomes.

**`delta_run_exp` is a lookup on base–out–count state and ballpark.** Within a
state its SD is 0.0025 runs; with the venue fixed too, zero. Grouping by
`(outcome, count)` averages over both parks and base–out states, whose means span
about 0.12 runs — the price of a context-neutral target.

**`field_error` is worth +0.445 runs against −0.242 for `field_out`**, close to
a single. Folding them together mis-prices 6,597 events by 0.69 runs each.

**Counterfactual support is sufficient.** The thinnest cells are 3-0 off the
plate (~22 league swings per season) but those are also the least ambiguous, so
error there cannot flip a decision. Support correlates **+0.65** with ambiguity —
the close calls have the most data.

**Exclusions.** `automatic_ball`/`automatic_strike` are non-decisions (pitch
clock and intentional walks, ~14.0k rows). 2021 carries 390 pitcher-batters
against 2–6 later, identified by facing more batters than they had plate
appearances. Overseas games are dropped; Toronto is kept.


---

## Method notes worth keeping

- **Choose models by paired held-out accuracy; use the player checks as
  guardrails.** Reliability and prediction checks cannot tell a good model from
  a stable wrong one, and pitch-level RMSE looks flat for swings only because
  of outcome luck, which a paired comparison cancels.
- **Check the learner before blaming the data.** A swing model that seemed
  unable to learn the size of location effects had simply stopped too early.
- **A check grouped by location cannot credit a feature that varies within a
  location.** It hid the value of pitch characteristics.
- **A better sub-model need not change the metric, and vice versa.** The
  decomposition improved accuracy while leaving the score unchanged; contact
  priors improved accuracy while moving the score. Measure both.
- **Select on held-out seasons, and keep the test untouched — from the first
  version on.** 2026 was inspected by earlier versions, and removing it from the
  code does not undo that.
- **One zone definition for every season.** Using each season's own
  `sz_top`/`sz_bot` changes the meaning of "in the zone" at the 2025/2026
  boundary; so does applying the ball radius on some edges and not others.
- **Shrink hitter-specific adjustments, not just hitter estimates.** The hot
  zone was already shrunk toward the league, yet the model built on it still
  overstated hitters' differences; shrinking the personalized prediction toward
  the generic one fixed accuracy and calibration together.
- **Judge a feature by the best available estimator, not the naive one.** The
  hot zone goes from r ≈ 0.30 to ≈ 0.68 with no new data.
- **Prior-window features drift when the window grows.** With every prior
  season, the hull flag fires on 14.5% of pitches in 2022 and 25.1% in 2025; a
  fixed two-season window holds it at 20–21%.
- **Judge counterfactual support by ambiguity, not raw counts.** Thin cells
  coincide with obvious decisions, where a large gap makes the call robust.
- **Report construct validity as partial correlations.** Chase rate and
  zone-swing rate correlate +0.5 through aggression, so a raw correlation
  against either is confounded.
- Hitter features for season *t* must come from seasons before *t*.
- Realized bat speed or exit velocity on the swing being graded is never a
  feature — that is execution, not decision.
- Contact quality cannot change an umpire's call: hitter features in the take
  model made it less accurate (the hull by 0.37%, the hot zone by 0.40%).
