# Neonatal Resuscitation — Causal Analysis Pipeline

> **Note for readers of this repository.** This is the *pre-registration*: the
> design document written before the analysis was run. It is included because
> the report claims that thresholds and design parameters were fixed in advance,
> and that claim is only checkable if the document is available.
>
> It is broader than the report. It specifies four execution blocks plus a set of
> deferred extensions (a simulator, a marginal structural model, sequential trial
> emulation) that were **not** built. The transportability analysis that became
> the report's subject is not in it at all — that came later. Code comments
> referring to "spec §N" point here.

**Build specification and execution checklist**

Author: Enrico Guerriero, University of Stavanger
Scope: Core analysis (Blocks 1–4). Simulator, MSM, and BB-layer experiments are deliberately out of scope for this build and are noted in the Appendix as future bolt-ons.

---

## 0. Purpose and framing

### The scientific claim

> Practitioners routinely estimate causal effects that are provably non-identifiable. Negative controls are the standard defence. This analysis measures what that defence is worth on real neonatal resuscitation data.

The claim is **result-independent**. Whether the forward estimates are null or significant, whether the bias floor is large or small, all outcomes are informative. This property must be preserved: no analysis decision may be made conditional on having seen a forward estimate.

### What this build produces

A standalone analysis: per-second panel → landmark cohort → four point-treatment estimators → a seven-part falsification battery. This is sufficient for a complete report (Sections 2–6 of the planned paper) without any simulation component.

### Design principles

1. **Config over code.** Every threshold, lag, bin edge, seed, and rule lives in `config/analysis.yaml`. If a number appears in a `.py` file, it is a bug.
2. **Two units, never conflated.** The *analysis unit* is the decision second. The *inference unit* is the episode. Every estimator receives `episode_id` and clusters on it.
3. **Pre-specify interpretation.** Thresholds for what counts as "sustained", "calibrated", or "outside the bias floor" are written into the config *before* the corresponding analysis runs.
4. **Gates are real.** Each block ends with a gate. If a gate fails, stop and reconsider rather than proceeding with a caveat.

---

## 1. Data

### Source

Liveborn Station recordings, Haydom Lutheran Hospital, Tanzania. Each episode couples a NeoBeat dry-electrode sensor (heart rate at one-second resolution) with expert annotation of clinical activities from synchronised overhead video.

### Expected scale

| Quantity | Expected value |
|---|---|
| Episodes in analysis cohort | 139 |
| Median observation window | ~816 s |
| Seconds with valid HR reading | ~97% |
| Total observed seconds | ~124,000 |
| Bradycardic at baseline | 74 (53%) |
| Ventilation onsets | 688, present in all 139 episodes |

These are expectations from prior familiarity with the dataset, not verified outputs. Block 2 must reproduce them independently; treat a material discrepancy as a panel-construction bug.

### Variables

- **Heart rate**, per second, plus a **signal-quality index**
- **Eight binary activity indicators** in three groups:
  - *Ventilation*: bag-mask positive-pressure ventilation (only form recorded)
  - *Stimulation and drying*: torso stimulation, extremity stimulation, drying, ambiguous "stimulation or drying"
  - *Suction*: tube, penguin device, bulb

### Domain constraints (assert these in the panel builder)

- Suction devices are mutually exclusive
- Ventilation and suction cannot co-occur
- Drying always constitutes stimulation; stimulation is not always drying

### Coverage facts that constrain the design

- Ventilation appears in **all** episodes → no never-ventilated comparison group → the estimand must concern **timing**, not presence
- Tube and bulb suction appear in **zero** episodes; penguin in 38 → suction is not analysable as a primary exposure

### Clinical bands

| Band | Range (bpm) |
|---|---|
| Critical | < 60 |
| Bradycardia | < 100 |
| Normal | 100–160 |
| Tachycardia | > 160 |

The 100 bpm recovery threshold is a **guideline convention**, not a biological discontinuity. The estimand inherits that convention and the report must say so.

---

## 2. Estimand

### Target trial

| Element | Specification |
|---|---|
| Eligibility | Bradycardic at baseline, still at risk at landmark L |
| Time zero | Landmark L = 30 s |
| Strategies | Ventilate before L vs. not |
| Outcome | HR reaches 100 bpm within T = 60 s after L |
| Contrast | ATE on the risk-difference scale, in percentage points |

Formally: `A ∈ {0,1}` indicates ventilation initiated before L; `Y ∈ {0,1}` indicates recovery to 100 bpm within T after L.

```
Ψ = E[Y(1)] − E[Y(0)]
```

### Why not ΔHR

ΔHR has **no consistent sign**. Above 160 a decrease is desirable; below 100 an increase is desirable; in range, zero is desirable. A pooled effect on ΔHR averages over units whose desirable direction is opposite and produces a number without meaning.

ΔHR remains legitimate **within a single stratum** as a dynamics diagnostic (see the lag-response bolt-on in the Appendix), but is not a primary outcome.

### Why the cohort is restricted to bradycardic newborns

Recovery-to-100 is undefined for a newborn already above 100: `Y = 1` regardless of `A`. Such units contribute zero information while inflating `n` and producing a **fake precision gain**. The restriction is forced by the outcome definition, not chosen for power.

### Open design question (resolve in Block 2, do not pre-judge)

Eligibility may be assessed at **baseline** or at **the landmark**. Assessing at L is more faithful to target-trial doctrine (eligibility belongs at time zero) but may add few units and may introduce near-deterministic non-treatment (a newborn normal until second 25 cannot plausibly have been ventilated *for bradycardia* before 30 s).

**Block 2 must report the count of episodes that are non-bradycardic at baseline but bradycardic at L.** If the count is small (single digits), keep `baseline_bradycardic` and note the choice. Implement both rules regardless; the switch is a config field.

### Estimands deliberately not used

State these explicitly in the report — the exclusions are part of the formulation.

1. **Ever-ventilated vs never** — unidentifiable, positivity fails absolutely (ventilation occurs in every episode)
2. **Time to recovery from birth with ever-treated exposure** — immortal time bias; a newborn must survive long enough to be ventilated, guaranteeing the treated group is event-free during the exposure window
3. **Effect of ventilation presence** — not answerable with these data at all; only timing is

---

## 3. Causal model

The graph, the latent confounder, the assumed delays, and expected effect directions were elicited jointly with a domain-expert researcher in newborn resuscitation, in a document prepared **before** the analysis. It is a substantive prior, not a modelling convenience.

### Structure

Nodes: `HR_t`, `BB_t` (latent), `V_t`, `Su_t`, `St_t`, and their successors.

- `HR_t → {V_t, Su_t, St_t}` — reverse causality at the decision moment; confounding by indication in its sharpest form
- `BB_t` — spontaneous breathing, three states (breathing / not breathing / breathing insufficiently); drives both the clinical decision and subsequent heart rate; **unobserved** → unmeasured confounder by construction
- `BB → HR` assumed unidirectional
- `HR_t → HR_{t+Δ}` — autoregression; the channel through which regression to the mean operates
- **Mechanism asymmetry**: ventilation and suction act directly on both breathing and heart rate; stimulation acts on heart rate *only* through breathing

### Assumed delays

Offered by the expert as reasonable assumptions permitting graph construction, not measurements.

| Edge | Delay |
|---|---|
| HR → HR′ | 1 s |
| V → HR | 5 s (poor ventilation, HR drops); 15 s (direct effect); 30 s (delayed, via improved breathing) |
| Su → HR | 5 s (short-term drop); > 20 s (later increase) |
| St → BB | ~20 s |
| BB → HR | 15 s |

The lag grid (1–120 s) and horizon (T = 60 s) are chosen to span this range.

### Dynamic asymmetry

From a low heart rate, recovery requires many seconds of adequate breathing; from a normal heart rate, a fall can be very rapid. This asymmetry motivates stratified analysis.

### Falsifiable prior on directions

Ventilation should raise HR but may lower it if performed poorly. Stimulation usually raises it. Suction usually lowers it short-term and may raise it later through improved breathing.

---

## 4. Identification

Under the assumptions below, the estimand is identified by the g-formula:

```
E[Y(a)] = Σ_l E[Y | A = a, L = l] · P(L = l)
```

Every estimator in Block 3 implements this differently.

### Adjustment set

`L` = baseline HR, pre-landmark minimum HR, pre-landmark mean HR, baseline signal quality, onset delay, pre-landmark stimulation, pre-landmark suction.

Intended to block the backdoor path `A ← HR_t → Y`. **The path through BB cannot be blocked.**

### Assumption status

| Assumption | Statement | Status |
|---|---|---|
| Consistency / SUTVA | Y = Y(A); treatment well defined | **Partially fails.** "Ventilation" is an unrecorded bundle of rate, pressure, mask seal, operator skill. The estimand is the effect of *practice as delivered*, not of a protocol. |
| Conditional exchangeability | Y(a) ⊥ A \| L | **Fails.** BB is latent and affects both treatment and outcome. Not assumed — instead *measured* against negative controls and bounded by an E-value. |
| Positivity | 0 < P(A=1 \| L) < 1 | **Partially fails.** Ventilation is universal, forcing a timing estimand. Mitigations: propensity clipping, common-support trimming, weight truncation. |

### Non-identifiability check (run early, needs no data)

BB latent makes this a **semi-Markovian SCM**. The backdoor criterion is sound but *not complete*, so its failure does not settle identifiability.

**Task:** run the ID algorithm on the elicited graph for `P(Y | do(V))`.

- If non-identifiable (expected): everything downstream estimates something that does not exist as a functional of the observed distribution. This is a *result*, and it reframes Block 3 as an audit of standard practice rather than an attempt at estimation.
- If identifiable via some non-backdoor reduction: surprising and better; Block 3 changes to estimating the reduced expression.
- Also check which **sub-queries** are identifiable — a restricted or mediated contrast may survive.

This task is independent of all data work and can run in parallel with Block 1.

### Interpretation assumptions to state

- The 100 bpm threshold is a convention; the estimand inherits it
- Hazard ratios are not contrasts of potential outcomes at a fixed time
- **The effective sample size is the 139 episodes, not the ~124,000 seconds.** Readings within an episode are strongly dependent; all uncertainty must be computed with episode-level clustering.

---

## 5. Repository layout

```
config/
  analysis.yaml          # single source of truth for all parameters
src/
  panel.py               # raw → per-second panel
  cohort.py              # panel → eligible units (eligibility rule as a function)
  estimators.py          # g-computation, IPW, AIPW/DML, TMLE
  falsify.py             # the seven-part battery
  inference.py           # episode-level bootstrap, cluster-robust SEs
  utils.py               # seeding, config hashing, logging
outputs/
  tables/
  figures/
  logs/
tests/
```

### Provenance requirements

- One master seed in config; derive per-analysis seeds from it deterministically
- Log the config hash with **every** output artifact
- Cache the panel and cohort to disk; they should be built once

---

## 6. Config schema

```yaml
seed: 20260814

# --- design ---
landmark_s: 30
horizon_s: 60
recovery_threshold: 100
hr_bands: [60, 100, 160]
eligibility: baseline_bradycardic     # | landmark_bradycardic
outcome_type: recovery_60s            # | time_in_range (secondary)

adjustment_set:
  - hr_baseline
  - hr_pre_min
  - hr_pre_mean
  - sq_baseline
  - onset_delay
  - stim_pre
  - suction_pre

# --- estimation ---
nuisance_primary: logistic
nuisance_sensitivity: gbm
propensity_clip: 0.10
crossfit_folds: 5
crossfit_split_unit: episode          # never split within an episode
bootstrap_draws: 2000
cluster_unit: episode_id

# --- falsification ---
negative_control_lags: [-60, -45, -30, -20, -10, -5, -1]
nc_exposure_future_s: 60
nc_exposure_shift_s: -120
sham_replicates: 200
sham_nominal_alpha: 0.05

# --- pre-specified interpretation thresholds ---
# FIX THESE BEFORE RUNNING BLOCK 4. Setting them afterwards
# converts a falsification battery into a rationalisation.
thresholds:
  sham_calibration_band: [0.02, 0.10]   # acceptable empirical rejection rate
  floor_exceedance_ratio: 2.0           # forward estimate must exceed floor by this
  sustained_min_seconds: 5              # for any lag-curve work
```

---

## 7. Execution blocks

### Block 1 — Skeleton and panel

**Tasks**

1. Create repo layout and `config/analysis.yaml` per §6
2. Implement `utils.py`: config loading, hash computation, seeded RNG, structured logging
3. Implement `panel.py`:
   - Per-episode clock correction (annotations on video clock, sensor on NeoBeat clock; origins differ by a median of ~55.8 s per episode)
   - Per-second alignment into a tidy dataframe
   - Activity indicators, signal-quality index
   - `episode_id` on every row
   - Assert the domain constraints from §1
4. Cache the panel to disk

**Gate 1 — clock correction validated**

- [ ] Cross-correlation between annotated onsets and sensor artifacts shows the expected alignment
- [ ] Manual spot-check on ~10 episodes passes
- [ ] Domain-constraint assertions pass on the full panel
- [ ] Panel row count and episode count are as expected

> If the two clocks cannot be reconciled, **stop**. Every downstream result would be noise. Do not proceed on faith.

---

### Block 2 — Cohort and descriptives

**Tasks**

1. Implement `cohort.py` with eligibility as a **function selected by config**, not hard-coded. Both `baseline_bradycardic` and `landmark_bradycardic` must exist.
2. Build the landmark cohort
3. Produce the descriptive table **before any estimation**:
   - Episode count, median observation window, % valid readings
   - Onsets per activity type
   - Baseline HR distribution; count bradycardic at baseline
   - Cohort size, treated / untreated split, event count
4. **Resolve the open design question:** count episodes non-bradycardic at baseline but bradycardic at L = 30 s. Report it. Decide and record the eligibility choice with a one-line justification.

**Gate 2 — cohort is analysable**

- [ ] Descriptives reproduce the expected scale in §1 (or discrepancies are explained)
- [ ] At least ~15 units per treatment arm
- [ ] Enough events for the outcome model to fit
- [ ] Eligibility decision made and recorded in the config

> If the cohort is materially smaller than expected, stop and reconsider the landmark before writing any estimator.

---

### Block 3 — Estimators

Build **one at a time**, each end to end, in this order.

**3.1 G-computation** — fit outcome regression, standardise over the covariate distribution, episode-level bootstrap CI. Simplest of the four; exercises the whole path (cohort in → estimate with interval out).

**3.2 IPW** — reweight by estimated propensity score. **Plot the propensity distribution by arm before looking at any estimate.** Poor overlap discovered here colours everything after.

**3.3 AIPW / DML** — cross-fitted, 5 folds, **splits at the episode level, never within**. Nuisance functions must never be estimated on the observations at which the score is evaluated.

**3.4 TMLE** — fluctuation of the outcome model targeting the same efficient score. As a substitution estimator it respects the bounds of the outcome.

**Nuisance specification**: logistic regression as primary, gradient boosting as sensitivity. Report both arms.

**Sanity checks (no ground truth required)**

- [ ] All four estimates in the same neighbourhood. At this `n` they will differ; a 10× divergence is a bug, not a finding.
- [ ] Bootstrap CI vs naive i.i.d. SE — record the ratio. **This is itself reportable**: it quantifies how badly the standard toolkit's i.i.d. assumption fails on nested data.
- [ ] Rerun with a changed seed. Anything that moves materially is not stable.
- [ ] E-value computed at the point estimate and at the confidence limit

**Gate 3 — estimates are trustworthy as computations**

- [ ] Four estimates × two learner arms, each with an interval
- [ ] Any large disagreement between estimators is explained mechanically
- [ ] Clustering ratio recorded

---

### Block 4 — Falsification battery

Run **all seven**. Do not stop after the first.

> **Pre-specify the interpretation thresholds in the config before running any of these.** A negative control chosen or interpreted after seeing the forward estimate is not a negative control.

| # | Test | Construction | Truth |
|---|---|---|---|
| 1 | Negative-control outcome | Y = HR *before* the decision second, across the lag grid | Exactly zero by temporal logic |
| 2 | Negative-control exposure (future) | Exposure placed +60 s ahead | Zero |
| 3 | Negative-control exposure (shifted) | Exposure time-shifted −120 s | Zero |
| 4 | Positive control | Restrict to decision seconds where HR is already falling | Non-zero; proves the estimator is not numb |
| 5 | Sham exposure | Fake onsets matched to real onsets' HR distribution, 200 replicates | Rejection rate ≈ nominal 5% |
| 6 | Missingness diagnostic | P(HR recorded) and signal quality, pre vs post onset, episode-clustered | — |
| 7 | Matched audit | At-risk intervals matched on HR state *without* an onset vs post-onset intervals | Isolates regression to the mean |

**Key framing for the report:** tests 1–5 use the **identical estimator**, differing only in which variable plays A or Y. Nothing here exceeds the standard toolkit. The contribution is the *use* of that estimator against known-null problems, not an imported method.

**Notes on individual tests**

- **Test 1** produces the headline **bias floor**: the largest absolute effect the estimator returns where the truth is zero. Compare the largest forward estimate against it using `floor_exceedance_ratio`. A ratio near or below 1 means the forward estimate lies inside bias the estimator demonstrably produces on a known-null problem.
- **Test 5** validates the whole inference machinery — clustering, trimming, cross-fitting — end to end. Without it, a small bias floor is uninterpretable (it could mean little confounding, or an insensitive estimator).
- **Test 6** detects a **missing-not-at-random** channel: handling the newborn disturbs the sensor, so recording probability is treatment-dependent. This bias enters through which outcomes are *observed*, not which units are *treated*, so **no covariate adjustment addresses it**. The correct remedy is IPCW (out of scope for this build — record it as an unaddressed threat).
- **Test 7** is the transparent-logic check on any sustained lag-response result. Both compared groups are selected on the same extreme HR value, so regression to the mean is common to them and differences out. Where this contrast and a doubly robust estimate disagree sharply, give precedence to the one whose logic is transparent.

**Gate 4 — battery complete and interpretable**

- [ ] All seven tests run with pre-specified thresholds
- [ ] Bias floor computed; forward/floor ratio recorded
- [ ] Sham rejection rate inside `sham_calibration_band`
- [ ] Positive control detected (otherwise the negative controls are uninterpretable)
- [ ] Missingness channel quantified

---

## 8. Power

Compute and report regardless of results:

- MDE ≈ 2.8 × SE at 80% power, using the observed standard errors
- State plainly whether any clinically plausible effect of ventilation timing is that large

**The defensible claim if the analysis is null** is that *this design cannot distinguish any realistic effect from zero* — not that ventilation has no effect. Absence of evidence becomes evidence of absence only when the study had power to detect the effect in question.

This is exactly why the measured bias floor carries the paper rather than the null: **the floor is a positive finding that holds irrespective of power.**

---

## 9. Master checklist

**Block 1 — Skeleton and panel**
- [ ] Repo layout created
- [ ] `config/analysis.yaml` written per §6
- [ ] `utils.py`: config load, hash, seeded RNG, logging
- [ ] `panel.py`: clock correction implemented
- [ ] Per-second panel built and cached
- [ ] Domain constraints asserted
- [ ] **Gate 1 passed**

**Parallel task (no data required)**
- [ ] ID algorithm run on the elicited graph for `P(Y | do(V))`
- [ ] Identifiable sub-queries enumerated
- [ ] Result written up as a standalone subsection

**Block 2 — Cohort**
- [ ] `cohort.py` with both eligibility rules
- [ ] Landmark cohort built
- [ ] Descriptive table produced
- [ ] Baseline-vs-landmark bradycardia count reported
- [ ] Eligibility decision made and recorded
- [ ] **Gate 2 passed**

**Block 3 — Estimators**
- [ ] G-computation, end to end
- [ ] IPW; propensity distribution plotted first
- [ ] AIPW/DML, episode-level cross-fitting
- [ ] TMLE
- [ ] Both nuisance arms (logistic, GBM)
- [ ] Bootstrap vs i.i.d. SE ratio recorded
- [ ] Seed-stability check
- [ ] E-value computed
- [ ] **Gate 3 passed**

**Block 4 — Falsification**
- [ ] Interpretation thresholds fixed in config **before** running
- [ ] 1. Negative-control outcome
- [ ] 2. Negative-control exposure, future
- [ ] 3. Negative-control exposure, shifted
- [ ] 4. Positive control
- [ ] 5. Sham exposure calibration
- [ ] 6. Missingness diagnostic
- [ ] 7. Matched audit comparison
- [ ] Bias floor computed; exceedance ratio recorded
- [ ] **Gate 4 passed**

**Reporting**
- [ ] MDE computed
- [ ] All figures and tables carry the config hash
- [ ] Unaddressed threats listed (IPCW, ventilation quality, latent BB)

---

## Appendix — Deferred bolt-ons

Each attaches to the Block 1–4 core without rework, **provided the config discipline in §5–6 holds**.

**A. Lag-response curves.** Doubly robust ATT on ΔHR at each of 57 lags from 1 to 120 s, ridge nuisances, stratified by HR band. Requires simultaneous max-t bands by multiplier bootstrap (2000 draws) because 57 correlated hypotheses are examined; pointwise intervals would overstate significance. A curve must remain outside its band for ≥ 5 consecutive seconds to count as sustained. ΔHR is admissible here *only within a stratum*, as a dynamics diagnostic.

**B. Marginal structural model.** Discrete-time pooled logistic hazard of recovery in 5 s intervals over the bradycardic episodes, weighted by stabilised IPTW truncated at the 99th percentile. Regime-specific risks obtained by simulating recovery under "always ventilate" and "never ventilate". Motivated by the fact that a point-treatment analysis is the wrong *shape*: with two decision times, an intermediate covariate `L₂` (the heart rate between them), and outcome `Y`, not adjusting for `L₂` leaves the effect of `A₂` confounded, while adjusting for it blocks part of `A₁`'s effect and may open a collider path. No adjustment set is valid — precisely the situation g-methods address.

**C. Causal discovery.** PC and FCI with χ² independence tests at α = 0.05 on pooled lagged variables, HR discretised into four bins, run both with and without temporal order as background knowledge. FCI is the appropriate algorithm because BB is latent. **This is a check on the prior, not a replacement for it.** Constraint-based discovery removes an edge whenever an independence test fails to reject, so at this sample size an absent edge indicates *no detectable dependence*, not *no effect*.

**D. Simulator with known ground truth.** The largest bolt-on and the most valuable. Fit a discrete BN over binned HR and activity indicators; add BB as a three-state latent node with expert-supplied CPDs. Validate by generation against real episodes (recovery-time distribution, onset rates by band, autocorrelation, run lengths) before trusting anything from it. Then, with BB switchable between observed and hidden:
- compute true Ψ by intervention on the generator
- compute the bias induced by hiding BB
- run the full Block 4 battery on simulated data
- report the **recovery ratio** R = measured floor ÷ true bias, swept across a grid of BB parameters

R near 1 means negative controls are a calibrated instrument. R well below 1 means they systematically understate latent-confounding bias, so any real-data floor is a lower bound on a lower bound. R unstable across the sweep means reliability depends on unmeasurable confounder properties. All three are publishable; the interpretation must be pre-specified.

Caveat to carry into the abstract, not merely the limitations: BB's CPDs are supplied rather than estimated, so the result is "negative controls recover R of the bias *under this class of confounder dynamics*".

**E. IPCW** for the treatment-dependent signal-loss channel identified in Block 4 test 6.

**F. Sequential trial emulation.** Every second at which a newborn is bradycardic and not yet ventilated becomes an eligible time zero with its own landmark. Multiplies eligible trials by an order of magnitude and dissolves the arbitrariness of L = 30 s. Requires handling overlapping, heavily dependent trials within an episode and units that appear untreated in trial *t* and treated in trial *t+k* — cloning-and-censoring territory.