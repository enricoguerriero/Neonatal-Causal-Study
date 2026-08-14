# Transporting a causal effect that does not exist

Code and report for a study of **transportability** of a causal effect in
neonatal resuscitation, using selection diagrams and the ID algorithm.

The headline result is negative and structural. With spontaneous breathing
latent, the ID algorithm returns a hedge for `P(HR' | do(V))`: the effect is
**not identifiable**, and since sID generalises ID it is therefore **not
transportable** under any selection diagram. The study then asks what *does*
carry across populations, and finds that it is the bias rather than the effect
— and only partly.

📄 **[`report/report.pdf`](report/report.pdf)** — the 8-page report.

---

## Data availability

**The clinical recordings are not in this repository.** They are patient-level
data from neonatal resuscitations at Haydom Lutheran Hospital, Tanzania, and are
subject to the collection study's ethics approval and data-sharing terms. Nothing
in `data/` is committed.

To run the pipeline without them, generate synthetic episodes in the same
schema:

```bash
python src/make_synthetic_data.py --n-episodes 139 --out data/synthetic
export ANALYSIS_CONFIG=config/analysis.synthetic.yaml
```

`config/analysis.synthetic.yaml` differs from the main config in exactly two
ways: it points at the generated episodes, and it omits the `expected_scale`
block. That block records the known scale of the clinical dataset (139 episodes,
123,630 valid seconds, 74 bradycardic at baseline, ...) and Gate 1 checks the
panel builder against it, so that a material discrepancy surfaces as a
construction bug. Generated episodes have no such reference, so the gate is
*skipped* rather than failed.

The synthetic generator has a latent breathing state that drives both treatment
and outcome, so the qualitative structure the analysis targets — confounding by
indication, a latent common cause, treatment-dependent missingness — is present.
It is otherwise uncalibrated. **It will not reproduce the numbers in the report**
and is not intended to; it exists so the code can be run, inspected, and read
against real output shapes.

### Expected input format

One workbook per episode, filename ending in the two-digit year (this is what
the transportability analysis splits source from target on). One sheet, one row
per second, on a strict 1 Hz grid:

| Column | Meaning |
|---|---|
| `time` | seconds from start of recording |
| `heart_rate` | bpm; `0` is the missing-data sentinel, **not** a reading |
| `signal_quality` | ordinal −2…2; negative means no usable signal |
| `BMV-PPV` | bag-mask positive-pressure ventilation active |
| `Stimulation of Torso`, `Stimulation Extremities`, `Drying`, `Stimulation or Drying` | stimulation channels |
| `Suction with a Tube`, `Suction with Penguin`, `Suction with Bulb` | suction channels |

Missing heart rate is encoded as `heart_rate = 0` together with
`signal_quality < 0`. Treating that zero as a reading would make it look like
catastrophic bradycardia, so the validity mask in `src/panel.py` is load-bearing.

---

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Python 3.12. Requires `causal-learn` for the discovery stage and a LaTeX
installation only if you want to rebuild the report.

## Run

Stages are ordered; each caches to `outputs/` and later stages read those
caches.

```bash
export PYTHONPATH=src

python src/panel.py       # raw workbooks -> cached per-second panel
python src/identify.py    # ID algorithm + transportability  (needs no data)
python src/cohort.py      # landmark cohort and descriptives
python src/block3.py      # four estimators, both nuisance arms  (~4 min)
python src/falsify.py     # negative controls, sham, positive controls  (~3 min)
python src/transport.py   # source/target bias floors, S-node probe
python src/discovery.py   # PC and FCI
python src/power.py       # minimum detectable effects
python src/figures.py     # figures 2-4 as PDFs

pytest -q                 # 68 tests
```

Or all of it: `bash run_all.sh`.

`src/identify.py` needs no data at all — it is pure graph theory, and it is the
stage that produces the report's central result.

## What each module does

| Module | Report section | Produces |
|---|---|---|
| `utils.py` | — | config loading, hashing, seeded RNG, logging |
| `panel.py` | §1 | per-second panel, validity mask, valid-window trim, domain assertions |
| `cohort.py` | §1 | landmark cohort (n=46), both eligibility rules, descriptives |
| `identify.py` | **§3** | latent projection, ID, m-separation, s-admissibility, transport criteria |
| `estimators.py` | §4 | g-computation, IPW, AIPW/DML, TMLE; overlap and leakage diagnostics |
| `inference.py` | §4 | episode cluster bootstrap, E-value, MDE |
| `block3.py` | §5.1 | Table 2, seed stability, regularisation report, propensity plot |
| `falsify.py` | §5.2 | negative controls, sham calibration, positive controls, bias floor |
| `transport.py` | §5.2–5.3 | per-population floors, transport formula, S-node probe |
| `discovery.py` | §5.4 | PC and FCI over the lagged panel |
| `power.py` | §6 | minimum detectable effects |
| `figures.py` | — | Figures 2–4 (Figure 1 is TikZ, inside the report) |

## Design notes

**Pre-registration.** [`docs/design_spec.md`](docs/design_spec.md) is the design
document written before the analysis ran, and is what code comments mean by
"spec §N". It is included so the report's claim that thresholds were fixed in
advance can be checked. It is broader than the report: it specifies extensions
that were never built, and it predates the transportability framing entirely.

**Config over code.** Every threshold, lag, bin edge, seed and rule lives in
`config/analysis.yaml`; the elicited graph and the S-node scenarios live in
`config/graph.yaml`. A number hard-coded in a `.py` file is a bug. Every output
table carries the hash of the config that produced it in a companion
`.meta.json`.

**Two units, never conflated.** The analysis unit is the decision second; the
inference unit is the episode. Everything clusters on `episode_id`, and
cross-fitting folds split at the episode level so nuisances are never fit on the
observations where their own score is evaluated.

**Pre-specified interpretation.** The thresholds that decide what counts as
calibrated or as exceeding the bias floor were fixed in the config before the
falsification stage was written. One pre-specified positive control failed; the
failure and the post-hoc amendment are both reported rather than reconciled.

## Tests

```bash
pytest -q                        # all
pytest -q -m "not clinical_data" # only those that run without the recordings
```

The identification tests validate the hand-rolled algorithms against graphs with
known answers before they are trusted on the elicited graph — back door
(identifiable), front door (identifiable with no valid adjustment set), bow arc
(not identifiable), instrument alone (not identifiable), and for transport,
S-nodes on an irrelevant variable, on a covariate, and on the outcome. The
estimator tests recover a known ATE from synthetic data and include one case per
documented failure mode (exposure leakage, unnormalised weights, shrinkage
disabling adjustment, extrapolation off common support).

The panel and cohort tests assert the exact scale of the clinical dataset and
are skipped automatically when it is absent.

## Rebuilding the report

```bash
cd report && latexmk -pdf report.tex
```

Figure paths in `report.tex` point at `../outputs/figures/`, so run
`src/figures.py` first.

## Citation and provenance

The causal graph was elicited from a domain expert in newborn resuscitation
before the analysis began. The recordings were collected under the Safer Births
project at Haydom Lutheran Hospital. Generative AI (Claude) was used
substantially in implementing the algorithms, building the pipeline, and
drafting the report; see the Acknowledgements in `report/report.pdf`.

## License

Add a license before making this public — without one, default copyright
applies and others cannot reuse the code.
