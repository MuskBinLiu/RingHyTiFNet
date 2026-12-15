# Held-out agreement and tracking

Run from the repository root with Python 3.11 and NumPy. The commands use
existing fits. They read labels, timing metadata and predictions from authorized
study directories. No waveform is exported or required for these analyses.
Keep the prepared inputs, fold outputs and aggregate reports in a protected
location outside the checkout. Supply new output filenames. Run without
Python optimization flags so that all study checks remain enabled.

## Dynamic

Start with the authorized prepared Dynamic cohort and the archived CNN EMA
checkpoint identified by the frozen Dynamic protocol. To generate the full-model
fits and optional scalar control, use the following commands. Skip this step
when verifying existing fits. Run each fit in a new directory.

```sh
set -eu
: "${PRIVATE:?Set PRIVATE to a protected directory outside the checkout}"
umask 077
for stage in full scalar; do
  case "$stage" in
    full) program=run_stages.py ;;
    scalar) program=run_no_waveform.py ;;
  esac
  for fold in 0 1 2 3 4; do
    for seed in 20261126 20261127 20261128 20261129 20261130; do
      python -B "reproduction/core/$program" \
        --data-dir "$PRIVATE/dynamic/cohort" \
        --checkpoint "$PRIVATE/archived/best_ema.pt" \
        --fold "$fold" --seed "$seed" \
        --output-dir "$PRIVATE/dynamic/$stage/models/fold${fold}_seed${seed}"
    done
  done
done
```

For tracking with the full model only, run the scorer below.

```sh
set -eu
: "${PRIVATE:?Set PRIVATE to a protected directory outside the checkout}"
umask 077
mkdir -p "$PRIVATE/reports"
python -B reproduction/tracking/dynamic_bp.py \
  --cohort "$PRIVATE/dynamic/cohort" \
  --results "$PRIVATE/dynamic/full" \
  --output "$PRIVATE/reports/dynamic.json"
```

The cohort directory contains the original prepared `subjects_manifest.json`
and its per-participant NPZ files. The full results directory contains
`models/fold{fold}_seed{seed}/`, each with the configuration, completion
status, and `model_predictions.csv` from [run_stages.py](../core/run_stages.py).
Add `--scalar-results "$PRIVATE/dynamic/scalar"` for the same directory
layout from [run_no_waveform.py](../core/run_no_waveform.py). Both inputs
use the Dynamic five-fold protocol. A separate first-five-window tuning
experiment is outside this analysis.

* The 100 participants contribute 15,203 held-out windows. The block
  analysis averages predictions and Finapres readings within 6,521 nominal
  30-second blocks. Blocks start after the first calibration interval. A
  window must fit entirely within its block. The report counts excluded
  windows. Mean absolute errors are averaged within participant first.
* `P` is direct transfer. `PF` personalizes the source model directly.
  `PDA` is pooled fine-tuning. `PDAF` adds personalization after pooled
  fine-tuning. `carry` repeats the calibration BP. `BC` adds the calibration
  residual to each pooled prediction. The optional `NW_PDAF` control keeps
  scalar features and bypasses waveform fusion.
* `blocks` reports five-seed means, sample SDs and paired intervals with
  2,000 participant bootstrap draws. `window_change` uses all held-out windows
  to evaluate changes from the calibration BP.
* `all_activity` uses every held-out window without filtering by activity
  or block coverage. For each pressure it compares windows above each
  participant's measured median with the remaining windows, measures
  amplitude underestimation, and computes each participant's Pearson
  correlation. Direction uses adjacent retained windows whose starts
  differ by exactly 10,000 raw time units and whose measured change is
  nonzero. The raw unit is nominally a millisecond. Each statistic is
  calculated for each seed, averaged within participant and then across
  participants. This analysis uses 10,000 whole-participant bootstrap draws.

## Static

Use the verified cohort, independent linkage checksum and 25 full model
output directories from the [187-registration workflow](../static/README.md).

```sh
set -eu
: "${PRIVATE:?Set PRIVATE to a protected directory outside the checkout}"
umask 077
mkdir -p "$PRIVATE/reports"
python -B reproduction/tracking/static_bp.py \
  --cohort "$PRIVATE/work/cohort" \
  --results "$PRIVATE/work/results/fresh" \
  --link-digest "$PRIVATE/checks/linked_ids.sha256" \
  --output "$PRIVATE/reports/static.json"
```

The commands check references, measured pressures and held-out membership.
`seed_tracking` distinguishes the 4,581 follow-up windows and 695 reconstructed
groups. Groups are formed within registration before computing absolute
error. Changes are relative to the first calibration BP. Absolute measured
change strata are below 5, 5 through 10 inclusive, and above 10 mmHg. Each
stratum reports unit-weighted MAE and both unit and registration counts.
Direction excludes zero measured changes. A constant prediction of zero
change has undefined correlation, represented by JSON null.

`seed_agreement` reports bias and repeated-measures limits of agreement
by seed for the full personalized model and carry-forward. Bias is the
mean signed group error (prediction minus measurement). A one-way random
intercept model accounts for unequal repeated counts. The between-person
variance component is truncated at zero. Limits use the bias plus or minus
1.96 times the square root of the summed within- and between-person variance
components. Intervals resample 185 clusters, preserving both linked pairs,
over 2,000 draws. The display seed is 20261126.

For matched-control tracking with new fits, use the [scalar control](../scalar_baselines/)
and the [two ablations](../comparisons/). The scorer uses the full CNN's
`personal` and `BC` columns and the separate `NW_PDAF` output.

```sh
python -B reproduction/tracking/static_bp.py \
  --cohort "$PRIVATE/work/cohort" \
  --results "$PRIVATE/work/results/fresh" \
  --link-digest "$PRIVATE/checks/linked_ids.sha256" \
  --controls "$PRIVATE/work/controls" \
  --scalar-results "$PRIVATE/work/results/scalar" \
  --output "$PRIVATE/reports/static-controls.json"
```

To verify the original combined controls instead, omit `--scalar-results`
and supply `--controls` with a directory containing `FRESH`, `NO_FREQ`
and `NO_DIFF`. The scorer reads `PDAF`, `BC` and `NW_PDAF` directly from
the combined `FRESH` predictions in this mode. Each arm must contain
the verified study `fold{fold}_seed{seed}` directories and their
`model_predictions.csv`, `config.json` and `status.json` files. This requires
the 187-registration fits. The earlier 184-registration controls are incompatible.
`group_tracking` compares the matched full fit against the scalar control,
frequency ablation and difference ablation. The sign is full minus comparator.
The output uses percentages for these direction comparisons and proportions
for `seed_tracking`. The first 2,000 shared cluster draws give 95% intervals.
All 30,000 draws give Bonferroni intervals across six scalar contrasts or
twelve ablation contrasts. Inference is conditional on the supplied fits.

Run `python -B reproduction/tracking/test_tracking.py` for local generated
fixtures. They exercise the file checks and estimators without study data.
