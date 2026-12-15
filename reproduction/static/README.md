# Ring-BP Static held-out evaluation

This workflow reproduces the **retrospective held-out panel of Table 3**.
Both source initializations use the same 187 registrations, 779 calibration
windows and 4,581 later windows in 695 reconstructed measurement groups.
Two pairs of registrations always share a fold role. The original within-cohort
experiment has a different design.

## Methods

The earliest eligible group supplies up to five calibration windows per
registration. One reference BP is held fixed. The two initializations use
separate exponential moving average (EMA) checkpoints. `fresh` is the documented
VitalDB-only source. The archived source has incomplete training provenance
and is evaluated separately as a sensitivity analysis.

| Table 3 row | Code | How later windows are estimated |
| --- | --- | --- |
| Calibration carry-forward | carry | Repeat the measured calibration BP. |
| Fixed bias correction | BC | Add the calibration BP to the pooled estimate and subtract the pooled model's estimate for the reference window. |
| P | P | Apply the source model directly. |
| P+F | PF | Personalize a separate copy of the source model. |
| P+DA | PDA | Fine-tune on calibration windows from training registrations. |
| P+DA+F | PDAF | Personalize a copy of the selected pooled model. |

The validation fold selects the pooled epoch, including epoch zero. Each
personal update uses only the held-out registration's calibration windows.
The two personal branches start independently. BC uses no additional fit.
The protocol preserves the study's time reversal, optimizer, label budget and
five target-training seeds for both initializations.

## Controlled inputs

Run from the project root on Linux with NumPy, pandas, PyArrow and PyTorch.
Set `PRIVATE` to an absolute, access-controlled directory outside the project.
Keep inputs, outputs and logs there. Do not link protected inputs into the
project. Obtain authorized materials from the custodian under the study's
access conditions.

* `parquet/` contains the study waveform files with associated records.
* `screening/` contains `subjects_manifest.json`, `source_mapping_private.json`
  and `window_decisions_private.json` for the parent screening cohort.
* `fresh/best_ema.pt` and `archived/best_ema.pt` are the two weights. The
  file names are illustrative. The content must match the respective
  checkpoint fingerprints in `protocol.json`. Training is the only step
  that needs these files.
* `checks/linked_ids.sha256` contains one 64-character hexadecimal SHA-256
  digest of the original `linked_ids_private.json` bytes. Obtain the verified
  value independently from the data custodian and store it read-only outside
  the rebuilt cohort. Never compute the expected digest from a candidate
  output. The linkage and cohort checks apply to every study command.

The protocol pins the manifest and source checkpoints. Exact reconstruction
depends on matching file formats, including the NumPy archive format.
Keep Python assertions enabled. All outputs, including the private screening
ledger, fitted weights, individual predictions and summaries, stay in the
controlled workspace.

## Rebuild and fit

```sh
set -eu
: "${PRIVATE:?Set PRIVATE to a protected directory outside the project}"
umask 077
mkdir -p "$PRIVATE/work"
ref="$PRIVATE/checks/linked_ids.sha256"
cohort="$PRIVATE/work/cohort"
results="$PRIVATE/work/results"

python reproduction/static/prepare.py \
  --waveforms "$PRIVATE/parquet" --prepared "$PRIVATE/screening" \
  --link-digest "$ref" --output "$cohort"

for src in fresh archived; do
  ckpt="$PRIVATE/$src/best_ema.pt"
  python reproduction/static/train.py --verify-only --source "$src" \
    --cohort "$cohort" --checkpoint "$ckpt" --link-digest "$ref" \
    --fold 0 --seed 20261126 --output "$PRIVATE/work/preflight-$src"

  for fold in 0 1 2 3 4; do
    for seed in 20261126 20261127 20261128 20261129 20261130; do
      python reproduction/static/train.py --source "$src" \
        --cohort "$cohort" --checkpoint "$ckpt" --link-digest "$ref" \
        --fold "$fold" --seed "$seed" \
        --output "$results/$src/fold${fold}_seed${seed}"
    done
  done
done
```

Each output directory must be new. The optional CPU checks use a training
registration. The 25 fits per initialization require CUDA. The portable
prediction files keep the four original columns per endpoint (`carry`,
`direct`, `pooled`, `personal`) and add PF and BC. The direct personal states
are stored separately from the personalized pooled states.

## Score Table 3

```sh
python reproduction/static/compare_methods.py \
  --cohort "$cohort" --link-digest "$ref" \
  --fresh "$results/fresh" --archived "$results/archived" \
  --output "$PRIVATE/work/method_comparison.json"
```

Each results root contains `fold{fold}_seed{seed}` directories. The scorer
accepts either the new six-condition `predictions.csv` with `status.json`,
or the corresponding original study `model_predictions.csv` with
`status.json` and `config.json`. It checks the initialization, fold, seed,
completion status, prediction digest, exact targets, calibration BP and
per-window coverage. The original study files are read in place. No file
conversion is needed. Optional `--legacy "$PRIVATE/previous/results"`
also checks all four previously saved conditions against the VitalDB-only
predictions on the same 22,905 seed-window pairs.

The summary gives SBP then DBP in mmHg. Predictions are averaged within
measurement groups before absolute error is taken. The scorer averages
group errors within each registration and weights registrations equally.
Each source has six MAEs and 15 pairwise differences. A further 36 contrasts
subtract the archived results from the VitalDB-only results. The output keys
state the subtraction order. Negative differences favor the first method.
The full set of contrasts is descriptive, without multiplicity adjustment.

The sample SD across five target seeds is separate from the paired 95%
percentile intervals. For the latter, losses are averaged across seeds and
the same 185 clusters are resampled 2,000 times, keeping linked pairs together
and weighting each sampled registration equally. Intervals are conditional
on the fitted models.

### Compatibility with earlier four-condition results

The original four-condition files lack both the P+F and BC estimates.
They remain usable for the original VitalDB-only summary.

```sh
python reproduction/static/score.py \
  --cohort "$cohort" --results "$PRIVATE/previous/results" --link-digest "$ref" \
  --output "$PRIVATE/work/four_conditions.json"
```

The same command can read the new `$results/fresh` output and will summarize
only its four common conditions. Use `compare_methods.py` for all six conditions.

## Independently pretrained full CNN

To assess a new full-model VitalDB fit, run both the independent training and
checkpoint replay in the [source instructions](../vitaldb_source/). Use
`T_diff_freq_extra_head` and seed `20261126`. The target command checks the
prepared data fingerprint, selected EMA and replay on the full validation and
test sets. A CPU smoke report cannot initialize a target fit.

Using the same protected `cohort` and `ref` variables defined above, run the
following in a new directory. Keep the source report and replay receipt
unchanged across all folds and seeds.

```sh
refit="$PRIVATE/work/refit"
report="$PRIVATE/full/source_report.json"
replay="$PRIVATE/refit_replay.json"
for fold in 0 1 2 3 4; do
  for seed in 20261126 20261127 20261128 20261129 20261130; do
    python -B reproduction/static/train.py --source refit \
      --cohort "$cohort" --link-digest "$ref" \
      --checkpoint "$PRIVATE/full/best_ema.pt" \
      --source-report "$report" --source-replay "$replay" \
      --fold "$fold" --seed "$seed" --output "$refit/fold${fold}_seed${seed}"
  done
done

python -B reproduction/static/refit.py \
  --cohort "$cohort" --link-digest "$ref" --results "$refit" \
  --source-report "$report" --source-replay "$replay" \
  --output "$PRIVATE/work/independent.json"
```

This path writes `refit_predictions.csv` and a separate summary labelled
`independent_refit`. It verifies all 25 fits against one source and reports
six MAEs and 15 paired contrasts for that source alone. Keep these results
separate from the original Table 3 and architecture comparisons.

## Local tests

Run `python -B reproduction/static/test_static.py` and
`python -B reproduction/static/test_compare_methods.py`. The tests generate temporary
inputs, check linkage and path rejection, exercise both prediction formats,
verify the four-condition replay and independently check paired weighting.
With PyTorch installed, they also fit both personal branches on CPU and
check that changing later labels leaves all six predictions unchanged.
Artificial test outputs carry no clinical interpretation.

Run `python -B reproduction/static/test_refit.py` with PyTorch for source
receipt validation and independent scoring checks on generated fixtures.
