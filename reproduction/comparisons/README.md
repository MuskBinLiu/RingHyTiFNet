# Ring-BP Static architecture comparisons

Compare each control with the full VitalDB-only CNN on the same 187 registrations,
folds and seeds. Each fit produces pooled (`POOLED`) and subsequently personalized
(`POOLED_F`) predictions. These comparisons assess MAE at each stage.

| Arm | Architecture and initialization |
| --- | --- |
| `SCRATCH_FULL` | Full CNN, random initialization |
| `SCRATCH_TCN` | Adapted temporal TCN, random initialization |
| `SCRATCH_RESNET` | Adapted temporal ResNet1D, random initialization |
| `NO_DIFF` | Study CNN with explicit differences removed |
| `NO_FREQ` | Study CNN with the frequency branch removed |
| `VITALDB_TCN` | Adapted temporal TCN, own VitalDB weights |
| `VITALDB_RESNET` | Adapted temporal ResNet1D, own VitalDB weights |
| `VITALDB_PPG2BP` | Native PPG2BP, own VitalDB weights |
| `VITALDB_BPCRNN` | Native BPCRNN, own VitalDB weights |
| `VITALDB_STNN` | Native STNN, own VitalDB weights |
| `FULL_TCN` | Full model with a shared temporal TCN, own VitalDB weights |
| `FULL_RESNET` | Full model with a shared temporal ResNet1D, own VitalDB weights |

The full encoder swaps replace only the temporal CNN shared by target and
calibration PPG. Explicit differences, the frequency architecture and calibration
BP remain. The adapted temporal controls disable both differences and frequency
while retaining calibration BP. The three native models compute reference
features in the paired workflow, but only target PPG features enter their BP
readout. Calibration BP supplies supervision during both adaptation stages.

## Fit a control

Run from the project root. Follow the [Static instructions](../static/)
to prepare the controlled cohort and the 25 VitalDB-only CNN fits. Set
`PRIVATE` to an access-controlled directory outside the repository. Keep all
predictions, logs, weights and summaries there. The following POSIX shell example
uses a study EMA checkpoint authorized for this control.

```sh
set -eu
: "${PRIVATE:?Set PRIVATE outside the code directory}"
umask 077
cohort="$PRIVATE/work/cohort"
ref="$PRIVATE/checks/linked_ids.sha256"
cnn="$PRIVATE/work/results/fresh"
base="$PRIVATE/work/controls"
arm=VITALDB_TCN
dest="$base/$arm"
set -- --checkpoint "$PRIVATE/weights/$arm.pt"
for fold in 0 1 2 3 4; do
  for seed in 20261126 20261127 20261128 20261129 20261130; do
    python -B reproduction/comparisons/fit.py --arm "$arm" "$@" \
      --cohort "$cohort" --link-digest "$ref" --fold "$fold" --seed "$seed" \
      --output "$dest/fold${fold}_seed${seed}"
  done
done
```

Choose a new output directory for every fit. Use `set --` to omit the checkpoint
for scratch models. For either single ablation, use
`set -- --checkpoint "$PRIVATE/fresh/best_ema.pt"` to select the common source
CNN. For a training-only preflight, run one fold with `--device cpu --verify-only`
in a separate directory. Only completed fits enter scoring.

## Compare with the study CNN

```sh
python -B reproduction/comparisons/compare.py --cohort "$cohort" \
  --link-digest "$ref" --cnn "$cnn" --arm "$arm" --fit-root "$dest" \
  --output "$PRIVATE/work/$arm-comparison.json"
```

For all 12 arms, use `$base/$arm` above for the first ten rows. For the
last two rows set `dest` to `$base/TCN/results` or `$base/RESNET/results`,
respectively. The following command reads 325 fits including the CNN.

```sh
python -B reproduction/comparisons/compare.py --cohort "$cohort" \
  --link-digest "$ref" --cnn "$cnn" --controls "$base" \
  --stnn "$base/VITALDB_STNN" --encoders "$base" \
  --output "$PRIVATE/work/control-comparison.json"
```

The scorer reads `status.json`, `config.json` and `model_predictions.csv`.
It also accepts the original CNN and full encoder `predictions.csv` layout.
It checks prediction hashes, folds, labels, calibration BP and coverage.
Predictions are averaged within 695 reconstructed groups, then absolute errors
within registrations. Each registration contributes equally. For each stage
the output reports SBP and DBP MAE in mmHg and control minus CNN differences.
Paired 95% intervals resample the same 185 clusters 2,000 times. The five-seed
sample SD is separate.

## Independent source refits

For any `VITALDB_*` or `FULL_*` arm, the [source workflow](../vitaldb_source/)
can generate a new EMA. Repeat the fit loop with a **separate** destination
and the following arguments.

```sh
dest="$PRIVATE/work/refitted/$arm"
set -- --checkpoint "$PRIVATE/refits/$arm/best_ema.pt" \
  --source-report "$PRIVATE/refits/$arm/source_report.json"
```

This requires a matching independent refit, a verified study data fingerprint
and successful EMA replay. Synthetic smoke reports are rejected. Each refit
records its actual source digests. The study scorer checks the original
checkpoint fingerprints in `sources.json`, so a different refit checkpoint
cannot replace the study results. Use `test_fit.py` and `test_compare.py`
for local tests with generated inputs.
