# Static scalar controls

These experiments test how much of the error reduction remains when the target-domain model has no access to either waveform encoder. The scalar control starts from the same VitalDB-trained full-model checkpoint as the primary CNN. It bypasses both encoders during every target prediction and update. The regression head receives zero waveform features, calibration BP and its grade, target heart rate and the six demographic features. Target heart rate is PPG-derived, and the source head was trained with waveforms. Interpret this as a target-domain waveform ablation.

`NW_PDA` is the selected pooled scalar model. It updates the regression head using calibration windows from training registrations. `NW_PDAF` starts from that pooled state for each held-out registration and updates the head using only its calibration windows, with normalization parameters frozen. The full-model comparators are `pooled` and `personal`.

## Run from the repository root

The synthetic CPU tests use temporary, artificial examples and random weights. They exercise both stages, waveform independence, matched-label regression, secondary regression and paired intervals.

```sh
python -B reproduction/scalar_baselines/test_scalar.py -v
```

For the study, first prepare the [Static cohort](../static/) and complete its 25 fresh-source CNN fits. Use the same private workspace, linkage checksum and controlled checkpoint. Keep every input, weight and output outside the checkout. The CPU verification reads a training registration only. Each study fit requires CUDA and a new output directory. Existing CNN fits are reused for comparison.

```sh
set -eu
: "${PRIVATE:?Set PRIVATE to a protected directory outside the checkout}"
umask 077
ref="$PRIVATE/checks/linked_ids.sha256"
cohort="$PRIVATE/work/cohort"
cnn="$PRIVATE/work/results/fresh"
scalar="$PRIVATE/work/results/scalar"
ckpt="$PRIVATE/fresh/best_ema.pt"
python -B reproduction/scalar_baselines/fit.py --verify-only \
  --cohort "$cohort" --link-digest "$ref" --checkpoint "$ckpt" \
  --fold 0 --seed 20261126 --output "$PRIVATE/work/preflight-scalar"

for fold in 0 1 2 3 4; do
  for seed in 20261126 20261127 20261128 20261129 20261130; do
    python -B reproduction/scalar_baselines/fit.py \
      --cohort "$cohort" --link-digest "$ref" --checkpoint "$ckpt" \
      --fold "$fold" --seed "$seed" --output "$scalar/fold${fold}_seed${seed}"
  done
done
python -B reproduction/scalar_baselines/score.py \
  --cohort "$cohort" --link-digest "$ref" --results "$cnn" \
  --fresh "$scalar" --output "$PRIVATE/work/scalar-summary.json"
```

The scorer accepts two layouts. For new runs, `--fresh` points to the two-method scalar outputs and `--results` supplies the CNN stages, direct personalization (PF) and bias correction (BC). For controlled study verification, `--fresh` can instead point to the seven-method FRESH results, which already contain PF and BC. Each input tree must have 25 directories named `fold{fold}_seed{seed}` with completion records and matching prediction hashes. Mixed formats are rejected.

For the [group tracking analysis](../tracking/README.md), pass these separate scalar fits to `tracking/static_bp.py` with `--scalar-results "$scalar"` alongside the CNN and the two ablation directories.

## Interpretation

- The primary analysis averages predictions within each of the 695 reconstructed measurement groups before calculating absolute errors. It then averages errors within each of 187 registrations and across registrations. The window analysis skips the first aggregation. Both analyses report SBP followed by DBP in mmHg.
- Differences follow the order of their names. A positive `personal_minus_NW_PDAF` means lower MAE for the scalar control. The 95% paired percentile intervals use 2,000 resamples of 185 clusters. Linked registrations stay together. `seed_SD` describes variation across the five target seeds.
- Under the matched calibration budget, every training calibration label equals its reference BP. The scorer fits residual ridge regression in each fold and verifies that both ridge and the calibration median return carry-forward on every held-out window.
- The secondary regression has additional labels and covariates. It fits subsequent BP changes in training registrations from calibration SBP and DBP, mean heart-rate change and two posture indicators (seated reference). Each registration has equal total weight. Held-out posture is required. Report these estimates separately from the matched-budget controls.
