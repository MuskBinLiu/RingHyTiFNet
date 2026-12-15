# Terminal-head sensitivity on Ring-BP Static

This exploratory comparison corresponds to Supplementary Table S66. It reuses
each selected pooled CNN from the 187-registration, VitalDB-only analysis.
For each held-out registration, start from that fold's pooled model and update
only the weights and biases of the last SBP and DBP linear layers (1,110
parameters). Both PPG branches and their inputs remain active. All other
parameters and buffers stay fixed. The calibration-only objective, optimizer,
epoch-zero eligibility, selection rule and stopping rule are shared with the
existing [personalization implementation](../personalization/train_heads_only.py).

## Required inputs

Run from the repository root after [preparing Static and fitting the CNN](../static/).
Use a private directory outside the repository for all data, states, predictions
and logs. The CNN results must contain the 25 fold and seed directories, each
with `status.json`, `predictions.csv`, `pooled/pooled_selection.json` and
`pooled/pooled_selected_state.pt`. Both the earlier four-condition files and the
current six-condition files supply the same four comparator columns. Archived
HO_F predictions require their own matching CNN selections.

```sh
set -eu
: "${PRIVATE:?Set PRIVATE outside the code directory}"
umask 077
cohort="$PRIVATE/work/cohort"
ref="$PRIVATE/checks/linked_ids.sha256"
cnn="$PRIVATE/work/results/fresh"
heads="$PRIVATE/work/heads"
set -- --cohort "$cohort" --link-digest "$ref" --results "$cnn"
```

## Fit without repeating pooled training

The CPU preflight uses one training registration. The full runs use CUDA and
verify the saved pooled predictions within 0.00001 mmHg before adapting each
registration independently. A preflight never counts as a completed fit.

```sh
python -B reproduction/head_tuning/fit.py "$@" --fold 0 --seed 20261126 \
  --verify-only --output "$PRIVATE/work/head-preflight"

for fold in 0 1 2 3 4; do
  for seed in 20261126 20261127 20261128 20261129 20261130; do
    python -B reproduction/head_tuning/fit.py "$@" --fold "$fold" --seed "$seed" \
      --output "$heads/fold${fold}_seed${seed}"
  done
done
```

## Score saved predictions

For existing fits, skip the fitting step and point `heads` to the directory
with 25 completed HO_F runs. Each run contains `model_predictions.csv` and
`status.json`. The scorer checks the selected state and prediction digests,
replay tolerance, held-out membership, calibration and target BP, and window
coverage before writing a new aggregate file.

```sh
python -B reproduction/head_tuning/score.py "$@" --heads "$heads" \
  --output "$PRIVATE/work/terminal-sensitivity.json"
```

Use `analyses.HEADS.group.HO_F.minus_CNN_personal` for terminal-only minus
broader personalization. Negative values favor the terminal-only update.
Each pair is ordered SBP, DBP in mmHg. The group analysis averages predictions
within each reconstructed measurement before taking absolute error. The window
analysis takes absolute errors first. Both give each registration equal weight.
The paired 95% percentile intervals resample 185 clusters 2,000 times with
linked registrations kept together, conditional on the fitted models.
The five-seed sample SD is reported separately.

Run `python -B reproduction/head_tuning/test_terminal.py` for local generated
checks, including a CPU preflight when PyTorch is available.
