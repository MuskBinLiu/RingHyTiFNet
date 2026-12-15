# Ring-BP Daily cross-day evaluation

This experiment asks how well a calibrated model predicts later measurements in the **same users**. All 59 eligible users contribute their calibration windows to pooled fine-tuning. Personalization starts from that common model and reuses only the corresponding user's calibration windows. There is a single pooled fit with seed 20261126. Do not interpret the results as performance in previously unseen people.

## Controlled inputs

Start from the de-identified, paired study export. Obtain it, the trusted file manifest, and the approved VitalDB EMA separately under the study access process. Keep the inputs, outputs and logs in protected locations outside the checkout. Do not use Python optimization flags.

| Relative path under the study root | Contents |
| --- | --- |
| `config.json` | Original budget configuration with `mode="extended"`, `k=5`, `cap_per_cuff=5`, and `users=59`. |
| `transfer.json` | Map of the 59 relative NPZ filenames to their SHA-256 digests. Use the independently supplied manifest, stored read-only. |
| `cohort/*.npz` | One file per user. All arrays have the same number of rows within a file. |

Each NPZ stores numeric arrays only. Use `ppg` (N × 1000 normalized green-channel samples), `bp` (N × 2, SBP and DBP in mmHg), `hr` (N heart rates), `grade` (N stored grades), and `di` (N × 6, age, height in cm, weight in kg, BMI, male and female indicators). The remaining N-vectors are `role` (0 through 4 for the five ordered calibration readings, −1 for follow-up), `event` (relative cuff start in seconds) and `day` (relative calendar date in days). Preserve the original chronological order within each reading.

### Pairing and eligibility

The supplier links PPG windows to timed cuff readings before creating the controlled export. The file reader for the original acquisition system and raw sensor traces are excluded. The functions `match_window` and `select_calibration` in [prepare.py](prepare.py) document and test the pairing rules on normalized inputs. The CLI audits the exported pairs. It cannot recheck raw waveform equality from normalized PPG alone.

* Within each session and device, compare each 1,000-sample raw window with the green trace at the stored window offset (stride 200 samples). Require exact waveform and cuff-label agreement. The window must belong to one unambiguous half-open cuff interval, with strictly increasing sample times, gaps no greater than 100 ms and duration 9.5–10.5 s.
* Take the first three independent readings of the first formal calibration session, then the next two timed readings across sessions. If an early reading lacks a valid waveform, do not substitute another reading. Eleven of 70 initial users were excluded for this reason.
* Prefer the device selected for the first cuff when available, otherwise use the first eligible device in the fixed source ordering. Retain the earliest five valid windows at most for each calibration reading. Follow-up includes only later dates after the fifth reading, using all eligible windows for each later cuff. The audit verifies 295 calibration readings, 1,443 calibration windows, 7,342 follow-up readings and 80,717 follow-up windows.

## Commands

Use Python 3.11 and the root requirements. Run from the checkout root. Set `PRIVATE` to an external protected directory. The study export is under `$PRIVATE/study`. All output locations below must be new.

```sh
set -eu
: "${PRIVATE:?Set an external protected directory}"
umask 077
python -B reproduction/daily/prepare.py \
  --study "$PRIVATE/study" --output "$PRIVATE/audit.json"
python -B reproduction/daily/train.py \
  --study "$PRIVATE/study" --checkpoint "$PRIVATE/best_ema.pt" \
  --output "$PRIVATE/refit"
python -B reproduction/daily/score.py \
  --study "$PRIVATE/study" --predictions "$PRIVATE/refit/predictions/cuff5" \
  --output "$PRIVATE/refit-summary.json"
```

To score previously saved study predictions, skip fitting and supply the original `predictions/cuff5` directory. Each CSV has the same stem as its user's NPZ and contains one row per follow-up reading. The reader checks event keys, day, window count, reference pressures and constant predictions against the controlled input. Fitting requires CUDA. Scoring requires NumPy and runs on CPU. For a generated-data test with reduced CPU training, run `python -B reproduction/daily/test_daily.py`.

## Fit and score

The source EMA must match the [primary Static checkpoint](../static/protocol.json). The Daily fit begins directly from this VitalDB initialization. It does not load a ring-domain pooled fit. PPG windows are reversed once along the time axis. Each cuff's first retained PPG window, BP pair and grade define one reference. Every retained calibration target keeps its own BP label and is paired with all five references of the same user, giving 7,215 training pairs. Follow-up BPs and grades are masked before feature generation.

The study uses the shared Huber objective and weight penalty, AdamW, a learning rate of 0.0001, gradient norm cap of 0.5 and patience of three. Pooled fitting updates all parameters in evaluation mode with batches of 32 for up to 200 epochs. Selection uses the calibration objective after each epoch. Personal fitting updates temporal and regression parameters with normalization and frequency layers frozen, for up to 100 epochs with the initial state eligible. The original study selected the pooled model at epoch 23. New fits select by the objective and can differ across environments.

For each follow-up PPG, average the five reference-specific estimates for direct transfer, pooled fine-tuning and personalization. Fixed bias correction adds each reference's measured-minus-predicted residual to its own pooled estimate before averaging. Carry-forward repeats the fifth cuff. The original CSV also contains the mean of the five cuffs. Average window predictions within a cuff before computing absolute errors. Average errors within user, then equally across users.

The aggregate JSON contains rows for each pressure. Group `all` includes every reading. Groups `0`, `5`, `10` and `20` use absolute measured changes from the fifth cuff in [0,5), [5,10), [10,20) and [20,∞) mmHg. Users contribute only to strata in which they have readings. Contrasts are left minus right MAE. Percentile 95% intervals use 10,000 paired whole-user resamples conditional on the fitted models. These pointwise, exploratory strata depend on the measured outcome and do not demonstrate prospective detection of changes.
