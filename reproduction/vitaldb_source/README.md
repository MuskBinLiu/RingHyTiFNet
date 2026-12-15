# VitalDB source training for RingHyTiFNet

These scripts implement eight VitalDB configurations with five training seeds. Every source fit starts from random weights and uses only VitalDB. The primary Ring-BP Static analysis of 187 registrations uses the study's full-model checkpoint from seed 20261126 for all target folds and seeds.

## Synthetic CPU check

Run from the repository root. Choose an access-controlled directory outside this checkout. The examples below use a private workspace under the current user's home directory. Replace it if required by your data-access agreement.

```sh
PRIVATE="$HOME/ringbp-private"
python -B reproduction/vitaldb_source/smoke.py --work-dir "$PRIVATE/scratch"
```

This check requires no external inputs. It generates artificial cases, verifies reference pairing, trains the full model for two CPU epochs, reloads the selected EMA with the target-domain reader and checks predictions. It also runs a forward pass for each of the eight configurations. Temporary observations, weights and results are removed on exit.

The final JSON reports `synthetic: true`, `result: "passed"` and `prepared_data_match: false` for a successful check. The `reference_initial_state_matched` field compares initialization against the original study environment. This value may differ across platforms. Within the current environment, the check requires the same seed to reconstruct identical initial weights. The synthetic errors have no clinical interpretation.

## Inputs

Run the commands from the repository root. Use the main reproduction requirements plus pandas 2.0.3 and timm 1.0.22. The study used PyTorch 2.6.0 with CUDA 12.4, NumPy 1.26.4, and an NVIDIA RTX 3090. Training uses CUDA FP16 autocast and GradScaler. Validation, checkpoint replay and test evaluation use FP32 with TF32 disabled.

Study fits require prepared VitalDB case files, the clinical table and the fixed case split from the authorized data holder. The repository excludes these inputs and all patient-level exports. The loader requires prepared records and will reject raw waveforms. Only load pandas pickle files from a trusted source.

Use separate locations for inputs and outputs. These scripts reject study paths inside the checkout and require new output destinations. Keep all caches, split files, logs, predictions, checkpoints and source reports private. Direct Python calls can expose the underlying exception details and should be used only in a protected environment. Run Python without optimization flags to retain protocol checks.

| Input | Expected structure |
|---|---|
| Data directory | One prepared pandas pickle per case. Preserve the original columns and row order, including columns consumed by the original whole-row missing-value filter. Required fields include `subject_id` (case key), `window_id`, `signal_quality_10s`, `ppg_filter_norm` (1,000 samples at 100 Hz), `sbp_median`, `dbp_median`, `ppg_hr` and `bp_level`. |
| Clinical CSV | Columns `caseid`, `age`, `height`, `weight`, `bmi` and `sex`. |
| Split JSON | Top-level `split` with ordered lists `train_subjects`, `val_subjects` and `test_subjects`. Members are the base filenames of case pickles, including the extension. |

```sh
PRIVATE="$HOME/ringbp-private"
python -B reproduction/vitaldb_source/prepare.py \
  --data-dir "$PRIVATE/inputs/cases" --clinical "$PRIVATE/inputs/clinical.csv" \
  --split "$PRIVATE/inputs/split.json" --output "$PRIVATE/cache"
python -B reproduction/vitaldb_source/train.py --prepared "$PRIVATE/cache" \
  --architecture T_diff_freq_extra_head --seed 20261126 --output "$PRIVATE/full"

# Optional full grid. This includes a fresh run of the configuration above.
python -B reproduction/vitaldb_source/grid.py --prepared "$PRIVATE/cache" --output "$PRIVATE/grid"
```

Each destination must be new. The first command writes four cache files per role and verifies all twelve file signatures against `reference.json`. This checks complete waveforms, clinical values, case/window ordering and reference assignments, without distributing individual case identifiers or observations. The verified numbers of paired windows are 584,034, 185,752 and 193,142 across 810, 270 and 270 cases in training, validation and testing. The grid command runs one fit per process into its own directory. To run a single configuration/seed independently, use the second command with the applicable values. For parallel runs select one GPU per process (for example with `CUDA_VISIBLE_DEVICES`) and use distinct output destinations.

## Training, selection and verification

The fixed pairing seed is 42. Training permutes reference rows within each case before joining and dropping rows with missing values. Validation and testing use a seeded reference from the first five eligible rows. BP grade and numerical calibration pressures come from the reference.

The model uses the uncertainty-weighted Huber loss for SBP, DBP and pulse pressure with delta 5 and three learned log variances (`loss.py`). The training loop uses AdamW, cosine warm restarts and `ModelEmaV3.update(model)` from timm 1.0.22. After each epoch it evaluates the EMA on the complete validation set. It selects the strictly lowest validation SBP MAE, with patience three and a 100-epoch cap, reconstructs the initial state and reloads the selected EMA before testing. The training and evaluation batch size is 256. Signed errors are prediction minus reference. Sample SDE uses the N−1 denominator.

Each run writes `config.json`, `training.jsonl`, `best_ema.pt`, `metrics.json`, `predictions.csv` and `source_report.json` under the supplied output. The checkpoint contains the `ema` state dictionary, selected epoch, validation SBP MAE, loss state and tensor signature. The adjacent source report records the data, configuration, file and tensor signatures and identifies independent training. A different OS or numerical backend can change floating-point values even with the same seed. The source report records whether the full model's initial tensors match the paper's first source fit. Refit results must be identified as independent.

The separately available study checkpoint, if authorized, has the exact file and tensor signatures listed in `reference.json`. It was selected at epoch 5 with validation SBP MAE 11.085119 mmHg. Its test SBP/DBP MAEs were 10.853435/6.766478 mmHg. The two verification commands below check either that specific checkpoint or one independently trained by this code. Both check the EMA tensor signature, selected epoch and validation replay. CPU replay of the complete dataset can take considerable time.

```sh
python -B reproduction/vitaldb_source/replay.py --prepared "$PRIVATE/cache" \
  --checkpoint "$PRIVATE/inputs/best_ema.pt" --paper-full --device cuda \
  --output "$PRIVATE/paper_replay.json"
python -B reproduction/vitaldb_source/replay.py --prepared "$PRIVATE/cache" \
  --checkpoint "$PRIVATE/full/best_ema.pt" --source-report "$PRIVATE/full/source_report.json" \
  --device cuda --output "$PRIVATE/refit_replay.json"
```

The [fixed 187-registration analysis](../static/) verifies the original study checkpoint by file digest. Independent source refits have their own byte and tensor signatures. Use the second replay command with the matching source report to assess a refit separately.

## Seven independently pretrained comparators

Each comparator uses a single VitalDB fit with seed 20261126. These fits are separate from the eight-configuration, five-seed CNN grid. The five target seeds reuse one selected source EMA per architecture. All comparators use the same prepared data, pairing, objective and optimization schedule. The following columns describe whether PyTorch enforces deterministic algorithms. CUDA training uses FP16 AMP. Each validation pass uses FP32.

| Architecture | Change from the full model | Training | Epoch validation |
|---|---|---|---|
| `FULL_TCN` | Replace the shared temporal encoder only | Off | Off |
| `FULL_RESNET` | Replace the shared temporal encoder only | On | On |
| `VITALDB_TCN` | Adapted temporal model without explicit differencing or frequency features | Off | On |
| `VITALDB_RESNET` | Adapted temporal model without explicit differencing or frequency features | On | On |
| `VITALDB_PPG2BP` | Native target-PPG readout | Off | Off |
| `VITALDB_BPCRNN` | Native target-PPG readout | Off | Off |
| `VITALDB_STNN` | Native target-PPG readout | Off | Off |

The full and adapted temporal models retain calibration BP as an input. The three native comparators compute reference features in the paired workflow, but only target PPG features enter the BP readout. Target calibration BP supplies supervision during adaptation.

After selection by the lowest validation SBP MAE, the code reloads the EMA and requires deterministic FP32 replay on all 185,752 validation pairs. Both SBP and DBP MAEs must agree within 0.0001 mmHg when epoch validation allowed nondeterministic algorithms or 0.0000001 mmHg otherwise. Only a successful replay permits deterministic FP32 scoring of the 193,142 test pairs. An optional independent replay checks both the fit artifacts and a fresh evaluation of the selected EMA. Use the original device and library versions for close numerical agreement.

```sh
# Synthetic CPU training, replay and target loading for all seven models
python -B reproduction/vitaldb_source/test_controls.py -v

# One real fit. Set ARM to any row above and use a new output for each run.
ARM=FULL_TCN
python -B reproduction/vitaldb_source/controls.py fit --architecture "$ARM" \
  --prepared "$PRIVATE/cache" --output "$PRIVATE/refits/$ARM"
python -B reproduction/vitaldb_source/controls.py replay --architecture "$ARM" \
  --prepared "$PRIVATE/cache" --fit "$PRIVATE/refits/$ARM" --device cuda \
  --output "$PRIVATE/replays/$ARM.json"
```

Supply the corresponding `best_ema.pt` and `source_report.json` together to the [target comparator implementation](../comparisons/). Each independent fit writes `selection.json` and `replay.json` alongside the source outputs listed above. Training with deterministic algorithms disabled may yield different weights on repeated runs. The synthetic test uses disposable artificial cases and two CPU epochs per architecture. It checks the workflow only.
