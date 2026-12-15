# Reproduction guide

Start with the [generated CPU checks](../README.md). Use a protected workspace outside the checkout for study inputs and outputs. Run all command-line examples from the repository root, with Python assertions enabled. The guides identify the expected files and distinguish fitting from scoring previously saved predictions.

## From paper result to program

| Study question | Guide and entry points | Unit of analysis |
| --- | --- | --- |
| How was the source representation learned? | [VitalDB](vitaldb_source/README.md) · `prepare.py`, `train.py`, `grid.py`, `replay.py`, `controls.py` | Cases in the frozen source split. Select on validation and evaluate on test. |
| Does target-domain adaptation help? | [Static evaluation](static/README.md) · `prepare.py`, `train.py`, `compare_methods.py` | Six methods per initialization. Average 4,581 test windows within 695 measurement groups, then give each of 187 registrations equal weight. |
| How do the model choices affect error? | [Static controls](comparisons/README.md) · `fit.py`, `compare.py` | Same folds, 779 calibration windows and five seeds. Report pooling and personalization separately. Differences are control minus full CNN. |
| Do the scalar inputs explain low error? | [Scalar comparisons](scalar_baselines/README.md) | Separate the matched calibration budget from the secondary regression with additional labels and posture. |
| How much does the choice of personal parameters matter? | [Terminal heads](head_tuning/README.md) | Reuse the pooled checkpoint from the matching fold and seed. Only update terminal layers. |
| Does the model capture within-person variation? | [Static and Dynamic tracking](tracking/README.md) · [`static_bp.py`](tracking/static_bp.py), [`dynamic_bp.py`](tracking/dynamic_bp.py) | Static measurement groups and Dynamic windows or nominal time blocks. An MAE reduction alone does not imply improved tracking. |
| Does performance persist across days? | [Daily](daily/README.md) · `prepare.py`, `train.py`, `score.py` | First five cuff readings per user, later dates for testing. One pooled fit. Average within cuff, then within user. |

The Table 3 conditions are calibration carry-forward, fixed bias correction (BC), direct transfer, direct personalization, pooled fine-tuning and personalization after pooling. The older four-column scorer supports checking a saved submission against its original predictions. Use the six-condition scorer for Table 3. A five-seed standard deviation describes training variability. A paired percentile interval resamples the same people or linked clusters on both sides of a comparison, conditional on the fits.

## Scope of the supporting modules

[Core](core/) contains the shared CNN, complex frequency encoder, checkpoint validation and training primitives. `core/run_stages.py` and `core/run_no_waveform.py` implement the Dynamic fits. [Statistics](statistics/) contains the repeated-measures and resampling functions. [Architecture](architecture/) defines the adapted temporal models and maps model weights to the ablations.

The standalone Static commands in [core](core/), [personalization](personalization/), [architecture](architecture/), [architecture metrics](architecture_metrics/) and [statistics](statistics/) retain the earlier 184-registration sensitivity protocol. Use the dedicated guides above for the 187-registration analysis. Keep the two sets of artifacts separate. The original within-cohort experiment, archival checks of earlier predictions, external dataset exports and journal artwork are outside the scope of the held-out workflows.

## Verification and access

The source manifests identify the files in this distribution. Historical signatures in protocol files refer to study inputs or experiment definitions. Obtain the prepared inputs and fixed splits separately under the applicable access conditions. The [Static workflow](static/README.md) can evaluate an independently pretrained CNN after validation replay. To repeat the published fits, [Dynamic](tracking/README.md) requires the archived source checkpoint and [Daily](daily/README.md) requires the primary Static experiment's VitalDB checkpoint. Both training scripts check the file digest before fitting. The [tracking scripts](tracking/README.md) can score existing predictions without loading model weights.

The generated tests exercise model updates, sample pairing, prediction inputs, frozen weights, bootstrap units, file checks and rejection of inconsistent metadata. Some fixtures simulate complete scoring layouts while using a reduced training budget. These exercises measure implementation behavior only. Keep all clinical files, predictions, fitted states, reports and logs on protected storage. Direct Python interfaces assume a trusted caller.
