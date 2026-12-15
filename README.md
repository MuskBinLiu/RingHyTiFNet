<div align="center">

# RingHyTiFNet

### Personalized blood pressure estimation from ring PPG

[![Python 3.11](assets/python.svg)](#installation)
[![PyTorch 2.6](assets/pytorch.svg)](requirements.txt)
[![License Apache 2.0](assets/license.svg)](LICENSE)

<a href="assets/architecture.png"><img src="assets/architecture.png" width="100%" alt="RingHyTiFNet architecture. Target and calibration PPG share a temporal CNN. A frequency encoder processes the target PPG. The model combines these features with calibration blood pressure and covariates to estimate SBP and DBP."></a>

<sub><b>Figure 2.</b> RingHyTiFNet architecture for cuffless blood pressure estimation from ring PPG. <a href="assets/architecture.png">View full size</a></sub>

**[Model](reproduction/core/model.py)** · **[CPU demo](examples/synthetic_pipeline.py)** · **[Experiment guide](reproduction/README.md)**

[Highlights](#highlights) · [Installation](#installation) · [Quickstart](#quickstart) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

</div>

## Highlights

- **A personal reference.** A shared CNN encodes both PPG windows. The model compares their features and combines the result with the [target spectrum](reproduction/core/complex_layers.py), calibration BP and physiological measurements.
- **From fingertip to finger pulp.** We pretrain on transmissive fingertip photoplethysmography (PPG) from VitalDB, fine-tune on reflective finger-pulp PPG from multiple ring wearers, then adapt the model to each wearer using their calibration data.
- **Three evaluation settings.** Fine-tuning on ring data reduced mean absolute error for both systolic and diastolic pressure compared with direct transfer from VitalDB on [Ring-BP Static, Dynamic and Daily](#evaluation).

## Installation

Use Python 3.11 in a fresh environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
```

The CPU example uses PyTorch 2.6 and torchvision 0.21. Full training requires CUDA.

## Quickstart

Try the full model on a CPU with synthetic signals and random weights. No study data or checkpoint is required.

```bash
python -B examples/synthetic_pipeline.py
```

The [demo](examples/synthetic_pipeline.py) fits a pooled model and personalizes it for two held-out synthetic participants. Look for `"status": "passed"` in the final line.

### Run a forward pass

Start Python in [`reproduction/core/`](reproduction/core/). The following example passes one pair of synthetic windows through the network.

```python
import torch
from model import build_model

model = build_model().eval()
target = torch.randn(1, 1000)
reference = torch.randn(1, 1000)

with torch.inference_mode():
    bp, ref_features, target_features = model(
        x_tgPPG=target,
        x_cbPPG=reference,
        y_cbBP=torch.tensor([[120., 80.]]),
        hr=torch.tensor([72.]),
        bp_level=torch.tensor([1.]),
        di_feat=torch.tensor([[40., 170., 65., 22.5, 0., 1.]]),
    )

print(bp.shape)  # torch.Size([1, 2])
```

The two columns represent systolic and diastolic blood pressure (SBP and DBP). With random weights, only the output shape is meaningful.

<details>
<summary><b>Model inputs and outputs</b></summary>

The full model has 13,230,902 parameters. Each row in a batch of size `B` pairs a target window with a calibration window from the same person.

| Input | Shape | Description |
| --- | --- | --- |
| `x_tgPPG` | B × 1000 | Target PPG, 10 seconds at 100 Hz |
| `x_cbPPG` | B × 1000 | Calibration PPG at the same sampling rate |
| `y_cbBP` | B × 2 | Calibration SBP and DBP in mmHg |
| `hr` | B | Heart rate during the target window |
| `bp_level` | B | BP grade at calibration |
| `di_feat` | B × 6 | Age, height in cm, weight in kg, BMI and two sex indicators |

The [model](reproduction/core/model.py) returns the BP estimates (B × 2), the calibration features (B × 64) and the target features (B × 64), in that order.

</details>

## Training

1. **[Pretrain on VitalDB](reproduction/vitaldb_source/README.md).** Pair fingertip PPG with invasive arterial pressure. Select the exponential moving average (EMA) checkpoint that minimizes mean absolute error for SBP on the validation set.
2. **[Fine-tune on ring PPG](reproduction/static/README.md).** For the held-out Static experiment, use calibration windows from the training folds. The validation fold selects the pooled checkpoint.
3. **[Personalize](reproduction/static/train.py).** Make a separate copy of the pooled model for each wearer. Update it using only that wearer's calibration windows and reserve later measurements for evaluation.

[Architecture comparisons](reproduction/comparisons/README.md) separate changes to the shared temporal CNN from removal of the difference or spectral features. Further experiments test [scalar inputs alone](reproduction/scalar_baselines/README.md) and [updates to the final regression layers](reproduction/head_tuning/README.md).

## Evaluation

| Dataset | Research question | Evaluation |
| --- | --- | --- |
| [Ring-BP Static](reproduction/static/README.md) | How accurate are estimates for a new wearer after calibration? | 187 registrations, 695 follow-up measurement groups, five folds |
| [Ring-BP Dynamic](reproduction/tracking/README.md) | Does the model capture the direction and size of changes within a person? | 100 participants with continuous reference BP |
| [Ring-BP Daily](reproduction/daily/README.md) | How well does calibration transfer to later days? | 59 users, five calibration readings each, 7,342 follow-up readings |

In the held-out Static evaluation, personalization reduced mean absolute error from **8.67 to 4.90 mmHg** for SBP and **5.84 to 3.75 mmHg** for DBP. Repeating the calibration BP gave lower errors still (3.58 and 3.24 mmHg). In Dynamic, the model underestimated the size of BP changes.

<details>
<summary><b>Run the full CPU checks</b></summary>

From the repository root, run

```bash
python -B reproduction/run_checks.py
```

The checks use generated data to test pretraining, checkpoint replay, transfer, personalization, scoring and paired comparisons. The [experiment guide](reproduction/README.md) links each analysis to the scripts and prepared inputs required to reproduce the study.

</details>

## Data and weights

The CPU examples run on synthetic signals. Reproducing the reported results requires the prepared study inputs and fixed data splits. The [Dynamic](reproduction/tracking/README.md) and [Daily](reproduction/daily/README.md) training scripts also require the specific VitalDB checkpoints used in each experiment.

The repository excludes study recordings, individual predictions, trained weights and device-specific processing of raw recordings.

Obtain VitalDB through its [data provider](https://vitaldb.net/dataset/). Contact the corresponding author to request de-identified Ring-BP derivatives. Access depends on institutional approval, participant consent and data-use agreements. Keep all study inputs, checkpoints and outputs outside the repository.

## Citation

```bibtex
@unpublished{liu_ringhytifnet,
  title  = {Cuffless Blood Pressure Estimation from Wearable Ring {PPG} via Cross-Domain Pretraining and Personalization},
  author = {Liu, Bin and Chen, Jiarong and Wang, Min and Shi, Wenqi and
            Sze, Siufung and Wang, Guoxing and Chen, Cheng},
  note   = {Manuscript}
}
```

## License

The code is available under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the licenses of adapted components.
