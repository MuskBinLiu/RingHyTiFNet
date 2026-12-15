# Attribution and modifications

The code in this distribution is covered by [Apache-2.0](LICENSE) except where a separate notice applies. Existing author and rights notices are retained in the relevant files. The original study model was adapted to a standalone implementation. The adaptation removes unused model options, reduces the complex encoder module to its dependencies, and retains the study state dictionary keys. The source training loss is restricted to the three-task configuration. The command-line tools add path checks and reduce console output.

## Architecture controls

[Adapted backbones](reproduction/architecture/baseline_backbones.py) and [study wrappers](reproduction/architecture/models.py) use the following components.

* [Net1D](https://github.com/hsd1503/resnet1d/blob/master/net1d.py), Shenda Hong, March 2020. See the [Apache-2.0 license](third_party/resnet1d-LICENSE).
* [Temporal Convolutional Network](https://github.com/locuslab/TCN/blob/master/TCN/tcn.py), copyright (c) 2018 CMU Locus Lab. See the [MIT license](third_party/TCN-LICENSE).

LiuBin adapted these components for the study. The wrapper projects features to the common width and connects them to a shared reference-conditioned regression head. The TCN adaptation makes the weight normalization parameters explicit and removes redundant module aliases. The [tests](reproduction/architecture/test_architecture.py) compare the forward pass and parameter registration. The [source manifest](reproduction/architecture/baseline_source_manifest.json) identifies the archived study adaptations. Upstream repositories may have changed since the study.

## Transfer comparisons from Figure 9

[Study implementations](reproduction/comparisons/baselines.py) reproduce the prediction heads and temporal encoders evaluated here. The comparisons refer to Joung et al. (2023) for PPG2BP-net, Leitner, Chiang and Dey (2022) for BPCRNN, and Fan et al. (2023) for the spatiotemporal network used in FewShotBP. These implementations follow the paired study interface. Each prediction head uses only the target PPG features. The adaptation and test protocols are those of this study. Attribution does not imply endorsement by the authors of the comparison methods.

No institutional data, third-party datasets, fonts or model weights are distributed under this code license.
