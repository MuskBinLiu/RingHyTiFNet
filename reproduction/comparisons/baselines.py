"""Study-specific implementations of the three Figure 9 prediction paths.

The shared encoder runs twice, but only the target embedding reaches the BP
readout. The temporary final layers preserve the study's initialization order
and are discarded before fitting. State keys match the tested study models.
"""

import torch
from torch import nn
from torch.nn import functional as F


class EvaluationGRU(nn.GRU):
    """Use the cuDNN reserve space when fitting a deterministic single-layer GRU."""

    def forward(self, x, hx=None):
        if not (torch.is_grad_enabled() and x.is_cuda and not self.training):
            return super().forward(x, hx)
        if self.dropout or self.num_layers != 1:
            raise RuntimeError("Unexpected recurrent architecture")
        self.training = True
        try:
            return super().forward(x, hx)
        finally:
            self.training = False


class SameConv(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.conv = nn.Conv1d(inputs, 50, 7)

    def forward(self, x):
        return self.conv(F.pad(x, (3, 3)))


class ConvolutionalGRU(nn.Module):
    """BPCRNN with 100 Hz input and the Figure 9 readout dimensions."""

    def __init__(self):
        super().__init__()
        for k, channels in enumerate((1, 50, 50), 1):
            self.add_module(
                f"conv{k}", nn.Sequential(SameConv(channels), nn.BatchNorm1d(50), nn.ReLU())
            )
        self.gru = EvaluationGRU(100, 25, batch_first=True)
        self.fc1 = nn.Sequential(
            nn.Linear(25000, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.25)
        )

    def forward(self, x):
        early = self.conv1(x)
        last = self.conv3(self.conv2(early))
        signal = torch.cat([early, last], 1).transpose(1, 2)
        out, _ = self.gru(signal)
        return self.fc1(out.transpose(1, 2).flatten(1))


class TemporalResidual(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.conv1 = nn.Conv1d(inputs, inputs, 7, padding=3, groups=inputs)
        self.bn1 = nn.BatchNorm1d(inputs)
        self.l1 = nn.Linear(inputs, width)
        self.l2 = nn.Linear(width, width)
        self.bn3 = nn.BatchNorm1d(width)
        self.convres = nn.Conv1d(inputs, width, 1)
        self.bnres = nn.BatchNorm1d(width)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x))).transpose(1, 2)
        h = self.l2(F.relu(self.l1(h))).transpose(1, 2)
        residual = self.bnres(self.convres(x))
        return F.avg_pool1d(F.relu(self.bn3(h) + residual), 2)


class TemporalFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporalblock = nn.Sequential()
        widths = (1, 32, 64, 128, 128)
        for i, (left, right) in enumerate(zip(widths, widths[1:])):
            self.temporalblock.add_module(f"tresblock{i}", TemporalResidual(left, right))
        self.t_gru = EvaluationGRU(128, 128, batch_first=True)
        self.t_bn1 = nn.BatchNorm1d(62)

    def forward(self, x):
        features = self.temporalblock(x).transpose(1, 2)
        return self.t_bn1(self.t_gru(features)[0])


class Spatiotemporal(nn.Module):
    """PPG branch of the STNN implementation evaluated in Figure 9."""

    def __init__(self):
        super().__init__()
        self.ppg_feature_gen = TemporalFeatures()
        self.dense = nn.Sequential(
            nn.Flatten(), nn.Linear(62 * 128, 64), nn.ReLU(), nn.Dropout(0.25)
        )

    def forward(self, x):
        return self.dense(self.ppg_feature_gen(x))


class TargetReadout(nn.Module):
    personal_head = "fc."

    def __init__(self, encoder):
        super().__init__()
        self.temporal_encoder = encoder
        # The study instantiated the encoder's output layer before replacing it.
        self.temporal_encoder.fc = nn.Linear(64, 2)
        self.temporal_encoder.fc = nn.Identity()
        self.fc = nn.Linear(64, 2)

    def forward(self, target, reference, calibration_bp, hr, grade, demographics):
        if target.ndim == 2:
            target, reference = target.unsqueeze(1), reference.unsqueeze(1)
        features = self.temporal_encoder(target)
        calibration = self.temporal_encoder(reference)
        return self.fc(features), features, calibration
