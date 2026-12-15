"""RingHyTiFNet, restricted to the study CNN and its source-grid feature options.
The shared temporal network embeds both PPG windows. Only the target is
transformed by the frequency encoder. build_model() selects the full model.
"""

import torch
from torch import nn
import torch.nn.functional as F
from types import SimpleNamespace
from complex_layers import CompEncoderBlock_new


class F_Block(nn.Module):
    def __init__(self, freq_dim: int = 256, freq_layers: int = 2):
        super(F_Block, self).__init__()
        self.freq_dim = freq_dim
        self.freq_layers = freq_layers
        self.model = CompEncoderBlock_new(freq_layers=self.freq_layers, freq_dim=self.freq_dim)

    def forward(self, x_enc: torch.Tensor):
        freq = torch.fft.rfft(x_enc, dim=2)
        freq = freq / x_enc.shape[1]
        means = torch.mean(freq, dim=2)
        freq_abs = torch.abs(freq)
        stdev = torch.sqrt(torch.var(freq_abs, dim=2, keepdim=True) + 1e-8)
        freq = (freq - means.unsqueeze(1).detach()) / stdev
        freq_pred = self.model(freq)
        freq_pred = freq_pred * stdev
        freq_pred = freq_pred + means.unsqueeze(1).detach()
        freq_pred = freq_pred * freq_pred.shape[1]
        return freq_pred.squeeze(1)


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.args = args
        if args.temporal_encoder != "CNN_FC":
            raise ValueError("Use the separate architecture controls for alternate encoders.")
        self.temporal_encoder = CNN_FC()
        self.frequency_encoder = F_Block(
            freq_dim=self.args.freq_dim, freq_layers=self.args.freq_layers
        )

        self.bp_fc = RegressionHead(
            freq_dim=self.args.freq_dim,
            use_di=self.args.use_di,
            use_bp_level=self.args.use_bp_level,
            use_hr=self.args.use_hr,
            use_diff=self.args.use_diff,
            use_freq=self.args.use_freq,
            use_subnet=self.args.use_subnet,
        )

    def forward(self, x_tgPPG, x_cbPPG, y_cbBP, hr, bp_level, di_feat):
        if x_tgPPG.dim() == 2:
            x_tgPPG = x_tgPPG.unsqueeze(1)
            x_cbPPG = x_cbPPG.unsqueeze(1)
        f_out = self.frequency_encoder(x_tgPPG)  # [B, freq_dim]
        bp_level = bp_level.unsqueeze(1)
        hr = hr.unsqueeze(1)

        out_tg = self.temporal_encoder(x_tgPPG)  # [B,64]
        out_cb = self.temporal_encoder(x_cbPPG)  # [B,64]

        bp = self.bp_fc(out_tg, out_cb, y_cbBP, hr, bp_level, di_feat, f_out)
        return bp, out_cb, out_tg


class Conv_Block(nn.Module):
    def __init__(self, kernel_size=7, in_channels=32, out_channels=32, stride=2):
        super(Conv_Block, self).__init__()
        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class CNN_FC(nn.Module):
    def __init__(self, num_blocks=3, channels=64):
        super(CNN_FC, self).__init__()
        block = []
        block.append(Conv_Block(kernel_size=7, in_channels=1, out_channels=channels, stride=1))
        for i in range(num_blocks):
            block.append(
                Conv_Block(kernel_size=7, in_channels=channels, out_channels=channels, stride=1)
            )
        self.cnn_model = nn.Sequential(*block)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.dropout1 = nn.Dropout(p=0.1)
        self.fc1 = nn.Linear(in_features=channels, out_features=64)  # in_features=channels
        self.bn = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.cnn_model(x)
        x = self.avgpool(x).squeeze(-1)
        x = self.dropout1(x)
        x = self.fc1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class RegressionHead(nn.Module):
    def __init__(
        self,
        freq_dim: int = 256,
        use_di: int = 0,
        use_bp_level: int = 0,
        use_hr: int = 0,
        use_freq: int = 0,
        use_diff: int = 0,
        use_subnet: int = 0,
    ):
        super(RegressionHead, self).__init__()
        self.use_di = use_di
        self.use_bp_level = use_bp_level
        self.use_hr = use_hr
        self.use_diff = use_diff
        self.use_freq = use_freq
        self.use_subnet = use_subnet
        self.freq_dim = freq_dim
        self.fc1 = nn.Linear(194, 64) if self.use_diff else nn.Linear(128, 64)  # y_cb + tg + |diff|
        in_features = 34
        if self.use_hr:
            in_features += 1
        if self.use_bp_level:
            in_features += 1
        if self.use_di:
            in_features += 6
        if self.use_freq:
            in_features += self.freq_dim
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(64)
        self.bp_fc_2 = nn.Linear(64, 32)
        if self.use_subnet:
            self.sbp_fc_3 = nn.Linear(in_features, 1)
            self.dbp_fc_3 = nn.Linear(in_features, 1)
        else:
            self.bp_fc_3 = nn.Linear(in_features, 2)

    def forward(self, y_tgt, y_cal, cal_bp, hr, bp_level, di_feat, f_out):
        cos = F.cosine_similarity(y_tgt, y_cal, dim=1).unsqueeze(1)  # shape: (B,)
        l1 = torch.abs(y_tgt - y_cal).mean(dim=1).unsqueeze(1)  # shape: (B,)
        y_fc = torch.cat([y_tgt, y_cal], dim=1)
        if self.use_diff:
            diff = torch.abs(y_tgt - y_cal)
            diff = 4 * self.layer_norm(diff)
            diff = torch.sqrt(diff**2 + 1e-8)
            y_fc = torch.cat([y_fc, diff, cos, l1], dim=1)
        y = self.relu(self.fc1(y_fc))
        y = self.relu(self.bp_fc_2(y))
        if self.use_subnet:
            sbp_out = y
            dbp_out = y
            if self.use_hr:
                sbp_out = torch.cat([sbp_out, hr], dim=1)
                dbp_out = torch.cat([dbp_out, hr], dim=1)
            if self.use_bp_level:
                sbp_out = torch.cat([sbp_out, bp_level], dim=1)
                dbp_out = torch.cat([dbp_out, bp_level], dim=1)
            if self.use_di:
                sbp_out = torch.cat([sbp_out, di_feat], dim=1)
                dbp_out = torch.cat([dbp_out, di_feat], dim=1)
            if self.use_freq:
                sbp_out = torch.cat([sbp_out, f_out.abs()], dim=1)
                dbp_out = torch.cat([dbp_out, f_out.abs()], dim=1)
            sbp_out = torch.cat([sbp_out, cal_bp], dim=1)
            dbp_out = torch.cat([dbp_out, cal_bp], dim=1)
            sbp_out = self.sbp_fc_3(sbp_out)
            dbp_out = self.dbp_fc_3(dbp_out)
            out = torch.cat([sbp_out, dbp_out], dim=1)
        else:
            out = y
            if self.use_hr:
                out = torch.cat([out, hr], dim=1)
            if self.use_bp_level:
                out = torch.cat([out, bp_level], dim=1)
            if self.use_di:
                out = torch.cat([out, di_feat], dim=1)
            if self.use_freq:
                out = torch.cat([out, f_out.abs()], dim=1)
            out = torch.cat([out, cal_bp], dim=1)
            out = self.bp_fc_3(out)
        return out


FULL_CONFIG = dict(
    temporal_encoder="CNN_FC",
    freq_dim=512,
    freq_layers=2,
    use_di=1,
    use_bp_level=1,
    use_hr=1,
    use_diff=1,
    use_freq=1,
    use_subnet=1,
)


def build_model():
    return Model(SimpleNamespace(**FULL_CONFIG))
