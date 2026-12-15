"""Three-task uncertainty-weighted Huber loss used in the source fits."""
# Original author: Bin Liu. (C)Copyright at Ninenovo
# Adapted for this release to keep only the published training configuration.

import torch
from torch import nn


class SourceLoss(nn.Module):
    """Fit log variances for systolic, diastolic and pulse pressure."""

    def __init__(self):
        super().__init__()
        self.loss = nn.HuberLoss(delta=5.0)
        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, predicted, target):
        pred_sbp, pred_dbp = predicted[:, :1], predicted[:, 1:2]
        true_sbp, true_dbp = target[:, :1], target[:, 1:2]
        losses = (
            self.loss(pred_sbp, true_sbp),
            self.loss(pred_dbp, true_dbp),
            self.loss(pred_sbp - pred_dbp, true_sbp - true_dbp),
        )
        terms = [
            0.5 * torch.exp(-self.log_vars[i]) * value + 0.5 * self.log_vars[i]
            for i, value in enumerate(losses)
        ]
        return terms[0] + terms[1] + terms[2]
