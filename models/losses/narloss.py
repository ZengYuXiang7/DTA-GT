import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class NARLoss(nn.Module):
    def __init__(
        self,
        lambda_mse: float = 1.0,
        lambda_rank: float = 0.2,
        lambda_consist: float = 1.0,
    ):
        super().__init__()
        self.lambda_mse = lambda_mse
        self.lambda_rank = lambda_rank
        self.lambda_consist = lambda_consist
        self.loss_mse = nn.MSELoss()
        self.loss_consist = nn.L1Loss()

    def _rank_loss(self, predict: Tensor, target: Tensor):
        # 每个样本随机配对，只对真实值不同的配对计算排序损失。
        index = torch.randperm(predict.shape[0], device=predict.device)
        prediction_delta = predict - predict[index]
        target_delta = target - target[index]
        valid_pairs = target_delta.ne(0)
        pair_losses = F.softplus(-target_delta.sign() * prediction_delta)
        rank_loss = pair_losses[valid_pairs].sum() / valid_pairs.sum().clamp_min(1)
        return rank_loss

    def forward(self, predict: Tensor, target: Tensor):
        # 在同一标签尺度上计算平方误差。
        loss_mse = self.loss_mse(predict, target) * self.lambda_mse
        loss_rank = self._rank_loss(predict, target) * self.lambda_rank

        loss = loss_mse + loss_rank
        return {
            "loss": loss,
            "loss_mse": loss_mse,
            "loss_rank": loss_rank,
        }
