"""Explicit normalized MSE objective; public forecast metrics remain raw-scale."""
import torch

from libcity.executor.evaluate import ForecastLoss, StepResult


class STTSNetLoss(ForecastLoss):
    def __init__(self, bundle, config):
        if config != {'name': 'normalized_mse'}:
            raise ValueError('STTSNet loss must be {"name": "normalized_mse"}')
        super().__init__(config, bundle.scaler, bundle.metadata.output_dim)

    def __call__(self, prediction, target, raw_target=None):
        target = target[..., :self.output_dim]
        if prediction.shape != target.shape:
            raise ValueError('STTSNet normalized MSE prediction/target shapes differ')
        valid = torch.isfinite(raw_target[..., :self.output_dim] if raw_target is not None else target)
        count = int(valid.sum().item())
        if not count:
            return StepResult(prediction[valid].sum(), 0)
        prediction, target = prediction[valid], target[valid]
        if prediction.dtype in (torch.float16, torch.bfloat16):
            prediction = prediction.float()
        if target.dtype in (torch.float16, torch.bfloat16):
            target = target.float()
        if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
            raise ValueError('STTSNet normalized MSE requires finite predictions and normalized valid targets')
        return StepResult((prediction-target).square().mean(), count)
