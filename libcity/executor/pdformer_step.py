"""Stateless horizon curriculum and explicit training-only spectral sign draws."""
import torch


def curriculum_horizon(horizon, batches_seen, strategy):
    return min(horizon, strategy['initial_level']+1+batches_seen//strategy['step_size']) if strategy['use_curriculum_learning'] else horizon


def training_step(loss, strategy):
    def step(model, batch, state):
        positions = model.laplacian_positions
        if strategy['random_flip']:
            signs = torch.where(torch.rand(positions.shape[1], device=positions.device) >= .5, 1., -1.)
            positions = positions*signs.to(positions.dtype)
        prediction = model.forward_with_laplacian(loss.inputs(batch), positions)
        horizon = curriculum_horizon(model.horizon, state.batches_seen, strategy)
        raw = batch.get('y_raw')
        return loss(prediction[:, :horizon], batch['y'][:, :horizon], raw[:, :horizon] if raw is not None else None)
    return step
