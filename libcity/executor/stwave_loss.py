"""Independent STWave objectives, bounded raw-batch grouping and inference metrics."""
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from libcity.evaluator.runtime_metrics import ForecastMetrics
from libcity.executor.evaluate import ForecastLoss, StepResult, ExperimentResult, move_batch, model_inputs, write_metrics
from libcity.model.runtime_wavelet import apply_time_operator


class STWaveLoss(ForecastLoss):
    def __init__(self, bundle, config):
        super().__init__(config, bundle.scaler, bundle.metadata.output_dim)
        if self.name != 'masked_mae':
            raise ValueError('STWave requires main and low-frequency masked MAE')
        self.operator = self.dependency = None
        self.groups_seen = 0

    def bind(self, model):
        if not model.static_ready.item():
            raise ValueError('STWave loss needs fitted or checkpoint-owned wavelet operators')
        self.operator = model.target_low.detach().cpu().clone()
        self.dependency = model.target_low_dependency.detach().cpu().clone()

    def valid(self, target):
        result = torch.isfinite(target)
        return result if self.mask_value is None else result & (target != self.mask_value)

    def raw_target(self, batch):
        target = batch.get('y_raw')
        return target[..., :self.output_dim] if target is not None else self.scaler.inverse_transform(batch['y'][..., :self.output_dim])

    def prepare(self, batch):
        if self.operator is None:
            raise ValueError('Bind STWave target operators before preparing objective batches')
        target = self.raw_target(batch)
        # Do this once on the original CPU batch; masks and counts share the same
        # rounded target values regardless of training device or AMP settings.
        with torch.no_grad():
            low = apply_time_operator(target, self.operator, self.dependency)
        return {**batch, '_stwave_low_target': low}

    def components(self, main, low, batch):
        prediction, target = self.raw(main, batch['y'], batch.get('y_raw'))
        auxiliary, _ = self.raw(low, batch['y'], batch.get('y_raw'))
        totals, counts = [], []
        for actual, expected in ((prediction, target), (auxiliary, batch['_stwave_low_target'])):
            if actual.shape != expected.shape:
                raise ValueError('STWave prediction and target objective shapes differ')
            valid = self.valid(expected)
            if not torch.isfinite(actual[valid]).all():
                raise ValueError('STWave prediction contains non-finite values on valid targets')
            totals.append((actual[valid]-expected[valid]).abs().sum())
            counts.append(int(valid.sum().item()))
        return totals, counts, prediction, target

    def __call__(self, prediction, target, raw_target=None):
        raise ValueError('STWave has two objectives; use its registered training step and evaluator')

    def aggregate(self, total, weight):
        return total/self.groups_seen if weight and self.groups_seen else 0.

    def gradient_divisor(self, total, weight):
        return 1 if weight else 0


class ObjectiveGroups:
    """Prefetch one accumulation group of CPU data, never autograd graphs."""
    def __init__(self, loader, loss, accumulation):
        self.loader, self.loss, self.accumulation = loader, loss, accumulation

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        self.loss.groups_seen = 0
        batches = iter(self.loader)
        while group := list(islice(batches, self.accumulation)):
            prepared = [self.loss.prepare(batch) for batch in group]
            counts = [sum(int(self.loss.valid(target).sum().item()) for target in values) for values in (
                [self.loss.raw_target(batch) for batch in prepared], [batch['_stwave_low_target'] for batch in prepared])]
            if any(counts):
                self.loss.groups_seen += 1
            denominators = torch.tensor(counts, dtype=torch.long)
            for batch in prepared:
                yield {**batch, '_stwave_denominators': denominators}


def training_step(loss):
    def step(model, batch, state):
        main, low = model.forward_with_aux(model_inputs(batch, loss.output_dim))
        totals, counts, _, _ = loss.components(main, low, batch)
        denominators = batch['_stwave_denominators'].tolist()
        objective = sum(total/count if count else total*0.
                        for total, count in zip(totals, denominators, strict=True))
        return StepResult(objective, int(any(counts)))
    return step


def evaluate(model, loader, *, device, loss_fn, evaluation, directory=None, prefix=''):
    model.eval()
    loss_fn.bind(model)
    accumulator = ForecastMetrics(evaluation['metrics'], evaluation['mask_value'], evaluation['mode'])
    totals, counts = np.zeros(2), np.zeros(2, dtype=np.int64)
    export = directory is not None and evaluation['save_predictions']
    predictions, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(loss_fn.prepare(batch), device)
            main, low = model.forward_with_aux(model_inputs(batch, loss_fn.output_dim))
            numerators, denominators, prediction, target = loss_fn.components(main, low, batch)
            totals += [part.item() for part in numerators]
            counts += denominators
            accumulator.update(prediction, target)
            if export:
                predictions.append(prediction.cpu().numpy())
                targets.append(target.cpu().numpy())
    branches = np.divide(totals, counts, out=np.zeros(2), where=counts > 0)
    metrics = {prefix+name: value for name, value in accumulator.compute().items()}
    metrics.update({prefix+'loss': float(branches.sum()), prefix+'main_loss': float(branches[0]),
                    prefix+'low_frequency_loss': float(branches[1])})
    artifacts = {}
    if directory is not None:
        directory = Path(directory)
        artifacts = write_metrics(metrics, directory)
        path = directory/'predictions.npz'
        if export:
            np.savez_compressed(path, prediction=np.concatenate(predictions), truth=np.concatenate(targets))
            artifacts['predictions'] = path
        else:
            path.unlink(missing_ok=True)
    return ExperimentResult(metrics, artifacts)
