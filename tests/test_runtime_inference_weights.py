"""Standalone model weights support independent evaluation."""
from copy import deepcopy
import shutil

import numpy as np
import pytest

from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import atomic_fixture
from runtime_helpers import tiny_config

pytestmark = pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')


def test_pipeline_evaluates_plain_weights_with_new_batches_without_training_components(tmp_path, monkeypatch):
    atomic_fixture(tmp_path/'raw')
    cfg = tiny_config(tmp_path, 'trained', epochs=1)
    trained = run_experiment('train', config=cfg)
    copied = tmp_path/'weights.pth'
    shutil.copyfile(trained.artifacts['best'], copied)
    evaluation = deepcopy(cfg)
    evaluation['runtime']['exp_id'] = 'evaluated'
    evaluation['training'].update(epochs=4, batch_size=7)
    evaluation['data']['pad_training'] = True
    evaluation['evaluation'] = dict(batch_size=3)
    import libcity.executor.train as training
    monkeypatch.setattr(training, 'build_optimizer', lambda *_: pytest.fail('Evaluation initialized an optimizer'))
    monkeypatch.setattr(training, 'MetricTracker', lambda *_: pytest.fail('Evaluation initialized a training recorder'))
    result = run_experiment('evaluate', config=evaluation, checkpoint=copied)
    with np.load(trained.artifacts['predictions']) as left, np.load(result.artifacts['predictions']) as right:
        np.testing.assert_allclose(left['prediction'], right['prediction'], rtol=2e-6, atol=2e-6)
        np.testing.assert_equal(left['truth'], right['truth'])
