"""Original full PDFormer, independent attention and real static lifecycle."""
import ast
from functools import partial
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.executor.components import build_scheduler
from libcity.executor.evaluate import ForecastLoss
from libcity.executor.pdformer_train import initialize_static, train
from libcity.executor.pdformer_step import curriculum_horizon, training_step
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model.traffic_flow_prediction.runtime_pdformer import PDFormer, attention, historical_patterns
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import pdformer_fixture
from libcity.utils.runtime_checkpoint import rng_state
from libcity.utils.normalization import StandardScaler
from runtime_helpers import make_context

pytestmark = pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL = dict(embed_dim=8, skip_dim=8, geo_num_heads=2, sem_num_heads=1, t_num_heads=1, enc_depth=2)
STAGES = ('temporal', 'patterns', 'laplacian', 'geography')


def metadata(nodes=4, features=2, outputs=2, pattern=3, clusters=2, rank=5):
    return DatasetMetadata('PatternTiny', nodes, features, outputs, adjacency=np.eye(nodes),
        input_layout=dict(kind='window', pdformer=dict(pattern_size=pattern, clusters=clusters, laplacian_dim=rank)))


def ready(model):
    generator = np.random.default_rng(31)
    geo = generator.random((model.nodes, model.nodes)) < .5
    sem = generator.random((model.nodes, model.nodes)) < .5
    np.fill_diagonal(geo, False); np.fill_diagonal(sem, False)
    model.bind_static(generator.normal(size=model.pattern_keys.shape), generator.normal(size=model.laplacian_positions.shape), geo, sem)
    return model


def inputs(model, batch=2, dtype=torch.float64):
    source = torch.randn(batch, model.steps, model.nodes, model.features, dtype=dtype, requires_grad=True)
    times = torch.arange(model.steps)
    calendar = torch.stack((times % 7, (times*71) % 1440), -1)[None].expand(batch, -1, -1).clone()
    return dict(X=source, history_features=calendar)


def original_module():
    path = Path(__file__).resolve().parents[1]/'libcity/model/traffic_flow_prediction/PDFormer.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    definitions = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    namespace = dict(math=math, np=np, torch=torch, nn=nn, F=F, partial=partial,
        getLogger=logging.getLogger, AbstractTrafficStateModel=AbstractTrafficStateModel)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('case', ['default', 'pre', 'post_dropout', 'no_calendar', 'day_only', 'week_only'])
def test_complete_original_three_branch_network_and_all_parameter_input_gradients(case):
    params = {} if case == 'default' else dict(SMALL)
    if case == 'pre': params['type_ln'] = 'pre'
    if case == 'post_dropout': params.update(drop=.15, attn_drop=.2, drop_path=.25)
    if case in ('no_calendar', 'day_only', 'week_only'):
        params.update(add_time_in_day=case == 'day_only', add_day_in_week=case == 'week_only')
    meta = metadata()
    native = ready(PDFormer(meta, 12, 3, **params).double())
    native.train(case == 'post_dropout')
    generator = torch.Generator().manual_seed(113)
    with torch.no_grad():
        for name, value in native.named_parameters():
            value.copy_(torch.randn(value.shape, generator=generator, dtype=value.dtype)*.12)
            if '.norm' in name and name.endswith('.weight'): value.add_(1.)
    old = original_module()['PDFormer'](dict(params, type_ln=params.get('type_ln', 'post'), s_attn_size=3,
        input_window=12, output_window=3, output_dim=2, lape_dim=5, dtw_delta=2),
        dict(feature_dim=10, ext_dim=8, num_nodes=4, dtw_matrix=np.eye(4), sh_mx=np.eye(4),
             adj_mx=np.eye(4), pattern_keys=native.pattern_keys.numpy())).double()
    old.train(native.training)
    old.geo_mask, old.sem_mask = native.geo_mask.clone(), native.sem_mask.clone()
    old.pattern_keys = native.pattern_keys.clone()
    original = old.state_dict()
    with torch.no_grad():
        for name, value in native.state_dict().items():
            if name not in original: continue
            if name.endswith('position_encoding.pe'): original[name][:, :12].copy_(value)
            else: original[name].copy_(value)
    batch = inputs(native)
    other = batch['X'].detach().clone().requires_grad_()
    calendar = batch['history_features']
    fraction = calendar[..., 1].to(torch.float64)[:, :, None, None].expand(-1, -1, 4, 1)/1440
    week = F.one_hot(calendar[..., 0], 7).to(torch.float64)[:, :, None].expand(-1, -1, 4, -1)
    packed = torch.cat((other, fraction, week), -1)
    torch.manual_seed(29); actual = native(batch)
    torch.manual_seed(29); expected = old({'X': packed}, lap_mx=native.laplacian_positions)
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
    assert actual.abs().max() > .03
    weight = torch.randn(actual.shape, generator=generator, dtype=actual.dtype)
    (actual*weight).sum().backward(); (expected*weight).sum().backward()
    torch.testing.assert_close(batch['X'].grad, other.grad, rtol=2e-9, atol=2e-10)
    old_parameters = dict(old.named_parameters())
    for name, value in native.named_parameters():
        assert value.grad is not None, name
        torch.testing.assert_close(value.grad, old_parameters[name].grad, rtol=2e-9, atol=2e-10, msg=name)


@pytest.mark.parametrize('nodes,steps,horizon,features,outputs,pattern', [(1,1,1,3,2,1), (3,5,7,4,2,3), (2,101,2,2,1,3)])
def test_general_windows_are_finite_label_free_rng_free_and_batch_independent(nodes, steps, horizon, features, outputs, pattern):
    model = ready(PDFormer(metadata(nodes, features, outputs, pattern), steps, horizon, **SMALL).double()).eval()
    batch = inputs(model)
    before = torch.get_rng_state().clone()
    actual = model(batch)
    assert actual.shape == (2, horizon, nodes, outputs) and torch.isfinite(actual).all()
    torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
    torch.testing.assert_close(model({name: value[:1] for name, value in batch.items()}), actual[:1], rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(model({**batch, 'y': torch.full_like(actual, torch.nan)}), actual, rtol=0, atol=0)
    actual.square().mean().backward()
    assert torch.isfinite(batch['X'].grad).all()
    if features > outputs: assert batch['X'].grad[..., outputs:].abs().sum() > 0


@pytest.mark.parametrize('size', [1, 3, 5])
def test_left_padded_patterns_match_independent_time_indexing_and_gradients(size):
    source = torch.randn(2, 5, 3, 4, dtype=torch.float64, requires_grad=True)
    other = source.detach().clone().requires_grad_()
    expected = torch.stack([torch.stack([other[:, time-size+1+lag, :, :2] if time-size+1+lag >= 0 else
        torch.zeros_like(other[:, 0, :, :2]) for lag in range(size)], -2) for time in range(5)], 1)
    actual = historical_patterns(source, size, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward(); expected.square().sum().backward()
    torch.testing.assert_close(source.grad, other.grad, rtol=0, atol=0)


@pytest.mark.parametrize('masked', [False, True])
def test_attention_matches_independent_scalar_formula_with_empty_neighborhood_gradients(masked):
    parts = [torch.randn(2, 2, 3, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    other = [value.detach().clone().requires_grad_() for value in parts]
    mask = torch.tensor([[False, True, False], [True, True, True], [False, False, True]]) if masked else None
    batches = []
    for batch in range(2):
        heads = []
        for head in range(2):
            rows = []
            for query in range(3):
                keys = [key for key in range(3) if mask is None or not mask[query, key]]
                if not keys: rows.append(other[2][batch, head, 0]*0); continue
                weights = torch.stack([(other[0][batch, head, query]*other[1][batch, head, key]).sum()*.5 for key in keys]).softmax(0)
                rows.append(sum(weight*other[2][batch, head, key] for weight, key in zip(weights, keys)))
            heads.append(torch.stack(rows))
        batches.append(torch.stack(heads))
    expected = torch.stack(batches)
    actual = attention(*parts, .5, None, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.square().sum().backward(); expected.square().sum().backward()
    for one, two in zip(parts, other): torch.testing.assert_close(one.grad, two.grad, rtol=2e-12, atol=2e-12)


def configuration(root, name='run', **training):
    return dict(data=dict(dataset='PatternTiny', data_dir=str(root/'raw'), cache_dir=str(root/'cache'), cache=True,
        input_window=7, output_window=3, scaler={'name':'standard'}, pad_training=False,
        graph=dict(patterns=dict(clusters=2, max_iter=3, candidate_days=1))),
        model=dict(name='PDFormer', params={**SMALL, 'drop':.1, 'attn_drop':.1, 'drop_path':.2}),
        training={'epochs':3, 'batch_size':8, 'shuffle':True, 'accumulation_steps':2,
            'scheduler':dict(name='warmup_restart_cosine',interval='epoch',T_max=3,warmup_steps=1,
                warmup_lr_init=.00001,eta_min=.0001,cycle_decay=.1),
            'strategy':dict(step_size=3), **training},
        evaluation=dict(batch_size=5,save_predictions=True),
        runtime=dict(device='cpu',seed=17,num_threads=1,output_dir=str(root/'runs'),exp_id=name))


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor): torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for one, two in zip(left, right): assert_nested_equal(one, two)
    else: assert left == right


def test_real_training_prefix_static_fit_has_independent_caches_and_preserves_rng(tmp_path):
    pdformer_fixture(tmp_path/'raw', 'PatternTiny', steps=120)
    context = make_context(configuration(tmp_path))
    try:
        before = rng_state()
        report = initialize_static(context)
        assert_nested_equal(before, rng_state())
        assert context.model.static_ready.item() and report['temporal']['complete_periods'] == 3
        assert all(report[name]['cache']['status'] == 'miss' for name in STAGES)
        assert context.bundle.train.dataset.windows.raw_observations is None
        assert report['temporal']['observed_features'] == 3 and context.model.outputs == 2
        score = train(context, until_epoch=2)
        assert math.isfinite(score) and context.state.epoch == 2 and context.state.optimizer_steps > 0
    finally: context.tracker.close()


@pytest.mark.parametrize('warmup', [0, 2])
def test_original_epoch_cosine_warmup_restart_curve_and_restore(warmup):
    parameter = nn.Parameter(torch.ones(1)); optimizer = torch.optim.SGD([parameter],lr=.01)
    scheduler = build_scheduler(optimizer,dict(name='warmup_restart_cosine',interval='epoch',T_max=4,
        warmup_steps=warmup,warmup_lr_init=.001,eta_min=.0001,cycle_decay=.1),epochs=10,steps_per_epoch=3)
    for epoch in range(10):
        expected = .001+epoch*(.01-.001)/warmup if epoch<warmup else .1**(epoch//4)*(.0001+.5*(.01-.0001)*(1+math.cos(math.pi*(epoch%4)/4)))
        assert optimizer.param_groups[0]['lr'] == pytest.approx(expected)
        optimizer.step(); scheduler.scheduler.step()


def test_curriculum_is_stateless_matches_original_increment_at_zero_and_uses_microbatches():
    strategy = dict(use_curriculum_learning=True,step_size=3,initial_level=0,random_flip=False)
    assert [curriculum_horizon(4,b,strategy) for b in range(11)] == [1,1,1,2,2,2,3,3,3,4,4]
    strategy['initial_level'] = 2
    assert curriculum_horizon(4,0,strategy) == 3
    strategy['use_curriculum_learning'] = False
    assert curriculum_horizon(4,0,strategy) == 4


def test_explicit_flip_and_curriculum_loss_preserve_raw_zero_nan_and_unsupervised_gradients():
    model = ready(PDFormer(metadata(), 5, 4, **SMALL).double()).eval()
    batch = inputs(model)
    raw = torch.randn(2,4,4,2,dtype=torch.float64)+10
    raw[0,0,0,0] = 0.; raw[0,1,0,0] = torch.nan
    batch.update(y=(raw-4)/2, y_raw=raw)
    loss = ForecastLoss(dict(name='masked_mae',mask_value=0.),StandardScaler(4.,2.),2)
    strategy = dict(use_curriculum_learning=True,step_size=3,initial_level=0,random_flip=True)
    positions = model.laplacian_positions.clone()
    torch.manual_seed(83)
    signs = torch.where(torch.rand(positions.shape[1])>=.5,1.,-1.).double()
    expected = model.forward_with_laplacian(loss.inputs(batch),positions*signs)
    valid = torch.isfinite(raw[:,:2]) & (raw[:,:2]!=0)
    objective = (expected[:,:2]*2+4-raw[:,:2])[valid].abs().mean()
    torch.manual_seed(83)
    result = training_step(loss,strategy)(model,batch,SimpleNamespace(batches_seen=3))
    assert result.weight == int(valid.sum())
    torch.testing.assert_close(result.loss,objective,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(model.laplacian_positions,positions,rtol=0,atol=0)
    expected.retain_grad(); objective.backward()
    assert not expected.grad[:,2:].any() and expected.grad[:,:2].abs().sum()>0


def test_real_id_minute_phase_ext_and_future_observations_do_not_leak_to_fitted_state(tmp_path):
    folder = pdformer_fixture(tmp_path/'raw')
    path = folder/'PatternTiny.dyna'; frame = pd.read_csv(path)
    frame['time'] = (pd.to_datetime(frame['time'],utc=True)+pd.Timedelta(minutes=2)).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    frame.to_csv(path,index=False)
    times = sorted(frame['time'].unique())
    pd.DataFrame(dict(ext_id=range(len(times)),time=times,temperature=np.arange(len(times))*.1)).to_csv(folder/'PatternTiny.ext',index=False)
    config = configuration(tmp_path,'first'); config['data']['features'] = dict(load_external=True)
    first = make_context(config)
    try:
        initialize_static(first)
        fitted = {key:value.clone() for key,value in first.model.named_buffers()}
        assert tuple(first.bundle.metadata.info['node_ids']) == (3,71,108,400)
        assert (first.model.features,first.model.outputs) == (4,2)
        assert first.bundle.metadata.input_layout['pdformer']['observed_dim'] == 3
        seen = set()
        for loader in (first.bundle.train,first.bundle.val,first.bundle.test):
            windows = loader.dataset.windows
            selected = {int(index) for start in windows.target_starts for index in range(start,start+3)}
            assert not seen & selected; seen.update(selected)
            sample = loader.dataset[-1]
            indices = windows.target_starts[-1]+windows.offsets
            np.testing.assert_array_equal(sample['history_features'][:,1], (indices*60+2)%1440)
            assert 'future_features' not in sample
    finally: first.tracker.close()
    frame.loc[frame['time']>=times[72],['value_0','value_1','value_2']] += 10000
    frame.to_csv(path,index=False)
    config['runtime']['exp_id'] = 'second'
    config['data']['cache'] = False
    second = make_context(config)
    try:
        initialize_static(second)
        for name,value in second.model.named_buffers(): torch.testing.assert_close(value,fitted[name],rtol=0,atol=0)
    finally: second.tracker.close()


def test_raw_zero_distance_edges_remain_visible(tmp_path):
    folder = pdformer_fixture(tmp_path/'raw')
    path = folder/'PatternTiny.rel'; frame = pd.read_csv(path); frame.loc[0,'distance'] = 0.; frame.to_csv(path,index=False)
    config = configuration(tmp_path,epochs=1)
    config['data']['graph']['neighborhood'] = dict(kind='distance',cutoff=1.,weight_column='distance')
    result = run_experiment('train',config=config)
    state = torch.load(result.artifacts['best'],weights_only=True)
    # The 71->3 zero-cost link is visible at query 3, key 71.
    assert not state['geo_mask'][0,1]
