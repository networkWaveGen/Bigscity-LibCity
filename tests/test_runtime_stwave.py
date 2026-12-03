"""Full original STWave, explicit graph inputs and dual-objective lifecycle."""
import ast
from copy import deepcopy
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pywt
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.data.stwave_graph import graph_spectrum, local_neighbors
from libcity.data.wavelet_operators import build_wavelet_operators
from libcity.executor.stwave_train import initialize_static, train
from libcity.executor.stwave_loss import STWaveLoss, ObjectiveGroups, training_step, evaluate
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model.traffic_flow_prediction.runtime_stwave import STWave, causal_attention, SparseSpatialAttention
from libcity.testing.fixtures import stmgat_fixture
from libcity.utils.normalization import StandardScaler
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context
from test_runtime_stwave_preprocessing import direct_wavelet

pytestmark = pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL = dict(heads=2, dims=4, layers=2, samples=1., wave='coif1', level=1)


def metadata(nodes=6, features=2, outputs=2, slots=288):
    graph = np.zeros((nodes, nodes))
    for node in range(nodes-1):
        graph[node, (node+1) % max(1, nodes-1)] = .1+node/7
    graph += np.eye(nodes)
    calendar = dict(kind='calendar_positions', columns=['weekday', 'time_slot'], steps_per_day=slots,
                    time_basis='UTC', weekday_origin='Monday')
    return DatasetMetadata('WaveTiny', nodes, features, outputs, adjacency=graph,
        input_layout=dict(kind='window', history_features=calendar, future_features=calendar))


def ready(model, meta):
    spatial = graph_spectrum(meta.adjacency, model.width)
    temporal = graph_spectrum(np.ones((meta.num_nodes, meta.num_nodes)), model.width)
    model.bind_static(dict(spatial_values=spatial['eigenvalues'], spatial_vectors=spatial['eigenvectors'],
        temporal_values=temporal['eigenvalues'], temporal_vectors=temporal['eigenvectors'],
        neighbors=local_neighbors(meta.adjacency)[0]),
        build_wavelet_operators(model.steps, model.wave, model.level),
        build_wavelet_operators(model.horizon, model.wave, model.level))
    return model


def inputs(model, *, batch=2, dtype=torch.float64):
    source = torch.randn(batch, model.steps, model.nodes, model.features, dtype=dtype, requires_grad=True)
    positions = torch.arange(model.steps+model.horizon)
    calendar = torch.stack(((positions//288) % 7, positions % model.te_emb.slots), -1)[None].expand(batch, -1, -1)
    return dict(X=source, history_features=calendar[:, :model.steps].clone(), future_features=calendar[:, model.steps:].clone())


def original_module():
    path = Path(__file__).resolve().parents[1]/'libcity/model/traffic_flow_prediction/STWave.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    namespace = dict(math=math, getLogger=logging.getLogger, pywt=pywt, torch=torch, np=np, nn=nn, F=F,
                     AbstractTrafficStateModel=AbstractTrafficStateModel)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('case', ['default', 'small', 'three_layers', 'odd_multilevel'])
def test_complete_original_network_both_outputs_and_all_active_gradients(case):
    params = {} if case == 'default' else dict(SMALL)
    steps, horizon = (7, 5) if case == 'odd_multilevel' else (12, 3)
    if case == 'odd_multilevel': params.update(wave='haar', level=2)
    if case == 'three_layers': params.update(layers=3, heads=3, dims=3, samples=2.)
    meta = metadata()
    native = ready(STWave(meta, steps, horizon, **params).double(), meta).eval()
    generator = torch.Generator().manual_seed(117)
    with torch.no_grad():
        for name, value in native.named_parameters():
            value.copy_(torch.randn(value.shape, generator=generator, dtype=value.dtype)*.12)
            if name.endswith('.ln.weight'): value.add_(1.)
    old = original_module()['STWave'](dict(heads=params.get('heads', 8), dims=params.get('dims', 16),
        layers=params.get('layers', 2), samples=params.get('samples', 1.), input_window=steps,
        output_window=horizon, time_intervals=300), dict(output_dim=2, feature_dim=2,
        localadj=native.local_neighbors[:, 1:].numpy(),
        spawave=(np.zeros(native.width), native.spatial_vectors.numpy()),
        temwave=(np.zeros(native.width), native.temporal_vectors.numpy()))).double().eval()
    copied = {}
    for name, value in native.state_dict().items():
        if name.startswith(('dual_enc.', 'adp_f.', 'pre_l.', 'pre_h.', 'start_emb_', 'end_emb', 'te_emb.')):
            if name.endswith(('ranking_weight', 'ranking_bias')):
                name = name.replace('ranking_weight', 'proj.weight').replace('ranking_bias', 'proj.bias')
            copied[name] = value
            if '.temporal_conv.conv.' in name:
                copied[name.replace('.temporal_conv.conv.', '.temporal_conv.tcn.0.0.')] = value
    result = old.load_state_dict(copied, strict=False)
    assert set(result.missing_keys) == {'pre.weight', 'pre.bias'} and not result.unexpected_keys
    for encoder in old.dual_enc:
        encoder.spa_eigvec = native.spatial_vectors
        encoder.tem_eigvec = native.temporal_vectors
    # The old calendar allocates float32 one-hots unconditionally; cast their
    # exact 0/1 values at the first Linear to permit a float64 formula reference.
    old.te_emb.ff_te.register_forward_pre_hook(lambda module, args: (args[0].to(module.linear[0].weight.dtype),))
    batch = inputs(native)
    before = {name: value.detach().clone() for name, value in batch.items()}
    low, high = [torch.tensor(value, requires_grad=True) for value in direct_wavelet(
        batch['X'].detach().numpy(), native.wave, native.level)]
    actual = native.forward_with_aux(batch)
    expected = old(low, high, torch.cat((batch['history_features'], batch['future_features']), 1))
    for output, reference in zip(actual, expected):
        assert output.abs().max() > .01
        torch.testing.assert_close(output, reference, rtol=5e-9, atol=5e-10)
    weights = [torch.randn(value.shape, generator=generator, dtype=value.dtype) for value in actual]
    sum((value*weight).sum() for value, weight in zip(actual, weights)).backward()
    sum((value*weight).sum() for value, weight in zip(expected, weights)).backward()
    # Compose the old neural input gradients with an independently evaluated
    # actual PyWavelets Jacobian, without reusing the prepared model matrices.
    basis = np.eye(steps).reshape(steps, steps, 1, 1)
    jacobians = [part[:, :, 0, 0].T for part in direct_wavelet(basis, native.wave, native.level)]
    reference_gradient = sum(np.einsum('st,bsnf->btnf', matrix, value.grad.numpy())
                             for matrix, value in zip(jacobians, (low, high)))
    np.testing.assert_allclose(batch['X'].grad.numpy(), reference_gradient, rtol=2e-7, atol=3e-8)
    original_parameters = dict(old.named_parameters())
    for name, parameter in native.named_parameters():
        reference = original_parameters[name]
        assert parameter.grad is not None and reference.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=3e-7, atol=3e-8, msg=name)
    unused = {name for name, value in old.named_parameters() if value.grad is None}
    assert unused == {'pre.weight', 'pre.bias'} | {name for name in original_parameters if '.proj.' in name}
    for name, value in batch.items(): torch.testing.assert_close(value.detach(), before[name], rtol=0, atol=0)
    assert not any('ranking_' in name or name.startswith('pre.') for name, _ in native.named_parameters())


@pytest.mark.parametrize('nodes,steps,horizon,features,outputs', [(1, 1, 1, 3, 2), (2, 3, 5, 2, 1), (4, 7, 2, 3, 2)])
def test_tiny_odd_multivariable_windows_are_label_free_finite_and_batch_independent(nodes, steps, horizon, features, outputs):
    meta = metadata(nodes, features, outputs, slots=24)
    model = ready(STWave(meta, steps, horizon, **SMALL).double(), meta).eval()
    batch = inputs(model)
    actual = model(batch)
    assert actual.shape == (2, horizon, nodes, outputs) and torch.isfinite(actual).all()
    single = model({name: value[:1] for name, value in batch.items()})
    torch.testing.assert_close(single, actual[:1], rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(model({**batch, 'y': torch.full_like(actual, float('nan'))}), actual, rtol=0, atol=0)
    actual.square().mean().backward()
    assert torch.isfinite(batch['X'].grad).all()


def configuration(root, name='run', **training):
    return dict(data=dict(dataset='WaveTiny', data_dir=str(root/'raw'), cache_dir=str(root/'cache'),
        cache=True, input_window=7, output_window=3, scaler={'name': 'standard'}, pad_training=False),
        model=dict(name='STWave', params=SMALL),
        training={'epochs': 3, 'batch_size': 7, 'shuffle': True, 'accumulation_steps': 2, **training},
        evaluation=dict(batch_size=5, save_predictions=True),
        runtime=dict(device='cpu', seed=17, num_threads=1, output_dir=str(root/'runs'), exp_id=name))


def test_actual_data_static_fitting_and_two_objective_short_training(tmp_path):
    stmgat_fixture(tmp_path/'raw', 'WaveTiny', steps=120)
    context = make_context(configuration(tmp_path))
    original_loader = context.bundle.train
    try:
        report = initialize_static(context)
        assert report['fitting_performed'] and report['temporal']['complete_periods'] == 3
        assert context.model.static_ready.item() and context.bundle.metadata.num_nodes == 4
        score = train(context, until_epoch=2)
        assert math.isfinite(score) and context.state.epoch == 2
        assert context.bundle.train is original_loader and context.state.optimizer_steps > 0
        assert (context.directory/'checkpoints/best.pt').is_file() and (context.directory/'checkpoints/last.pt').is_file()
    finally:
        context.tracker.close()


def combined(batches):
    return {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]}


def objective_fixture():
    meta = metadata(nodes=3, features=2, outputs=2, slots=24)
    model = ready(STWave(meta, 5, 4, **{**SMALL, 'wave': 'haar'}).double(), meta).eval()
    scaler = StandardScaler(4., 2.)
    loss = STWaveLoss(SimpleNamespace(scaler=scaler, metadata=meta), dict(name='masked_mae', mask_value=0.))
    loss.bind(model)
    batch = {name: value.detach() for name, value in inputs(model, batch=5).items()}
    target = torch.arange(5*4*3*2, dtype=torch.float64).reshape(5, 4, 3, 2) % 9-3
    target[0, 0, 0, 0] = float('nan')
    target[1, :, 1, 1] = 0.
    target[2, :, 0, 1] = torch.tensor([-1., 1., 2., 0.])
    target[3, :, 2, 0] = float('nan')
    batch.update(y_raw=target, y=scaler.transform(target))
    micro = [{name: value[selection] for name, value in batch.items()} for selection in (slice(0, 2), slice(2, 3), slice(3, 5))]
    return model, loss, micro


def independent_objective(model, loss, batch):
    main, auxiliary = model.forward_with_aux({name: batch[name] for name in ('X', 'history_features', 'future_features')})
    raw = batch['y_raw']
    low = torch.from_numpy(direct_wavelet(raw.numpy(), 'haar', 1)[0])
    terms, counts = [], []
    for prediction, target in ((loss.scaler.inverse_transform(main), raw), (loss.scaler.inverse_transform(auxiliary), low)):
        valid = torch.isfinite(target) & (target != 0.)
        counts.append(int(valid.sum()))
        terms.append((prediction[valid]-target[valid]).abs().mean() if valid.any() else prediction[valid].sum())
    return sum(terms), counts


def test_accumulation_matches_independent_two_denominator_large_batches_and_short_tail():
    model, loss, batches = objective_fixture()
    grouped = list(ObjectiveGroups(batches, loss, 2))
    assert loss.groups_seen == 2
    assert not any(batch['_stwave_low_target'].requires_grad for batch in grouped)
    assert grouped[0]['_stwave_denominators'].tolist() == grouped[1]['_stwave_denominators'].tolist()
    assert grouped[0]['_stwave_denominators'].tolist()[0] != grouped[0]['_stwave_denominators'].tolist()[1]
    for indices in ((0, 1), (2,)):
        actual, reference = deepcopy(model), deepcopy(model)
        total = 0.
        for index in indices:
            result = training_step(loss)(actual, grouped[index], None)
            assert result.weight == 1
            result.loss.backward()
            total += result.loss.item()
        expected, counts = independent_objective(reference, loss, combined([batches[index] for index in indices]))
        assert counts == grouped[indices[0]]['_stwave_denominators'].tolist()
        assert total == pytest.approx(expected.item(), rel=2e-12, abs=2e-12)
        expected.backward()
        for (name, parameter), (other, value) in zip(actual.named_parameters(), reference.named_parameters(), strict=True):
            assert name == other and parameter.grad is not None and value.grad is not None
            torch.testing.assert_close(parameter.grad, value.grad, rtol=1e-9, atol=2e-10, msg=name)


def test_evaluation_pools_each_objective_and_exports_only_main_predictions(tmp_path):
    model, loss, batches = objective_fixture()
    evaluation = dict(metrics=['MAE', 'RMSE'], mask_value=0., mode='single', save_predictions=True)
    result = evaluate(model, batches, device='cpu', loss_fn=loss, evaluation=evaluation, directory=tmp_path, prefix='test_')
    expected, _ = independent_objective(model, loss, combined(batches))
    assert result.metrics['test_loss'] == pytest.approx(expected.item(), rel=2e-12)
    assert result.metrics['test_loss'] == result.metrics['test_main_loss']+result.metrics['test_low_frequency_loss']
    archive = np.load(result.artifacts['predictions'])
    assert archive['prediction'].shape == archive['truth'].shape == (5, 4, 3, 2)
    valid = np.isfinite(archive['truth']) & (archive['truth'] != 0.)
    assert result.metrics['test_main_loss'] == pytest.approx(np.abs(archive['prediction'][valid]-archive['truth'][valid]).mean())
    for step in range(4):
        error = archive['prediction'][:, step][valid[:, step]]-archive['truth'][:, step][valid[:, step]]
        assert result.metrics[f'test_MAE@{step+1}'] == pytest.approx(np.abs(error).mean())
        assert result.metrics[f'test_RMSE@{step+1}'] == pytest.approx(np.square(error).mean()**.5)
    archive.close()
    without = evaluate(model, batches, device='cpu', loss_fn=loss, evaluation={**evaluation, 'save_predictions': False}, directory=tmp_path)
    assert 'predictions' not in without.artifacts and not (tmp_path/'predictions.npz').exists()
    assert not list(tmp_path.glob('checkpoints/*')) and not (tmp_path/'metrics.jsonl').exists()


def test_all_missing_training_groups_skip_actual_adam_and_step_schedule_updates(tmp_path):
    stmgat_fixture(tmp_path/'raw', 'WaveTiny', steps=120)
    context = make_context(configuration(tmp_path, scheduler=dict(name='step', interval='step', step_size=1, gamma=.7)))
    try:
        initialize_static(context)
        context.bundle.train.dataset.windows.targets[:] = 0.
        before = deepcopy(context.model.state_dict())
        train(context, until_epoch=1)
        assert context.state.optimizer_steps == 0 and not context.optimizer.state
        assert context.state.batches_seen == len(context.bundle.train)
        assert context.optimizer.param_groups[0]['lr'] == .001
        for name, value in context.model.state_dict().items(): torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    finally:
        context.tracker.close()


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for one, two in zip(left, right, strict=True): assert_nested_equal(one, two)
    else:
        assert left == right


@pytest.mark.parametrize('before', [False, True])
@pytest.mark.parametrize('steps', [1, 4])
def test_causal_attention_matches_independent_row_formulas_and_gradients(before, steps):
    parts = [torch.randn(2, 3, steps, 3, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    reference = [value.detach().clone().requires_grad_() for value in parts]
    mask = torch.ones(steps, steps, dtype=torch.bool).tril()
    actual = causal_attention(*parts, mask, mask_before_scale=before)
    rows = []
    for batch in range(2):
        nodes = []
        for node in range(3):
            times = []
            for time in range(steps):
                scores = torch.stack([(reference[0][batch, node, time]*reference[1][batch, node, key]).sum()
                                      for key in range(steps)])
                scores = torch.stack([value/math.sqrt(3) if key <= time else
                    value*0+(-32767./math.sqrt(3) if before else -32767.) for key, value in enumerate(scores)])
                times.append((scores.softmax(0)[:, None]*reference[2][batch, node]).sum(0))
            nodes.append(torch.stack(times))
        rows.append(torch.stack(nodes))
    expected = torch.stack(rows)
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)
    weight = torch.randn_like(actual)
    (actual*weight).sum().backward()
    (expected*weight).sum().backward()
    for one, two in zip(parts, reference): torch.testing.assert_close(one.grad, two.grad, rtol=2e-12, atol=2e-12)


def sparse_reference(layer, source, embedding, neighbors):
    values = source+embedding
    projected = [module(values).reshape(*values.shape[:-1], layer.heads, -1) for module in (layer.qfc, layer.kfc, layer.vfc)]
    batches = []
    for batch in range(len(source)):
        times = []
        for time in range(source.shape[1]):
            heads = []
            for head in range(layer.heads):
                query, key, value = [part[batch, time, :, head] for part in projected]
                local = torch.stack([torch.stack([(query[node]*key[other]).sum() for other in neighbors[node]]) for node in range(len(query))])
                ranking = local@layer.ranking_weight[0]+layer.ranking_bias[0]
                count = max(1, min(len(query), int(layer.samples*math.log2(len(query)))))
                selected = ranking.topk(count, sorted=False).indices
                attention = torch.stack([torch.stack([(query[index]*other).sum()/math.sqrt(query.shape[-1]) for other in key]).softmax(0) for index in selected])
                pooled = torch.stack([(weights[:, None]*value).sum(0) for weights in attention])
                heads.append(torch.stack([pooled[attention[:, node].argmax()] for node in range(len(query))]))
            times.append(torch.cat(heads, -1))
        batches.append(torch.stack(times))
    return layer.ff(layer.ln(layer.ofc(torch.stack(batches))))


@pytest.mark.parametrize('nodes,steps,samples', [(1, 1, 1.), (2, 1, 100.), (5, 3, .01), (5, 3, 1.)])
def test_sparse_query_selection_and_copy_match_independent_loops_at_tiny_and_clamped_sizes(nodes, steps, samples):
    neighbors = torch.tensor([[node, (node+1) % nodes] for node in range(nodes)])
    layer = SparseSpatialAttention(2, 3, samples, 2).double()
    reference = deepcopy(layer)
    source = torch.randn(1, steps, nodes, 6, dtype=torch.float64, requires_grad=True)
    embedding = torch.randn(nodes, 6, dtype=torch.float64, requires_grad=True)
    other_source = source.detach().clone().requires_grad_()
    other_embedding = embedding.detach().clone().requires_grad_()
    actual = layer(source, embedding, neighbors)
    expected = sparse_reference(reference, other_source, other_embedding, neighbors)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    weight = torch.randn_like(actual)
    (actual*weight).sum().backward()
    (expected*weight).sum().backward()
    torch.testing.assert_close(source.grad, other_source.grad, rtol=2e-11, atol=2e-11)
    torch.testing.assert_close(embedding.grad, other_embedding.grad, rtol=2e-11, atol=2e-11)
    for (name, one), (_, two) in zip(layer.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(one.grad, two.grad, rtol=2e-11, atol=2e-11, msg=name)


def test_real_ids_ext_calendar_raw_targets_rng_and_disjoint_target_windows(tmp_path):
    folder = stmgat_fixture(tmp_path/'raw', 'WaveTiny', steps=120)
    frame = pd.read_csv(folder/'WaveTiny.dyna')
    times = sorted(frame['time'].unique())
    pd.DataFrame(dict(ext_id=range(len(times)), time=times, temperature=np.arange(len(times))*.1)).to_csv(folder/'WaveTiny.ext', index=False)
    config = configuration(tmp_path)
    config['data']['features'] = dict(load_external=True)
    context = make_context(config)
    try:
        before = rng_state()
        initialize_static(context)
        assert_nested_equal(before, rng_state())
        meta = context.bundle.metadata
        assert tuple(meta.info['node_ids']) == (3, 71, 108, 400)
        assert (meta.feature_dim, meta.output_dim, context.model.te_emb.slots) == (4, 2, 24)
        assert meta.adjacency.shape == (4, 4) and meta.adjacency[3, 3] == 1 and np.count_nonzero(meta.adjacency[3]) == 1
        targets = []
        for loader in (context.bundle.train, context.bundle.val, context.bundle.test):
            dataset = loader.dataset
            selected = {value for start in dataset.windows.target_starts for value in range(start, start+3)}
            assert all(not selected & other for other in targets)
            targets.append(selected)
            sample = dataset[-1]
            start = dataset.windows.target_starts[-1]
            np.testing.assert_array_equal(sample['history_features'], dataset.positions[start+dataset.windows.offsets])
            np.testing.assert_array_equal(sample['future_features'], dataset.positions[start:start+3])
        assert context.bundle.train.dataset.windows.targets[6, 0, 0] == 0.
        batch = next(iter(context.bundle.train))
        context.model.eval()
        with torch.no_grad(): assert torch.isfinite(context.model(batch)).all()
    finally:
        context.tracker.close()


def test_zero_auxiliary_targets_and_bounded_group_prefetch_have_explicit_behavior():
    model, loss, batches = objective_fixture()
    target = torch.tensor([-1., 1., -2., 2.], dtype=torch.float64)[None, :, None, None].expand(2, 4, 3, 2).clone()
    batches[0].update(y_raw=target, y=loss.scaler.transform(target))
    class Loader:
        seen = 0
        def __len__(self): return 3
        def __iter__(self):
            for batch in batches:
                self.seen += 1
                yield batch
    loader = Loader()
    grouped = iter(ObjectiveGroups(loader, loss, 2))
    first = next(grouped)
    assert loader.seen == 2 and not first['_stwave_low_target'].any()
    main, auxiliary = model.forward_with_aux(first)
    totals, counts, _, _ = loss.components(main, auxiliary, first)
    assert counts == [target.numel(), 0] and totals[1].item() == 0.
    next(grouped)
    assert loader.seen == 2
    next(grouped)
    assert loader.seen == 3 and loss.groups_seen == 2


def test_uncached_explicit_exact_dtw_training_does_not_import_fastdtw(tmp_path, monkeypatch):
    import builtins
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name.split('.')[0] == 'fastdtw': raise AssertionError('Explicit exact DTW cannot import FastDTW')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', blocked)
    stmgat_fixture(tmp_path/'raw', 'WaveTiny', steps=120)
    config = configuration(tmp_path, epochs=1)
    config['data']['cache'] = False
    config['data']['graph'] = dict(temporal=dict(backend='exact'))
    context = make_context(config)
    try:
        score = train(context)
        assert math.isfinite(score)
        report = context.bundle.split_summary['stwave_preprocessing']
        assert report['temporal']['backend'] == 'exact_numpy_antidiagonal_v1'
        assert not any(value.dtype == torch.float64 for value in context.model.buffers())
    finally:
        context.tracker.close()
