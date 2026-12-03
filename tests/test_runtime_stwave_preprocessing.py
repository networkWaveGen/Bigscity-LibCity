"""Actual wavelet/DTW backends and independent STWave graph references."""
import ast
from decimal import Decimal, localcontext
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import pywt
from scipy.sparse.linalg import eigsh
import torch

from libcity.data.stwave_graph import (distance_affinity, temporal_threshold_graph,
    periodic_profile, fit_temporal_graph, local_neighbors, graph_spectrum)
from libcity.data.wavelet_operators import build_wavelet_operators
from libcity.model.runtime_wavelet import apply_time_operator


def direct_wavelet(values, wave, level):
    # Call the real backend on the original B,F,N,T layout, not our operators.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        coefficients = pywt.wavedec(values.transpose(0, 3, 2, 1), wave, level=level,
                                   mode='symmetric', axis=-1)
        low = pywt.waverec([coefficients[0]]+[None]*level, wave, mode='symmetric', axis=-1)
        high = pywt.waverec([None]+coefficients[1:], wave, mode='symmetric', axis=-1)
    return tuple(part[..., :values.shape[1]].transpose(0, 3, 2, 1) for part in (low, high))


@pytest.mark.parametrize('wave,steps,level', [('coif1', 12, 1), ('coif1', 7, 1),
    ('coif1', 1, 1), ('coif1', 2, 2), ('haar', 8, 2), ('haar', 3, 1),
    ('db2', 13, 2), ('bior2.2', 9, 1), ('sym3', 12, 1), ('dmey', 10, 1)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_prepared_operators_match_real_backend_for_even_odd_short_and_multilevel_windows(wave, steps, level, dtype):
    prepared = build_wavelet_operators(steps, wave, level)
    source = np.random.default_rng(11).normal(size=(2, steps, 3, 2))
    inputs = torch.tensor(source, dtype=dtype, requires_grad=True)
    expected = direct_wavelet(inputs.detach().numpy(), wave, level)
    predictions = [apply_time_operator(inputs, torch.from_numpy(prepared[name])) for name in ('low', 'high')]
    tolerance = 2e-6 if dtype == torch.float32 else 2e-11
    for actual, reference in zip(predictions, expected):
        np.testing.assert_allclose(actual.detach().numpy(), reference, rtol=tolerance, atol=tolerance)
    sum(part.square().sum() for part in predictions).backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    report = prepared['diagnostics']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        coefficients = pywt.wavedec(np.zeros(steps), wave, level=level)
        low = pywt.waverec([coefficients[0]]+[None]*level, wave)
        high = pywt.waverec([None]+coefficients[1:], wave)
    assert report['steps'] == steps
    for name, reconstructed in (('low', low), ('high', high)):
        assert report[name+'_reconstructed_steps'] == len(reconstructed)
        assert report[name+'_cropped_steps'] == len(reconstructed)-steps
    assert report['backend_module_version'] == report['backend_distribution_version'] == pywt.__version__
    assert report['boundary_dominated'] == (level > pywt.dwt_max_level(steps, pywt.Wavelet(wave).dec_len))
    # dmey has approximate finite filters; do not silently force high=I-low.
    if wave == 'dmey': assert report['reconstruction_error'] > 1e-4


def test_wavelet_input_gradient_matches_actual_backend_finite_differences():
    steps = 7
    source = np.random.default_rng(19).normal(size=(1, steps, 1, 1))
    coefficients = np.random.default_rng(21).normal(size=(2, 1, steps, 1, 1))
    prepared = build_wavelet_operators(steps)
    inputs = torch.tensor(source, requires_grad=True)
    loss = sum((apply_time_operator(inputs, torch.from_numpy(prepared[name]))*torch.from_numpy(weight)).sum()
               for name, weight in zip(('low', 'high'), coefficients))
    loss.backward()
    reference = np.zeros_like(source)
    epsilon = 1e-6
    for index in range(steps):
        left, right = source.copy(), source.copy()
        left[0, index, 0, 0] -= epsilon
        right[0, index, 0, 0] += epsilon
        objective = lambda values: sum((part*weight).sum() for part, weight in zip(direct_wavelet(values, 'coif1', 1), coefficients))
        reference[0, index, 0, 0] = (objective(right)-objective(left))/(2*epsilon)
    np.testing.assert_allclose(inputs.grad.numpy(), reference, rtol=2e-8, atol=2e-8)


@pytest.mark.parametrize('wave,steps,level', [('coif1', 13, 1), ('haar', 16, 2), ('db2', 25, 2)])
def test_missing_value_dependencies_match_actual_backend_without_dense_nan_poisoning(wave, steps, level):
    source = np.random.default_rng(3).normal(size=(2, steps, 2, 2))
    source[0, steps//2, 0, 0] = np.nan
    source[1, 0, 1, 1] = np.nan
    source[:, :, 0, 1] = 0.
    prepared = build_wavelet_operators(steps, wave, level)
    for name, reference in zip(('low', 'high'), direct_wavelet(source, wave, level)):
        actual = apply_time_operator(torch.from_numpy(source), torch.from_numpy(prepared[name]),
                                    torch.from_numpy(prepared[name+'_dependency'])).numpy()
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(reference))
        np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=2e-12, equal_nan=True)
        assert np.isfinite(actual[:, :, 1, 0]).all() and np.count_nonzero(actual[:, :, 0, 1]) == 0


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_wavelet_matmul_promotes_amp_work_to_float32(dtype):
    prepared = build_wavelet_operators(7)
    inputs = torch.arange(14, dtype=dtype).reshape(1, 7, 2, 1).requires_grad_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = apply_time_operator(inputs, torch.from_numpy(prepared['low']))
    expected = direct_wavelet(inputs.detach().float().numpy(), 'coif1', 1)[0]
    assert actual.dtype == torch.float32
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=2e-6, atol=2e-6)
    actual.sum().backward()
    assert torch.isfinite(inputs.grad).all()


def original_nested(method, name, **namespace):
    path = Path(__file__).resolve().parents[1]/'libcity/data/dataset/dataset_subclass/stwave_dataset.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'STWaveDataset')
    parent = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method)
    function = next(node for node in parent.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace.update(np=np)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('scale', [1., 1e-200, 1e200])
def test_distance_kernel_matches_uncentered_decimal_formula_at_extreme_scales(scale):
    distance = np.array([[np.inf, 1., 4.], [2., np.inf, 7.], [3., 5., np.inf]])*scale
    before = distance.copy()
    actual, report = distance_affinity(distance, threshold=.03)
    expected = np.zeros_like(distance)
    with localcontext() as context:
        context.prec = 60
        values = [Decimal.from_float(value) for value in distance[np.isfinite(distance)]]
        mean = sum(values)/len(values)
        variance = sum((value-mean)**2 for value in values)/len(values)
        for index in zip(*np.where(np.isfinite(distance))):
            value = Decimal.from_float(float(distance[index]))
            expected[index] = float((-value**2/variance).exp())
    expected[expected < .03] = 0.
    np.testing.assert_allclose(actual, expected, rtol=4e-14, atol=1e-15)
    np.testing.assert_array_equal(distance, before)
    assert report['observed_pairs'] == 6 and report['kernel'].startswith('uncentered')


def test_distance_kernel_matches_original_moderate_float32_and_keeps_threshold_ties():
    frame = pd.DataFrame([['0', '1', 1.], ['1', '2', 2.], ['2', '0', 4.], ['0', '2', 3.]])
    original = original_nested('_load_rel', 'get_adjacency_matrix', sensor_ids=['0', '1', '2'])
    expected = original(frame, {str(i): i for i in range(3)}, normalized_k=.1)
    distance = np.full((3, 3), np.inf)
    for left, right, cost in frame.values: distance[int(left), int(right)] = cost
    actual, _ = distance_affinity(distance, .1)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-8)
    unfiltered, _ = distance_affinity(distance)
    threshold = float(unfiltered[0, 1])
    assert distance_affinity(distance, threshold)[0][0, 1] == threshold


@pytest.mark.parametrize('distance,expected', [
    (np.array([[np.inf, 3.], [3., np.inf]]), np.zeros((2, 2))),
    (np.array([[np.inf, 0.], [0., np.inf]]), np.array([[0., 1.], [1., 0.]])),
    (np.full((2, 2), np.inf), np.zeros((2, 2)))])
def test_constant_and_absent_distances_have_explicit_finite_limits(distance, expected):
    actual, _ = distance_affinity(distance)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('nodes', [1, 2, 4, 7])
def test_temporal_threshold_preserves_flat_order_statistic_diagonal_and_ties(nodes):
    values = np.random.default_rng(9).integers(0, 4, size=(nodes, nodes)).astype(float)
    distance = np.maximum(values, values.T)
    np.fill_diagonal(distance, 0.)
    actual, report = temporal_threshold_graph(distance)
    rank = min(int(nodes*np.log2(nodes)), nodes*nodes-1)
    threshold = np.sort(distance.ravel())[rank]
    np.testing.assert_array_equal(actual, distance <= threshold)
    assert report['rank'] == rank and report['edges'] == np.count_nonzero(actual)
    np.testing.assert_array_equal(temporal_threshold_graph(np.zeros((nodes, nodes)))[0], np.ones((nodes, nodes)))


def hourly_clock(steps, start='2024-01-01T11:02'):
    return np.datetime64(start)+np.arange(steps)*np.timedelta64(1, 'h')


def test_period_profile_uses_complete_physical_training_days_and_finite_phase_counts():
    times = hourly_clock(96)
    values = np.arange(96*3, dtype=float).reshape(96, 3)
    values[13+5, 0] = np.nan
    selected = values[13:61].reshape(2, 24, 3)
    expected = np.nanmean(selected, axis=0).T
    profile, counts, report = periodic_profile(values, times, 72, 3600)
    np.testing.assert_array_equal(profile, expected)
    np.testing.assert_array_equal(counts, np.isfinite(selected).sum(axis=0).T)
    assert report['complete_periods'] == 2 and report['discarded_partial_or_missing_observations'] == 24
    values[72:] = np.inf
    times[72:] = np.datetime64('NaT')
    np.testing.assert_array_equal(periodic_profile(values, times, 72, 3600)[0], expected)


def test_large_profile_mean_avoids_overflow_and_rejects_unobserved_phases():
    times = hourly_clock(48, '2024-01-01T00:00')
    values = np.full((48, 2), 1e308)
    profile, counts, _ = periodic_profile(values, times, 48, 3600)
    np.testing.assert_array_equal(profile, np.full((2, 24), 1e308))
    assert np.all(counts == 2)
    values[[1, 25], 0] = np.nan
    with pytest.raises(ValueError, match='without finite'): periodic_profile(values, times, 48, 3600)
    with pytest.raises(ValueError, match='complete physical'): periodic_profile(values, times, 12, 3600)


def test_real_fastdtw_graph_matches_original_complete_five_minute_days():
    from fastdtw import fastdtw
    values = np.random.default_rng(15).normal(size=(864, 4))
    times = np.datetime64('2024-01-01T00:00')+np.arange(864)*np.timedelta64(5, 'm')
    end = 576
    original = original_nested('loadGraph', 'construct_tem_adj', fastdtw=fastdtw)
    expected = original(values[:end], 4)
    actual = fit_temporal_graph(values, times, end, 300)
    np.testing.assert_array_equal(actual['graph'], expected)
    profiles = values[:end].reshape(2, 288, 4).mean(axis=0).T
    reference = np.array([[fastdtw(a, b, radius=6)[0] for b in profiles] for a in profiles])
    np.testing.assert_array_equal(actual['distance'], reference)
    assert actual['diagnostics']['complete_periods'] == 2
    values[end:] += 1e5
    np.testing.assert_array_equal(fit_temporal_graph(values, times, end, 300)['distance'], reference)


def test_directed_neighbors_match_independent_floyd_warshall_with_stable_ties_and_self_padding():
    graph = np.array([[1., .8, 0., .3, 0.], [0., 1., .1, 0., 0.],
                      [.2, 0., 1., 0., 0.], [0., .4, 0., 1., 0.], [0., 0., 0., 0., 1.]])
    before = graph.copy()
    distance = np.where(graph > 0, graph, np.inf)
    np.fill_diagonal(distance, 0.)
    for via in range(5): distance = np.minimum(distance, distance[:, via, None]+distance[None, via, :])
    np.fill_diagonal(distance, np.inf)
    expected = []
    for node in range(5):
        chosen = sorted((j for j in range(5) if np.isfinite(distance[node, j])), key=lambda j: (distance[node, j], j))[:2]
        expected.append(chosen+[node]*(2-len(chosen)))
    actual, report = local_neighbors(graph)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(graph, before)
    assert report['self_padding'] == 2 and report['cost'] == 'original_affinity_as_path_cost'
    tied = np.ones((4, 4))
    np.testing.assert_array_equal(local_neighbors(tied)[0], [[1, 2], [0, 2], [0, 1], [0, 1]])
    assert local_neighbors(np.ones((1, 1)))[0].shape == (1, 0)


def test_largest_spectral_subspace_matches_independent_scipy_reference():
    random = np.random.default_rng(27)
    graph = random.uniform(.1, 2., size=(9, 9))
    graph = (graph+graph.T)/2+np.eye(9)
    actual = graph_spectrum(graph, 3)
    degree = graph.sum(axis=0)
    laplacian = np.eye(9)-graph/np.sqrt(degree[:, None]*degree[None, :])
    values, vectors = eigsh(laplacian, k=3, which='LM', v0=np.arange(1., 10.))
    np.testing.assert_allclose(actual['eigenvalues'], values, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(actual['eigenvectors']@actual['eigenvectors'].T,
                               vectors@vectors.T, rtol=2e-13, atol=2e-13)
    assert actual['diagnostics']['max_eigen_residual'] < 1e-13
    assert actual['diagnostics']['max_orthogonality_error'] < 1e-13


@pytest.mark.parametrize('nodes', [1, 2, 4])
@pytest.mark.parametrize('loops', [False, True])
def test_small_edgeless_or_self_only_graphs_have_finite_canonical_modes_and_padding(nodes, loops):
    result = graph_spectrum(np.eye(nodes) if loops else np.zeros((nodes, nodes)), 128)
    np.testing.assert_array_equal(result['eigenvalues'], np.zeros(128))
    np.testing.assert_array_equal(result['eigenvectors'], np.pad(np.eye(nodes), ((0, 0), (0, 128-nodes))))
    assert result['diagnostics']['effective_modes'] == nodes
    assert result['diagnostics']['padded_modes'] == 128-nodes


def test_repeated_eigenspaces_are_canonical_even_when_width_cuts_a_cluster(monkeypatch):
    graph = np.eye(6)
    for node in range(6): graph[node, (node+1) % 6] = graph[(node+1) % 6, node] = 1.
    expected = graph_spectrum(graph, 2)
    original = np.linalg.eigh
    def rotated(values):
        eigenvalues, vectors = original(values)
        rotation = np.array([[.6, -.8], [.8, .6]])
        vectors[:, 1:3] = vectors[:, 1:3]@rotation
        vectors[:, 3:5] = vectors[:, 3:5]@rotation
        return eigenvalues, vectors
    monkeypatch.setattr(np.linalg, 'eigh', rotated)
    actual = graph_spectrum(graph, 2)
    np.testing.assert_allclose(actual['eigenvectors'], expected['eigenvectors'], rtol=2e-13, atol=2e-13)
    np.testing.assert_array_equal(actual['eigenvalues'], expected['eigenvalues'])


def test_cold_tensor_graph_and_exact_dtw_paths_need_no_wavelet_or_fastdtw_import():
    script = '''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('pywt','fastdtw'): raise ImportError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import numpy as np
import torch
from libcity.data.stwave_graph import fit_temporal_graph,local_neighbors,graph_spectrum
from libcity.data.wavelet_operators import build_wavelet_operators
from libcity.model.runtime_wavelet import apply_time_operator
x=torch.arange(4.).reshape(1,4,1,1).requires_grad_()
apply_time_operator(x,torch.eye(4)).sum().backward()
assert torch.equal(x.grad,torch.ones_like(x))
clock=np.datetime64('2024-01-01')+np.arange(48)*np.timedelta64(1,'h')
result=fit_temporal_graph(np.arange(96).reshape(48,2),clock,48,3600,backend='exact')
assert result['distance'].shape==(2,2) and result['diagnostics']['backend'].startswith('exact_numpy')
assert local_neighbors(np.eye(1))[0].shape==(1,0)
assert graph_spectrum(np.eye(1),4)['eigenvectors'].shape==(1,4)
try: build_wavelet_operators(4)
except ImportError as error: assert 'libcity[wavelet]' in str(error)
else: raise AssertionError('Uncached wavelet fitting needs the actual backend')
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
