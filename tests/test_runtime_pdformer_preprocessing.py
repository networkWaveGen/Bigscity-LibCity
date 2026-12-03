"""Real PDFormer fitting backends, old candidate ordering and directed masks."""
import ast
from contextlib import contextmanager
from importlib.metadata import version
import json
import logging
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libcity.data.physical_periods import complete_period_profile
from libcity.data.pdformer_preprocessing import (exact_vector_dtw, multivariate_dtw, temporal_distances,
    semantic_mask, geographic_mask, pattern_candidates, fit_patterns)
from libcity.utils.normalization import NoneScaler, StandardScaler


def clock(steps, minutes=60, start='2024-01-01T00:00'):
    return np.datetime64(start)+np.arange(steps)*np.timedelta64(minutes, 'm')


def simple_dtw(left, right):
    matrix = np.full((len(left)+1, len(right)+1), np.inf)
    matrix[0, 0] = 0.
    for i, value in enumerate(left):
        for j, other in enumerate(right):
            matrix[i+1, j+1] = np.abs(value-other).sum()+min(matrix[i, j], matrix[i+1, j], matrix[i, j+1])
    return matrix[-1, -1]


@pytest.mark.parametrize('left,right,features', [(1, 1, 1), (2, 3, 2), (7, 5, 3), (4, 4, 2)])
def test_exact_multivariate_dtw_matches_independent_dynamic_program(left, right, features):
    generator = np.random.default_rng(4)
    a, b = generator.normal(size=(left, features)), generator.normal(size=(right, features))
    assert exact_vector_dtw(a, b) == pytest.approx(simple_dtw(a, b), rel=1e-14)
    assert exact_vector_dtw(a, b) == pytest.approx(exact_vector_dtw(b, a), rel=1e-14)


def test_multivariate_alignment_preserves_features_instead_of_flattening_or_dropping_them():
    profile = np.array([[[0., 0.], [0., 0.]], [[0., 2.], [0., 2.]], [[3., 0.], [3., 0.]]])
    matrix, backend = multivariate_dtw(profile, backend='exact')
    np.testing.assert_array_equal(matrix, [[0., 4., 6.], [4., 0., 10.], [6., 10., 0.]])
    assert backend.startswith('exact_numpy_antidiagonal_multivariate')


def original_dtw_method():
    path = Path(__file__).resolve().parents[1]/'libcity/data/dataset/dataset_subclass/pdformer_dataset.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PDFormerDataset')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_get_dtw')
    from fastdtw import fastdtw
    import os
    namespace = dict(np=np, fastdtw=fastdtw, os=os, tqdm=lambda values: values)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_get_dtw']


def test_real_fastdtw_multivariate_graph_matches_original_on_same_complete_training_days(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'libcity/cache/dataset_cache').mkdir(parents=True)
    values = np.random.default_rng(10).normal(size=(864, 4, 3))
    times, end = clock(864, 5), 576
    source = SimpleNamespace(dataset='Tiny', points_per_hour=12, num_nodes=4, data_files=['Tiny'],
        _load_dyna=lambda name: values[:end], _logger=logging.getLogger('original-pdformer'))
    expected = original_dtw_method()(source)
    actual = temporal_distances(values, times, end, 300)
    np.testing.assert_array_equal(actual['distance'], expected)
    np.testing.assert_array_equal(actual['profile'], values[:end].reshape(2, 288, 4, 3).mean(0).transpose(1, 0, 2))
    assert actual['diagnostics']['complete_periods'] == 2 and actual['diagnostics']['observed_features'] == 3
    values[end:] = np.inf
    times[end:] = np.datetime64('NaT')
    np.testing.assert_array_equal(temporal_distances(values, times, end, 300)['distance'], expected)


def test_multivariate_complete_period_means_are_phasewise_finite_and_ignore_partial_edges():
    times = clock(96, start='2024-01-01T11:02')
    values = np.arange(96*3*2, dtype=float).reshape(96, 3, 2)
    values[18, 0, 1] = np.nan
    selected = values[13:61].reshape(2, 24, 3, 2)
    actual, counts, report = complete_period_profile(values, times, 72, 3600)
    np.testing.assert_array_equal(actual, np.nanmean(selected, axis=0))
    np.testing.assert_array_equal(counts, np.isfinite(selected).sum(axis=0))
    assert report['discarded_partial_or_missing_observations'] == 24 and report['min_phase_observations'] == 1
    values[72:] = np.inf
    times[72:] = np.datetime64('NaT')
    np.testing.assert_array_equal(complete_period_profile(values, times, 72, 3600)[0], actual)


@pytest.mark.parametrize('neighbors', [1, 3, 20])
def test_semantic_mask_preserves_nearest_ranks_and_defines_distance_ties(neighbors):
    distance = np.array([[0., 4., 2., 7.], [4., 0., 3., 1.], [2., 3., 0., 6.], [7., 1., 6., 0.]])
    actual, report = semantic_mask(distance, neighbors)
    expected = np.ones((4, 4), dtype=bool)
    for node in range(4): expected[node, np.argsort(distance[node])[:neighbors]] = False
    np.testing.assert_array_equal(actual, expected)
    assert report['neighbors_per_query'] == min(4, neighbors)
    tied, _ = semantic_mask(np.zeros((4, 4)), neighbors)
    np.testing.assert_array_equal(tied, np.tile(np.arange(4) >= min(4, neighbors), (4, 1)))
    assert not tied.all(1).any()


def test_directed_hop_masks_match_independent_breadth_first_search_and_incoming_transpose():
    graph = np.zeros((5, 5))
    for left, right, value in ((0, 1, 2.), (1, 2, 10.), (2, 0, .1), (2, 3, 4.)): graph[left, right] = value
    before = graph.copy()
    distances = np.full((5, 5), np.inf)
    for origin in range(5):
        distances[origin, origin] = 0.
        queue = [origin]
        for left in queue:
            for right in np.flatnonzero(graph[left] > 0):
                if not np.isfinite(distances[origin, right]):
                    distances[origin, right] = distances[origin, left]+1
                    queue.append(int(right))
    actual = geographic_mask(graph, 3.)
    np.testing.assert_array_equal(actual['distance'], distances)
    np.testing.assert_array_equal(actual['mask'], distances.T >= 3)
    np.testing.assert_array_equal(graph, before)
    assert not actual['mask'][1, 0] and actual['mask'][0, 3]
    assert actual['mask'][4, :4].all() and not actual['mask'][4, 4]
    # Unreachable nodes remain blocked even beyond the old 511 sentinel.
    assert geographic_mask(graph, 1000.)['mask'][4, 0]


def test_raw_distance_masks_keep_zero_cost_edges_and_match_independent_floyd_warshall():
    graph = np.full((4, 4), np.inf)
    for left, right, cost in ((0, 1, 0.), (1, 2, 2.), (2, 0, 4.)): graph[left, right] = cost
    reference = graph.copy()
    np.fill_diagonal(reference, 0.)
    for through in range(4): reference = np.minimum(reference, reference[:, through, None]+reference[None, through, :])
    actual = geographic_mask(graph, 3., kind='distance')
    np.testing.assert_array_equal(actual['distance'], reference)
    np.testing.assert_array_equal(actual['mask'], reference.T >= 3.)
    assert actual['distance'][0, 1] == 0 and not actual['mask'][1, 0]
    assert geographic_mask(np.zeros((1, 1)))['mask'].tolist() == [[False]]


@pytest.mark.parametrize('scaler', [NoneScaler(), StandardScaler(4., 2.)])
def test_candidates_match_original_normalized_training_window_node_order_and_leading_targets(scaler):
    history = np.arange(120*3*4, dtype=float).reshape(120, 3, 4)/7
    before = history.copy()
    times, end, steps, size, outputs, horizon = clock(120), 96, 7, 3, 2, 2
    starts = np.arange(steps, end-horizon+1)
    windows = np.stack([history[start-steps:start].copy() for start in starts])
    windows[..., :outputs] = scaler.transform(windows[..., :outputs])
    expected = windows[:24, :size, :, :outputs].swapaxes(1, 2).reshape(-1, size, outputs)
    actual, report = pattern_candidates(history, times, starts, end, steps, size, outputs, scaler, candidate_days=1, horizon=horizon)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(history, before)
    assert report['selected_windows'] == 24 and report['candidates'] == 72
    history[end:] = np.inf
    times[end:] = np.datetime64('NaT')
    np.testing.assert_array_equal(pattern_candidates(history, times, starts, end, steps, size, outputs, scaler, candidate_days=1, horizon=horizon)[0], expected)


def test_candidate_missing_inputs_are_imputed_before_normalization_without_changing_labels():
    history = np.arange(48*2*3, dtype=float).reshape(48, 2, 3)
    history[1, 0, 0] = np.nan
    before = history.copy()
    scaler = StandardScaler(4., 2.)
    actual, report = pattern_candidates(history, clock(48), np.arange(4, 25), 30, 4, 3, 2, scaler)
    windows = np.stack([history[start-4:start-1, :, :2] for start in range(4, 25)])
    missing = int(np.isnan(windows).sum())
    expected = scaler.transform(np.nan_to_num(windows, nan=0.)).swapaxes(1, 2).reshape(-1, 3, 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(history, before)
    assert report['missing_inputs_imputed_zero'] == missing and missing > 0


def test_candidate_day_limit_uses_physical_anchors_with_gaps():
    times = clock(24)
    times[10:] += np.timedelta64(24, 'h')
    history = np.arange(24, dtype=float).reshape(24, 1, 1)
    starts = np.array([3, 6, 9, 13, 16])
    actual, report = pattern_candidates(history, times, starts, 20, 3, 2, 1, NoneScaler(), candidate_days=1)
    np.testing.assert_array_equal(actual[:, :, 0], [[0., 1.], [3., 4.], [6., 7.]])
    assert report['selected_windows'] == 3


@contextmanager
def real_backend_threads(threads=1):
    import numba
    from threadpoolctl import threadpool_limits
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(threads)
        with threadpool_limits(limits=threads): yield
    finally:
        numba.set_num_threads(original)


@pytest.mark.parametrize('method', ['kshape', 'softdtw'])
@pytest.mark.parametrize('features', [1, 2])
def test_actual_shape_and_softdtw_centers_match_direct_backend_without_mutating_rng_threads_or_inputs(method, features):
    from tslearn.clustering import KShape, TimeSeriesKMeans
    import numba
    candidates = np.random.default_rng(5).normal(size=(12, 3, features))
    before = candidates.copy()
    options = dict(n_clusters=2, max_iter=2, random_state=17, n_init=1, verbose=False)
    estimator = KShape(**options) if method == 'kshape' else TimeSeriesKMeans(**options, metric='softdtw', max_iter_barycenter=2, n_jobs=1)
    with real_backend_threads(): estimator.fit(candidates.copy())
    random.seed(31); np.random.seed(29); torch.manual_seed(23)
    python_state, numpy_state, torch_state, threads = random.getstate(), np.random.get_state(), torch.get_rng_state(), numba.get_num_threads()
    actual = fit_patterns(candidates, method=method, clusters=2, max_iter=2, seed=17, barycenter_max_iter=2)
    np.testing.assert_array_equal(actual['centers'], estimator.cluster_centers_)
    np.testing.assert_array_equal(actual['diagnostics']['cluster_sizes'], np.bincount(estimator.labels_))
    import tslearn
    assert actual['diagnostics']['inertia'] == estimator.inertia_
    assert actual['diagnostics']['backend_version'] == version('tslearn')
    assert actual['diagnostics']['backend_module_version'] == tslearn.__version__
    assert numba.get_num_threads() == threads and random.getstate() == python_state
    assert np.random.get_state()[0] == numpy_state[0]
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)
    np.testing.assert_array_equal(candidates, before)


def test_backend_failure_restores_thread_state_without_substituting_a_different_algorithm(monkeypatch):
    import numba
    from tslearn.clustering import KShape
    original = numba.get_num_threads()
    def failed(self, values): raise RuntimeError('intentional backend failure')
    monkeypatch.setattr(KShape, 'fit', failed)
    with pytest.raises(RuntimeError, match='intentional'):
        fit_patterns(np.ones((3, 3, 1)), clusters=1)
    assert numba.get_num_threads() == original


@pytest.mark.parametrize('steps', [1, 3])
def test_constant_single_cluster_preserves_real_backend_result_and_records_degeneracy(steps):
    from tslearn.clustering import KShape
    values = np.zeros((4, steps, 2))
    with real_backend_threads(): expected = KShape(n_clusters=1, max_iter=2, random_state=0).fit(values)
    result = fit_patterns(values, clusters=1, max_iter=2)
    np.testing.assert_array_equal(result['centers'], expected.cluster_centers_)
    assert result['diagnostics']['constant_candidate_channels'] == 8


def test_unfittable_shape_clusters_raise_instead_of_saving_unoccupied_or_fake_centers():
    with pytest.raises(ValueError, match='nonempty|aligned finite'):
        fit_patterns(np.zeros((4, 3, 1)), clusters=2, max_iter=2)


def test_cold_exact_data_paths_do_not_import_tslearn_fastdtw_or_numba():
    script = '''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('tslearn','fastdtw','numba'): raise ImportError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import numpy as np
from libcity.data.pdformer_preprocessing import temporal_distances,geographic_mask,semantic_mask,pattern_candidates,fit_patterns
from libcity.utils.normalization import NoneScaler
clock=np.datetime64('2024-01-01')+np.arange(48)*np.timedelta64(1,'h')
values=np.arange(48*2*2).reshape(48,2,2)
result=temporal_distances(values,clock,48,3600,backend='exact')
assert result['distance'].shape==(2,2)
assert not semantic_mask(result['distance'],1)[0].all(1).any()
assert geographic_mask(np.zeros((1,1)))['mask'].tolist()==[[False]]
candidates,report=pattern_candidates(values,clock,np.arange(4,20),24,4,3,2,NoneScaler())
assert candidates.shape==(32,3,2)
try:fit_patterns(candidates,clusters=2)
except ImportError as error:assert 'libcity[pdformer]' in str(error)
else:raise AssertionError('Real clustering requires the backend')
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_seeded_real_clustering_is_deterministic_across_cold_processes():
    script = '''import json,numpy as np
from libcity.data.pdformer_preprocessing import fit_patterns
x=np.random.default_rng(5).normal(size=(12,3,2))
print(json.dumps(fit_patterns(x,clusters=2,max_iter=2,seed=17)['centers'].tolist()))
'''
    runs = [subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True) for _ in range(2)]
    assert all(run.returncode == 0 for run in runs), [run.stderr for run in runs]
    assert json.loads(runs[0].stdout) == json.loads(runs[1].stdout)
