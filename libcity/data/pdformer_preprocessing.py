"""Train-only multivariate DTW, original pattern candidates and real tslearn fits."""
from importlib.metadata import version
import math
import warnings

import numpy as np

from libcity.data.physical_periods import complete_period_profile


def exact_vector_dtw(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if (left.ndim != 2 or right.ndim != 2 or not all(left.shape) or not all(right.shape) or
            left.shape[1] != right.shape[1] or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError('PDFormer DTW requires finite [time, matching features] vectors')
    previous_previous = np.full(len(left)+1, np.inf)
    previous_previous[0] = 0.
    previous = np.full_like(previous_previous, np.inf)
    for diagonal in range(len(left)+len(right)-1):
        indices = np.arange(max(0, diagonal-len(right)+1), min(len(left), diagonal+1))
        current = np.full_like(previous, np.inf)
        cost = np.abs(left[indices]-right[diagonal-indices]).sum(axis=-1)
        best = np.minimum(np.minimum(previous[indices], previous[indices+1]), previous_previous[indices])
        current[indices+1] = cost+best
        previous_previous, previous = previous, current
    return float(previous[-1])


def multivariate_dtw(profile, *, backend='fastdtw', radius=6):
    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim != 3 or not all(profile.shape) or not np.isfinite(profile).all():
        raise ValueError('PDFormer profiles must be finite [nodes, period, observed features]')
    if type(radius) is not int or radius < 1:
        raise ValueError('PDFormer DTW radius must be a positive integer')
    if backend == 'fastdtw':
        try:
            from fastdtw import fastdtw
        except ImportError as error:
            raise ImportError('Cold PDFormer FastDTW fitting needs libcity[dtw]; explicit exact DTW needs no backend') from error
        def distance(left, right):
            return float(fastdtw(left, right, radius=radius, dist=1)[0])
        implementation = 'fastdtw '+version('fastdtw')+':'+fastdtw.__module__
    elif backend == 'exact':
        distance = exact_vector_dtw
        implementation = 'exact_numpy_antidiagonal_multivariate_l1_v1'
    else:
        raise ValueError('PDFormer DTW backend must be fastdtw or exact')
    matrix = np.zeros((len(profile), len(profile)), dtype=np.float64)
    for left in range(len(profile)):
        for right in range(left+1, len(profile)):
            matrix[left, right] = matrix[right, left] = distance(profile[left], profile[right])
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError('PDFormer DTW returned non-finite or negative distances')
    return matrix, implementation


def temporal_distances(history, clock, end, interval, *, period_steps=0, backend='fastdtw', radius=6):
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 3:
        raise ValueError('PDFormer temporal fitting needs raw [time, nodes, observed features]')
    mean, counts, report = complete_period_profile(history, clock, end, interval, period_steps)
    profile = mean.transpose(1, 0, 2)
    distances, implementation = multivariate_dtw(profile, backend=backend, radius=radius)
    return dict(distance=distances, profile=profile, counts=counts.transpose(1, 0, 2),
        diagnostics=dict(report, backend=implementation, metric='multivariate_L1', observed_features=history.shape[-1],
                         nodes=history.shape[1], radius=radius))


def semantic_mask(distance, neighbors=5):
    distance = np.asarray(distance, dtype=np.float64)
    if (distance.ndim != 2 or not len(distance) or distance.shape[0] != distance.shape[1] or
            not np.isfinite(distance).all() or np.any(distance < 0) or not np.array_equal(distance, distance.T) or
            np.any(np.diag(distance) != 0)):
        raise ValueError('PDFormer semantic distances must be finite symmetric nonnegative with zero diagonal')
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError('PDFormer semantic neighbors must be a positive integer')
    selected = np.argsort(distance, axis=1, kind='stable')[:, :min(neighbors, len(distance))]
    mask = np.ones(distance.shape, dtype=bool)
    np.put_along_axis(mask, selected, False, axis=1)
    return mask, dict(neighbors_per_query=selected.shape[1], mask_policy='true_is_blocked',
        tie_break='distance_then_node_index', self_policy='participates_in_distance_order')


def geographic_mask(graph, cutoff=5., *, kind='hop'):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    graph = np.asarray(graph, dtype=np.float64)
    if (graph.ndim != 2 or not len(graph) or graph.shape[0] != graph.shape[1] or
            np.isnan(graph).any() or np.any(graph < 0) or kind == 'hop' and not np.isfinite(graph).all()):
        raise ValueError('PDFormer geography needs a nonnegative square graph; distance mode uses infinity for absent edges')
    if kind not in ('hop', 'distance') or type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('PDFormer geography requires hop/distance and a finite positive cutoff')
    if kind == 'hop':
        sparse = csr_matrix(graph > 0)
    else:
        # Sparse explicit zero entries are zero-cost links, not absent edges.
        present = np.isfinite(graph) & ~np.eye(len(graph), dtype=bool)
        rows, columns = np.nonzero(present)
        sparse = csr_matrix((graph[rows, columns], (rows, columns)), shape=graph.shape)
    distances = dijkstra(sparse, directed=True, unweighted=kind == 'hop')
    mask = distances.T >= cutoff
    return dict(mask=mask, distance=distances, diagnostics=dict(kind=kind, cutoff=cutoff,
        direction='source_to_destination_then_transpose_for_incoming_queries', mask_policy='true_is_blocked',
        missing_path_policy='always_blocked', reachable_directed_pairs=int(np.isfinite(distances).sum())))


def pattern_candidates(history, clock, starts, end, input_window, pattern_size, output_dim, scaler, *, candidate_days=14, horizon=1):
    history, clock, starts = np.asarray(history, dtype=np.float64), np.asarray(clock), np.asarray(starts)
    dimensions = (input_window, pattern_size, output_dim, candidate_days, horizon)
    if any(type(value) is not int or value < 1 for value in dimensions) or pattern_size > input_window:
        raise ValueError('PDFormer pattern dimensions/days must be positive, with pattern size <= history length')
    if history.ndim != 3 or not all(history.shape) or output_dim > history.shape[-1] or clock.shape != (len(history),) or clock.dtype.kind != 'M':
        raise ValueError('PDFormer pattern observations/clock/target columns are not aligned')
    if type(end) is not int or not 0 < end <= len(history):
        raise ValueError('PDFormer pattern training boundary is invalid')
    observed = clock[:end]
    if np.isnat(observed).any() or np.any(np.diff(observed) <= np.timedelta64(0, 'ns')):
        raise ValueError('PDFormer pattern training clock must be finite and strictly increasing')
    if (starts.ndim != 1 or not len(starts) or starts.dtype.kind not in ('i', 'u') or
            np.any(starts < input_window) or np.any(starts > end-horizon) or np.any(np.diff(starts.astype(np.int64)) <= 0)):
        raise ValueError('PDFormer candidates require ordered unique training-only target starts')
    starts = starts.astype(np.int64)
    cutoff = observed[starts[0]-input_window]+np.timedelta64(candidate_days, 'D')
    selected = starts[observed[starts-input_window] < cutoff]
    indices = selected[:, None]-input_window+np.arange(pattern_size)[None]
    values = history[indices, :, :output_dim].copy()
    if np.isinf(values).any():
        raise ValueError('PDFormer candidate inputs cannot contain infinities')
    missing = int(np.isnan(values).sum())
    values[np.isnan(values)] = 0.
    values = np.asarray(scaler.transform(values), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('PDFormer normalized pattern candidates must be finite')
    candidates = np.ascontiguousarray(values.swapaxes(1, 2).reshape(-1, pattern_size, output_dim))
    return candidates, dict(fit_steps=end, candidate_days=candidate_days, training_windows=len(starts),
        selected_windows=len(selected), candidates=len(candidates), pattern_size=pattern_size, output_dim=output_dim,
        first_input_time=str(observed[selected[0]-input_window]), last_input_time=str(observed[selected[-1]-input_window]),
        candidate_cutoff_exclusive=str(cutoff), missing_inputs_imputed_zero=missing,
        order='training_window_then_node', source='leading_normalized_historical_target_columns')


def fit_patterns(candidates, *, method='kshape', clusters=16, max_iter=5, seed=0, barycenter_max_iter=100, threads=1):
    candidates = np.asarray(candidates, dtype=np.float64)
    if candidates.ndim != 3 or not all(candidates.shape) or not np.isfinite(candidates).all():
        raise ValueError('PDFormer clustering requires finite [candidates, pattern steps, targets]')
    if any(type(value) is not int or value < 1 for value in (clusters, max_iter, barycenter_max_iter, threads)):
        raise ValueError('PDFormer cluster counts, iterations and threads must be positive integers')
    if method not in ('kshape', 'softdtw') or type(seed) is not int or not 0 <= seed < 2**32 or clusters > len(candidates):
        raise ValueError('PDFormer needs kshape/softdtw, a uint32 seed and no more clusters than candidates')
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='h5py not installed, hdf5 features will not be supported.*', category=UserWarning)
            from tslearn import __version__ as backend_module_version
            from tslearn.clustering import KShape, TimeSeriesKMeans
        import numba
        from threadpoolctl import threadpool_limits
    except ImportError as error:
        raise ImportError('Cold PDFormer pattern fitting needs libcity[pdformer] (tslearn>=0.10,<0.11)') from error
    if threads > numba.config.NUMBA_NUM_THREADS:
        raise ValueError('PDFormer clustering threads exceed the Numba pool limit')
    options = dict(n_clusters=clusters, max_iter=max_iter, random_state=seed, n_init=1, verbose=False)
    estimator = KShape(**options) if method == 'kshape' else TimeSeriesKMeans(
        **options, metric='softdtw', max_iter_barycenter=barycenter_max_iter, n_jobs=threads)
    original_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(threads)
        with threadpool_limits(limits=threads):
            estimator.fit(candidates.copy())
    finally:
        numba.set_num_threads(original_threads)
    centers, labels = np.asarray(estimator.cluster_centers_), np.asarray(estimator.labels_)
    if (centers.shape != (clusters, *candidates.shape[1:]) or not np.isfinite(centers).all() or
            labels.shape != (len(candidates),) or labels.dtype.kind not in ('i', 'u') or np.any((labels < 0) | (labels >= clusters))):
        raise ValueError('PDFormer backend did not return aligned finite cluster centers and labels')
    sizes = np.bincount(labels.astype(np.int64), minlength=clusters)
    inertia, iterations = float(estimator.inertia_), int(estimator.n_iter_)
    if np.any(sizes == 0) or not np.isfinite(inertia) or iterations < 1:
        raise ValueError('PDFormer backend could not fit nonempty finite clusters; use fewer clusters or more informative training patterns')
    return dict(centers=np.array(centers, dtype=np.float64, copy=True), diagnostics=dict(method=method,
        backend='tslearn', backend_version=version('tslearn'), backend_module_version=backend_module_version,
        clusters=clusters, max_iter=max_iter, seed=seed,
        barycenter_max_iter=barycenter_max_iter, threads=threads, candidates=len(candidates),
        pattern_size=candidates.shape[1], output_dim=candidates.shape[2], iterations=iterations, inertia=inertia,
        cluster_sizes=sizes.tolist(), constant_candidate_channels=int(np.count_nonzero(np.ptp(candidates, axis=1) == 0)),
        algorithm='real_KShape' if method == 'kshape' else 'real_TimeSeriesKMeans_softdtw'))
