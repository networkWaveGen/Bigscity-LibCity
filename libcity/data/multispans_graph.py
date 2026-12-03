"""Real Infomap hierarchies and stable static graph inputs for MultiSPANS."""
import numpy as np


def finite_graph(adjacency):
    graph = np.array(adjacency, dtype=np.float64, copy=True)
    if graph.ndim != 2 or not len(graph) or graph.shape[0] != graph.shape[1] or not np.isfinite(graph).all() or np.any(graph < 0):
        raise ValueError('MultiSPANS requires a finite nonnegative square graph')
    return graph


def propagation_support(adjacency):
    """Original row-normalized A+I; consumers propagate source -> destination."""
    graph = finite_graph(adjacency)
    graph[np.diag_indices(len(graph))] += 1.
    # Scaling rows before summing prevents overflow without changing probabilities.
    graph /= graph.max(axis=1, keepdims=True)
    return graph/graph.sum(axis=1, keepdims=True)


def centrality_indices(adjacency):
    graph = finite_graph(adjacency)
    return dict(out_degree=np.count_nonzero(graph, axis=1).astype(np.int64),
                in_degree=np.count_nonzero(graph, axis=0).astype(np.int64))


def canonical_subspace(vectors, tolerance):
    """Choose a reproducible basis from a projector, including repeated eigenvalues."""
    if vectors.shape[1] == 1:
        vector = vectors[:, 0].copy()
        first = np.flatnonzero(np.abs(vector) > tolerance)
        if len(first) and vector[first[0]] < 0: vector *= -1
        return vector[:, None]
    projector = vectors @ vectors.T
    basis = []
    for column in range(len(projector)):
        vector = projector[:, column].copy()
        # Reorthogonalize to keep nearly dependent projector columns harmless.
        for _ in range(2):
            for previous in basis: vector -= previous*(previous @ vector)
        length = np.linalg.norm(vector)
        if length <= tolerance: continue
        vector /= length
        first = np.flatnonzero(np.abs(vector) > tolerance)
        if len(first) and vector[first[0]] < 0: vector *= -1
        basis.append(vector)
        if len(basis) == vectors.shape[1]: break
    if len(basis) != vectors.shape[1]:
        raise ValueError('MultiSPANS spectral subspace cannot be resolved at floating precision')
    return np.stack(basis, axis=1)


def spectral_operator(adjacency):
    """Build the symmetric operator once; cache validation needs no eigen solve."""
    graph = finite_graph(adjacency)
    graph = np.maximum(graph, graph.T)
    peak = graph.max(axis=1)
    active = np.flatnonzero(peak > 0)
    if not len(active): return np.empty((0,0)), active
    values = graph[np.ix_(active, active)]
    peaks = peak[active]
    scaled_degree = (values/peaks[:, None]).sum(axis=1)
    # Separate row scales avoid overflowing raw degree sums or their products.
    normalized = values/np.sqrt(peaks)[:, None]/np.sqrt(peaks)[None, :]
    normalized /= np.sqrt(scaled_degree)[:, None]
    normalized /= np.sqrt(scaled_degree)[None, :]
    return np.eye(len(active))-(normalized+normalized.T)*.5, active


def laplacian_positions(adjacency, dimensions=0):
    """Nontrivial real spectral modes; pad unavailable columns and isolated rows."""
    graph = finite_graph(adjacency)
    if type(dimensions) is not int or dimensions < 0:
        raise ValueError('MultiSPANS Laplacian dimensions must be a nonnegative integer')
    dimensions = dimensions or max(1, round(len(graph)*.5))
    laplacian, active = spectral_operator(graph)
    basis = np.zeros((len(graph), dimensions), dtype=np.float64)
    selected = np.zeros(dimensions, dtype=np.float64)
    trivial, used, residual, orthogonality = 0, 0, 0., 0.
    if len(active):
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        tolerance = np.finfo(np.float64).eps*max(1, len(active))*32
        if eigenvalues.min() < -tolerance:
            raise ValueError('MultiSPANS normalized Laplacian has invalid negative eigenvalues')
        positive = np.flatnonzero(eigenvalues > tolerance)
        trivial = len(active)-len(positive)
        offset = 0
        while offset < len(positive) and used < dimensions:
            end = offset+1
            while end < len(positive) and eigenvalues[positive[end]]-eigenvalues[positive[offset]] <= tolerance:
                end += 1
            indices = positive[offset:end]
            vectors = canonical_subspace(eigenvectors[:, indices], tolerance)
            count = min(vectors.shape[1], dimensions-used)
            basis[np.ix_(active, np.arange(used, used+count))] = vectors[:, :count]
            selected[used:used+count] = eigenvalues[indices[:count]]
            used += count; offset = end
        if used:
            vectors = basis[active, :used]
            residual = float(np.abs(laplacian @ vectors-vectors*selected[:used]).max())
            orthogonality = float(np.abs(vectors.T @ vectors-np.eye(used)).max())
    return dict(basis=basis, eigenvalues=selected, diagnostics=dict(
        algorithm='nontrivial_symmetric_laplacian_canonical_subspaces_v1',
        spectral_view='maximum_of_road_and_transpose', nodes=len(graph), dimensions=dimensions,
        active_nodes=len(active), isolated_nodes=len(graph)-len(active), trivial_active_modes=trivial,
        components=trivial+len(graph)-len(active), effective_dimensions=used,
        max_eigen_residual=residual, max_orthogonality_error=orthogonality))


def canonical_labels(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in ('i', 'u') or np.any(labels < 0):
        raise ValueError('MultiSPANS community labels must be nonnegative integers')
    lookup, result = {}, np.empty(len(labels), dtype=np.int64)
    for index, label in enumerate(labels):
        result[index] = lookup.setdefault(int(label), len(lookup))
    return result


def validate_hierarchy(labels, nodes):
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.shape[1] != nodes or labels.dtype.kind not in ('i', 'u') or np.any(labels < 0):
        raise ValueError('MultiSPANS hierarchy must contain complete integer node partitions')
    for coarse, fine in zip(labels[:-1], labels[1:]):
        parents = {}
        for parent, child in zip(coarse, fine, strict=True):
            if parents.setdefault(int(child), int(parent)) != int(parent):
                raise ValueError('MultiSPANS hierarchy partitions must refine their parent level')
    return labels


def infomap_hierarchy(adjacency, *, seed=123, num_trials=20, directed=True):
    graph = finite_graph(adjacency)
    if type(seed) is not int or not 1 <= seed <= 2**32-1 or type(num_trials) is not int or num_trials < 1 or type(directed) is not bool:
        raise ValueError('MultiSPANS Infomap needs a positive uint32 seed, trials and boolean direction')
    if not directed: graph = np.maximum(graph, graph.T)
    origins, destinations = np.nonzero(graph if directed else np.triu(graph))
    if not len(origins):
        return dict(labels=np.empty((0, len(graph)), dtype=np.int64), diagnostics=dict(
            backend='analytic_edgeless', backend_version=None, nodes=len(graph), edges=0,
            hierarchy_levels=0, modules_per_level=[], seed=seed, num_trials=num_trials,
            directed=directed, codelength=0., weight_scale=0.))
    try:
        import infomap
        from infomap import Network, run
    except ImportError as error:
        raise ImportError('MultiSPANS uncached community fitting requires infomap>=2.16,<3; install libcity[multispans]') from error
    network = Network()
    for index in range(len(graph)): network.add_node(index)
    scale = float(graph.max())
    weights = graph[origins, destinations]/scale
    if np.any(weights == 0):
        raise ValueError('MultiSPANS Infomap edge dynamic range cannot be represented after normalization')
    for origin, destination, weight in zip(origins, destinations, weights, strict=True):
        network.add_link(int(origin), int(destination), float(weight))
    result = run(network, flow_model='directed' if directed else 'undirected', seed=seed,
                 num_trials=num_trials, num_threads=1)
    partitions = []
    for level in range(1, result.num_levels):
        modules = result.modules(level=level)
        if set(modules) != set(range(len(graph))):
            raise ValueError('MultiSPANS Infomap returned incomplete node assignments')
        partitions.append(canonical_labels(np.array([modules[index] for index in range(len(graph))], dtype=np.int64)))
    labels = np.stack(partitions) if partitions else np.empty((0, len(graph)), dtype=np.int64)
    validate_hierarchy(labels, len(graph))
    if not np.isfinite(result.codelength): raise ValueError('MultiSPANS Infomap returned a nonfinite codelength')
    return dict(labels=labels, diagnostics=dict(backend='infomap', backend_version=infomap.__version__,
        nodes=len(graph), edges=len(origins), hierarchy_levels=len(labels),
        modules_per_level=[len(np.unique(row)) for row in labels], seed=seed, num_trials=num_trials,
        directed=directed, codelength=float(result.codelength), weight_scale=scale))


def spatial_head_masks(adjacency, labels, heads):
    """True means visible; hierarchy heads, direct-road head, then global heads."""
    graph = finite_graph(adjacency)
    labels = validate_hierarchy(labels, len(graph))
    if type(heads) is not int or heads <= len(labels)+1:
        raise ValueError(f'MultiSPANS requires more than {len(labels)+1} heads for hierarchy, road and at least one global head')
    masks = np.ones((len(graph), len(graph), heads), dtype=bool)
    for level, partition in enumerate(labels):
        masks[..., level] = partition[:, None] == partition[None, :]
    masks[..., len(labels)] = graph > 0
    return masks
