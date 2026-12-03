"""Independent PDFormer static caches and the shared supervised lifecycle."""
import json

import numpy as np

from libcity.data.multispans_graph import laplacian_positions
from libcity.data.pdformer_preprocessing import temporal_distances, pattern_candidates, fit_patterns, geographic_mask, semantic_mask
from libcity.data.timeline import boundaries
from libcity.executor.pdformer_step import training_step
from libcity.executor.preprocessing import cached_preprocessing, preprocessing_report
from libcity.executor.train import train_loop
from libcity.utils.runtime_checkpoint import plain


def diagnostic(arrays):
    return json.loads(str(arrays['diagnostics'].item()))


def encoded(value):
    return np.asarray(json.dumps(value, allow_nan=False))


def initialize_static(context):
    model, bundle, data = context.model, context.bundle, context.config['data']
    dataset = bundle.train.dataset.windows
    if model.static_ready.item():
        report = dict(status='checkpoint', fitting_performed=False)
    else:
        meta = bundle.metadata
        options, nodes = data['graph'], meta.num_nodes
        interval = meta.info.get('time_intervals', 300)
        end = int(boundaries(len(dataset.clock), data['split'], dataset.clock)[0])
        observed_dim = meta.input_layout['pdformer']['observed_dim']
        semantic = options['semantic']
        temporal_identity = dict(backend=semantic['backend'], radius=semantic['radius'], period_steps=semantic['period_steps'],
                                 interval_seconds=interval, end=end, observed_dim=observed_dim)

        def build_temporal():
            result = temporal_distances(dataset.raw_observations, dataset.clock, end, interval,
                period_steps=semantic['period_steps'], backend=semantic['backend'], radius=semantic['radius'])
            return {name: result[name] for name in ('distance', 'profile', 'counts')} | {'diagnostics': encoded(result['diagnostics'])}

        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='pdformer-temporal-v1', **temporal_identity)}
        temporal, cache = cached_preprocessing(context, cache_data, namespace='pdformer-temporal-v1',
            fields=('distance', 'profile', 'counts', 'diagnostics'), build=build_temporal)
        stages = dict(temporal=dict(cache=cache, **diagnostic(temporal)))
        patterns = options['patterns']
        starts = np.unique(dataset.target_starts)
        fit_options = {key: value for key, value in patterns.items() if key not in ('size', 'candidate_days')}

        def build_patterns():
            candidates, extraction = pattern_candidates(dataset.raw_observations, dataset.clock, starts, end,
                model.steps, model.pattern_size, model.outputs, bundle.scaler,
                candidate_days=patterns['candidate_days'], horizon=model.horizon)
            result = fit_patterns(candidates, **fit_options)
            return dict(centers=result['centers'], diagnostics=encoded(dict(result['diagnostics'], extraction=extraction)))

        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='pdformer-patterns-v1', patterns=patterns,
            input_window=model.steps, horizon=model.horizon, training_end=end,
            scaler=dict(name=type(bundle.scaler).__name__, state=plain(vars(bundle.scaler))))}
        centers, cache = cached_preprocessing(context, cache_data, namespace='pdformer-patterns-v1',
            fields=('centers', 'diagnostics'), build=build_patterns)
        stages['patterns'] = dict(cache=cache, **diagnostic(centers))
        graph = np.asarray(meta.adjacency)
        rank = options['laplacian_dim']
        road = {name: value for name, value in options.items() if name in ('name', 'symmetric', 'self_loops', 'epsilon')}

        def build_positions():
            result = laplacian_positions(graph, rank)
            return dict(basis=result['basis'], values=result['eigenvalues'], diagnostics=encoded(result['diagnostics']))

        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='pdformer-laplacian-v1', road=road, dimensions=rank)}
        positions, cache = cached_preprocessing(context, cache_data, namespace='pdformer-laplacian-v1',
            fields=('basis', 'values', 'diagnostics'), build=build_positions)
        stages['laplacian'] = dict(cache=cache, **diagnostic(positions))
        neighborhood = options['neighborhood']

        def build_geography():
            inputs = meta.static_data['pdformer_distances'] if neighborhood['kind'] == 'distance' else graph
            result = geographic_mask(inputs, neighborhood['cutoff'], kind=neighborhood['kind'])
            return dict(mask=result['mask'], distance=result['distance'], diagnostics=encoded(result['diagnostics']))

        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='pdformer-geography-v1', road=road, neighborhood=neighborhood)}
        geography, cache = cached_preprocessing(context, cache_data, namespace='pdformer-geography-v1',
            fields=('mask', 'distance', 'diagnostics'), build=build_geography)
        stages['geography'] = dict(cache=cache, **diagnostic(geography))
        mask, selection = semantic_mask(temporal['distance'], semantic['neighbors'])
        model.bind_static(centers['centers'], positions['basis'], geography['mask'], mask)
        report = dict(status='prepared', fitting_performed=any(stage['cache']['status'] != 'hit' for stage in stages.values()),
                      semantic_mask=selection, **stages)
    # The raw view is needed only during cold fitting, not in worker processes
    # or throughout neural training. All ordinary loaders share cleaned history.
    dataset.raw_observations = None
    preprocessing_report(context, 'pdformer_preprocessing', report, filename='pdformer-static.json')
    return report


def train(context, *, until_epoch=None):
    initialize_static(context)
    return train_loop(context, training_step(context.loss_fn, context.config['training']['strategy']), until_epoch=until_epoch)
