"""DSTAGNN point inputs, graph meaning and train-only transport configuration."""
from dataclasses import replace

import numpy as np

from libcity.data.traffic_bundle import prepare_finite_traffic


def prepare_dstagnn(data, training, evaluation, seed, logger=None):
    plain = {**data, 'graph': {key: value for key, value in data['graph'].items() if key != 'transport'}}
    bundle = prepare_finite_traffic(plain, training, evaluation, seed, logger)
    meta, options = bundle.metadata, data['graph']['transport']
    if options['channel'] >= meta.output_dim:
        raise ValueError('DSTAGNN transport channel must select a raw leading target observation')
    interval = meta.info.get('time_intervals', 300)
    descriptor = dict(basis_source='AG' if data['graph']['name'] == 'none' else 'G',
        algorithm='physical_period_exact_cosine_transport_binary_v1',
        interval_seconds=interval, period_steps=options['period_steps'], channel=options['channel'],
        sparsity=options['sparsity'], recurrence='matrix_chebyshev_v1', node_ids=list(meta.info['node_ids']))
    if descriptor['basis_source'] == 'G':
        graph = np.asarray(meta.adjacency)
        origins, destinations = np.nonzero(graph)
        descriptor['road'] = dict(kind=data['graph']['name'], symmetric=data['graph']['symmetric'],
            self_loops=data['graph']['self_loops'], edges=np.stack((origins, destinations)).tolist(),
            weights=graph[origins, destinations].tolist())
    bundle.metadata = replace(meta, input_layout={**meta.input_layout, 'dstagnn': descriptor})
    bundle.split_summary['dstagnn'] = dict(descriptor, fitting='fresh_training_initializer_or_checkpoint')
    return bundle
