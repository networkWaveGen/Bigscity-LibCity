"""Actual road IDs and explicit history/future calendar for STWave."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from libcity.data.calendar_bundle import prepare_calendar_forecast
from libcity.data.stwave_graph import distance_affinity


def road_graph(folder, info, options):
    frame = pd.read_csv(folder/(info.get('rel_file', info['dataset'])+'.rel'))
    if not {'origin_id', 'destination_id'} <= set(frame):
        raise ValueError('STWave road relations require origin_id/destination_id')
    column = options['weight_column'] or info.get('weight_col') or None
    if isinstance(column, (list, tuple)):
        if len(column) != 1:
            raise ValueError('STWave requires one road distance column')
        column = column[0]
    if column is None:
        candidates = [name for name in frame if name not in ('rel_id', 'type', 'origin_id', 'destination_id')]
        if len(candidates) != 1:
            raise ValueError('STWave road distances require an unambiguous weight_column')
        column = candidates[0]
    if column not in frame:
        raise ValueError('STWave road distance column is missing: '+str(column))
    ids = info['node_ids']
    mapping = {value: index for index, value in enumerate(ids)}
    distances = pd.to_numeric(frame[column], errors='raise').to_numpy()
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError('STWave road distances must be finite and nonnegative')
    matrix = np.full((len(ids), len(ids)), np.inf)
    for origin, destination, value in zip(frame['origin_id'], frame['destination_id'], distances, strict=True):
        if origin not in mapping or destination not in mapping:
            raise ValueError('STWave road relation contains an unknown geo ID')
        left, right = mapping[origin], mapping[destination]
        if left == right:
            continue  # Source removes road self distances before its kernel.
        matrix[left, right] = value
        if options['symmetric']:
            matrix[right, left] = value
    graph, report = distance_affinity(matrix, options['threshold'])
    if options['self_loops']:
        np.fill_diagonal(graph, 1.)
    return graph, dict(report, weight_column=column, self_loops=options['self_loops'], symmetric=options['symmetric'])


def prepare_stwave(data, training, evaluation, seed, logger=None):
    plain = {**data, 'graph': dict(name='none', symmetric=False, self_loops=False)}
    bundle = prepare_calendar_forecast(plain, training, evaluation, seed, logger)
    meta, options = bundle.metadata, data['graph']
    if options['temporal']['channel'] >= meta.output_dim:
        raise ValueError('STWave temporal channel must select a raw leading target')
    folder = Path(data['data_dir'])/data['dataset']
    graph, report = road_graph(folder, {**meta.info, 'dataset': data['dataset']}, options)
    edges = np.nonzero(graph)
    descriptor = dict(algorithm='stwave_complete_period_dtw_and_largest_symmetric_modes_v1',
        road=dict(parameters={key: value for key, value in options.items() if key != 'temporal'},
                  node_ids=list(meta.info['node_ids']), edges=np.stack(edges).tolist(), weights=graph[edges].tolist()),
        temporal=dict(options['temporal']), interval_seconds=meta.info.get('time_intervals', 300))
    bundle.metadata = replace(meta, adjacency=graph, input_layout={**meta.input_layout, 'stwave': descriptor})
    bundle.split_summary['stwave'] = descriptor
    bundle.split_summary['spatial_graph_preprocessing'] = dict(status='prepared', **report)
    return bundle
