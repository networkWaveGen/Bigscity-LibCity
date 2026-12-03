"""Shared point windows, staged raw observations and actual UTC minute tokens."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from libcity.data.calendar_bundle import CalendarWindows, calendar_positions
from libcity.data.traffic_bundle import prepare_traffic, impute_history


def raw_distances(folder, info, column):
    frame = pd.read_csv(folder/(info.get('rel_file', info['dataset'])+'.rel'))
    if not {'origin_id', 'destination_id'} <= set(frame):
        raise ValueError('PDFormer distance relations require origin_id/destination_id')
    column = column or info.get('weight_col') or None
    if isinstance(column, (list, tuple)):
        if len(column) != 1:
            raise ValueError('PDFormer requires one raw distance column')
        column = column[0]
    if column is None:
        names = [name for name in frame if name not in ('rel_id', 'type', 'origin_id', 'destination_id')]
        if len(names) != 1:
            raise ValueError('PDFormer distance column is ambiguous')
        column = names[0]
    if column not in frame:
        raise ValueError('PDFormer raw distance column is missing')
    costs = pd.to_numeric(frame[column], errors='raise').to_numpy()
    if not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError('PDFormer raw road distances must be finite and nonnegative')
    ids = info['node_ids']
    mapping = {value: index for index, value in enumerate(ids)}
    matrix = np.full((len(ids), len(ids)), np.inf)
    for origin, destination, cost in zip(frame['origin_id'], frame['destination_id'], costs, strict=True):
        if origin not in mapping or destination not in mapping:
            raise ValueError('PDFormer raw road relation has an unknown geo ID')
        matrix[mapping[origin], mapping[destination]] = cost
    return matrix


def prepare_pdformer(data, training, evaluation, seed, logger=None):
    graph = {name: value for name, value in data['graph'].items() if name in ('name', 'symmetric', 'self_loops', 'epsilon')}
    bundle = prepare_traffic({**data, 'graph': graph}, training, evaluation, seed, logger)
    meta, windows = bundle.metadata, bundle.train.dataset
    folder = Path(data['data_dir'])/data['dataset']
    columns = meta.info.get('data_col')
    if isinstance(columns, str) and columns:
        observed_dim = 1
    elif isinstance(columns, (tuple, list)) and columns:
        observed_dim = len(columns)
    else:
        names = meta.info.get('data_files', data['dataset'])
        filename = names if isinstance(names, str) else names[0]
        observed_dim = len(set(pd.read_csv(folder/(filename+'.dyna'), nrows=0).columns)-{'dyna_id', 'type', 'time', 'entity_id'})
    if not meta.output_dim <= observed_dim <= meta.feature_dim:
        raise ValueError('PDFormer raw observation and target dimensions are inconsistent')
    raw = windows.history[..., :observed_dim].view()
    raw.setflags(write=False)
    impute_history(bundle)
    bundle.train.dataset.raw_observations = raw
    positions = calendar_positions(windows.clock, 60)
    for name in ('train', 'val', 'test'):
        loader = getattr(bundle, name)
        wrapped = CalendarWindows(loader.dataset, positions)
        setattr(bundle, name, DataLoader(wrapped, batch_size=loader.batch_size, num_workers=loader.num_workers,
            shuffle=training['shuffle'] if name == 'train' else False, generator=loader.generator))
    options = data['graph']
    neighborhood = options['neighborhood']
    static = {}
    if neighborhood['kind'] == 'distance':
        distances = raw_distances(folder, {**meta.info, 'dataset': data['dataset']}, neighborhood['weight_column'])
        if graph['symmetric']:
            distances = np.minimum(distances, distances.T)
        static['pdformer_distances'] = distances
        rows, columns = np.where(np.isfinite(distances))
        road_values = distances[rows, columns]
    else:
        rows, columns = np.nonzero(meta.adjacency)
        road_values = np.asarray(meta.adjacency)[rows, columns]
    descriptor = dict(pattern_size=options['patterns']['size'], clusters=options['patterns']['clusters'],
        laplacian_dim=options['laplacian_dim'], observed_dim=observed_dim,
        road=dict(parameters=graph, neighborhood=dict(neighborhood), node_ids=list(meta.info['node_ids']),
                  edges=np.stack((rows, columns)).tolist(), weights=road_values.tolist()),
        semantic=dict(options['semantic']), patterns=dict(options['patterns']))
    calendar = dict(kind='calendar_positions', columns=['weekday', 'minute_of_day'], steps_per_day=1440,
                    time_basis='UTC', weekday_origin='Monday')
    bundle.metadata = replace(bundle.metadata, input_layout={**bundle.metadata.input_layout,
        'history_features': calendar, 'pdformer': descriptor}, static_data=static)
    bundle.split_summary['pdformer'] = descriptor
    bundle.split_summary['history_calendar'] = calendar
    return bundle
