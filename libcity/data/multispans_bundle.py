"""Point windows with explicit calendar tokens and MultiSPANS road identity."""
from dataclasses import replace

import numpy as np

from libcity.data.calendar_bundle import prepare_calendar
from libcity.data.traffic_bundle import prepare_finite_traffic


def prepare_multispans(data, training, evaluation, seed, logger=None):
    plain = {**data, 'graph': {key:value for key,value in data['graph'].items() if key not in ('community','laplacian_dim')},
             'features': {key:value for key,value in data['features'].items() if key != 'calendar_embedding'}}
    bundle = (prepare_calendar(plain,training,evaluation,seed,logger,finite=True) if data['features']['calendar_embedding']
              else prepare_finite_traffic(plain,training,evaluation,seed,logger))
    meta = bundle.metadata; graph = np.asarray(meta.adjacency)
    origins, destinations = np.nonzero(graph)
    descriptor = dict(laplacian_dim=data['graph']['laplacian_dim'] or max(1,round(meta.num_nodes*.5)),
        spectral_algorithm='nontrivial_symmetric_laplacian_canonical_subspaces_v1',
        spectral_view='maximum_of_road_and_transpose', community_algorithm='infomap_network_result_v1',
        community=dict(data['graph']['community']), calendar_embedding=data['features']['calendar_embedding'],
        node_ids=list(meta.info['node_ids']), road=dict(kind=data['graph']['name'],
            symmetric=data['graph']['symmetric'], self_loops=data['graph']['self_loops'],
            edges=np.stack((origins,destinations)).tolist(), weights=graph[origins,destinations].tolist()))
    bundle.metadata = replace(meta,input_layout={**meta.input_layout,'multispans':descriptor})
    bundle.split_summary['multispans'] = descriptor
    return bundle
