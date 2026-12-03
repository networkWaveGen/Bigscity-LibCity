"""Independent static community/spectral caches before the shared training loop."""
import json

import numpy as np

from libcity.data.multispans_graph import infomap_hierarchy, laplacian_positions, spatial_head_masks
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.executor.train import train_loop


def diagnostic(arrays):
    return json.loads(str(arrays['diagnostics'].item()))


def initialize_static(context):
    model,meta,data=context.model,context.bundle.metadata,context.config['data']
    if model.static_ready.item():report=dict(status='checkpoint',fitting_performed=False)
    else:
        road={key:value for key,value in data['graph'].items() if key not in ('community','laplacian_dim')}
        statuses={};basis=np.empty(0);masks=np.empty(0,dtype=bool)
        if model.needs_community:
            options=data['graph']['community']
            def build_community():
                result=infomap_hierarchy(meta.adjacency,**options)
                return dict(labels=result['labels'],diagnostics=np.asarray(json.dumps(result['diagnostics'],allow_nan=False)))
            cache_data={**data,'features':{},'graph':dict(road=road,community=options)}
            arrays,cache=cached_preprocessing(context,cache_data,namespace='multispans-community-v1',
               fields=('labels','diagnostics'),build=build_community)
            masks=spatial_head_masks(meta.adjacency,arrays['labels'],model.heads)
            statuses['community']=dict(cache=cache,**diagnostic(arrays))
        if model.needs_laplacian:
            rank=model.laplacian_dim
            def build_spectral():
                result=laplacian_positions(meta.adjacency,rank)
                return dict(basis=result['basis'],eigenvalues=result['eigenvalues'],
                    diagnostics=np.asarray(json.dumps(result['diagnostics'],allow_nan=False)))
            cache_data={**data,'features':{},'graph':dict(road=road,rank=rank,spectral_algorithm='canonical_v1')}
            arrays,cache=cached_preprocessing(context,cache_data,namespace='multispans-spectral-v1',
               fields=('basis','eigenvalues','diagnostics'),build=build_spectral)
            basis=arrays['basis'];statuses['spectral']=dict(cache=cache,**diagnostic(arrays))
        model.bind_static(basis,masks)
        report=dict(status='prepared',fitting_performed=any(item['cache']['status']!='hit' for item in statuses.values()),**statuses)
    preprocessing_report(context,'static_graph_preprocessing',report,filename='static-graph.json')
    return report


def train(context,*,until_epoch=None):
    initialize_static(context)
    return train_loop(context,until_epoch=until_epoch)
