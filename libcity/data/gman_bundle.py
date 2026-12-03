"""Calendar windows and a semantic identity for the graph embedding initializer."""
from dataclasses import replace

from libcity.data.calendar_bundle import prepare_calendar_forecast
from libcity.data.walk_graph import walk_metadata_from_adjacency


def prepare_gman(data,training,evaluation,seed,logger=None):
    plain={**data,'graph':{key:value for key,value in data['graph'].items() if key!='spatial_embedding'}}
    bundle=prepare_calendar_forecast(plain,training,evaluation,seed,logger)
    meta=bundle.metadata;graph=walk_metadata_from_adjacency(meta.adjacency,meta.info['node_ids'],meta.name)
    descriptor=dict(algorithm='node2vec_gensim4_skipgram',dimensions=data['graph']['spatial_embedding']['dimensions'],
        parameters=dict(data['graph']['spatial_embedding']),
        graph=dict(node_ids=graph.info['node_ids'],edge_index=graph.info['edge_index'],edge_weights=graph.info['edge_weights']))
    bundle.metadata=replace(meta,input_layout={**meta.input_layout,'gman_embedding':descriptor})
    bundle.split_summary['spatial_embedding']=dict(algorithm=descriptor['algorithm'],dimensions=descriptor['dimensions'],
        parameters=descriptor['parameters'],nodes=meta.num_nodes,edges=len(graph.info['edge_weights']),
        isolated_nodes=graph.info['isolated_nodes'],fitting='training_initializer_or_loaded_model_weights')
    return bundle
