"""Fit or reuse static node2vec only before fresh neural training, never in inference."""
import json

import numpy as np
import torch

from libcity.data.walk_graph import WalkCorpus,walk_metadata_from_adjacency
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.executor.train import train_loop
from libcity.executor.walk_training import stable_token_hash


def fit_spatial_vectors(metadata,options,seed,*,corpus=None,label='GMAN'):
    try:
        import gensim
        from gensim.models import Word2Vec
    except (ImportError,ValueError) as error:
        raise ImportError(f'Fresh {label} embedding fitting requires pip install -e ".[embeddings]" (gensim>=4.4,<5); evaluation/resume use saved preprocessing state') from error
    if corpus is None:
        corpus=WalkCorpus(metadata,algorithm='node2vec',num_walks=options['num_walks'],walk_length=options['walk_length'],
            seed=seed,p=options['p'],q=options['q'])
    backend=Word2Vec(vector_size=options['dimensions'],window=options['window_size'],min_count=0,sg=1,hs=0,negative=5,
        workers=options['workers'],epochs=options['epochs'],sample=options['subsample'],seed=seed,hashfxn=stable_token_hash,
        alpha=.025,min_alpha=.0001,shrink_windows=True,batch_words=10000)
    backend.build_vocab(corpus)
    trained,raw=backend.train(corpus,total_examples=backend.corpus_count,epochs=options['epochs'])
    values=np.stack([backend.wv[str(index)] for index in range(metadata.num_nodes)]).astype(np.float32)
    if not np.isfinite(values).all(): raise ValueError(f'{label} Node2Vec produced nonfinite spatial vectors')
    return dict(vectors=values,backend=np.asarray(str(gensim.__version__)),diagnostics=np.asarray(json.dumps(dict(
        seed=seed,walks=backend.corpus_count,walk_tokens=backend.corpus_total_words,trained_words=int(trained),raw_training_words=int(raw),
        isolated_nodes=metadata.info['isolated_nodes'],dead_end_nodes=metadata.info['dead_end_nodes']))))


def initialize_spatial_embedding(context):
    if context.model.spatial_ready.item():
        report=dict(status='checkpoint',fitting_performed=False)
    else:
        data=context.config['data'];options=data['graph']['spatial_embedding'];seed=context.config['runtime']['seed']
        meta=context.bundle.metadata;graph=walk_metadata_from_adjacency(meta.adjacency,meta.info['node_ids'],meta.name)
        cache_data={**data,'features':{},'graph':{**data['graph'],'embedding_seed':seed}}
        arrays,cache=cached_preprocessing(context,cache_data,namespace='gman-node2vec-v1',
            fields=('vectors','backend','diagnostics'),build=lambda:fit_spatial_vectors(graph,options,seed))
        with torch.no_grad():
            context.model.SE.copy_(torch.as_tensor(arrays['vectors'],device=context.model.SE.device,dtype=context.model.SE.dtype))
            context.model.spatial_ready.fill_(True)
        report=dict(status=cache['status'],cache=cache,backend='gensim',backend_version=str(arrays['backend'].item()),
            parameters=dict(options),fitting_performed=cache['status']!='hit',**json.loads(str(arrays['diagnostics'].item())))
    preprocessing_report(context,'spatial_embedding_preprocessing',report,filename='spatial-embedding.json')
    return report


def train(context,*,until_epoch=None):
    initialize_spatial_embedding(context)
    return train_loop(context,until_epoch=until_epoch)
