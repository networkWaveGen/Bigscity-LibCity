"""GMAN reference math, checkpoint-owned Node2Vec and independent forecasting."""
from dataclasses import replace
import importlib
import json
from types import MethodType

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.data.walk_graph import WalkCorpus,walk_metadata_from_adjacency
from libcity.executor.gman_train import fit_spatial_vectors
from libcity.executor.walk_training import stable_token_hash
from libcity.model.traffic_speed_prediction.runtime_gman import GMAN,Attention

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL=dict(L=1,K=3,D=6,add_day_in_week=True,batch_norm=True,bn_decay=.1,dropout=.1,temporal_causal=True)
EMBEDDING=dict(dimensions=4,p=2.,q=1.,num_walks=3,walk_length=8,window_size=2,epochs=2,workers=1,subsample=0.)


def metadata(nodes=4,features=2,outputs=2,dimensions=6):
    positions=dict(kind='calendar_positions',columns=['weekday','time_slot'],steps_per_day=24,time_basis='UTC',weekday_origin='Monday')
    vectors=np.random.RandomState(17).normal(size=(nodes,dimensions)).astype(np.float32)
    return DatasetMetadata('tiny',nodes,features,outputs,static_data=dict(spatial_embedding=vectors),
        input_layout=dict(kind='window',history_features=positions,future_features=positions,gman_embedding=dict(dimensions=dimensions)))


def inputs(meta,batch,history,horizon):
    times=torch.arange(history+horizon)[None].expand(batch,-1)
    tokens=torch.stack((times%7,times%24),-1)
    return dict(X=torch.randn(batch,history,meta.num_nodes,meta.feature_dim,dtype=torch.float64,requires_grad=True),
        history_features=tokens[:,:history],future_features=tokens[:,history:])


def reference_forward(self,batch):
    # Original network stages, with future calendar separated from labels and
    # categorical one-hot values following the learned projection's dtype.
    tokens=torch.cat((batch['history_features'],batch['future_features']),1)
    values=F.one_hot(tokens[...,1],self.T)
    if self.add_day_in_week: values=torch.cat((F.one_hot(tokens[...,0],7),values),-1)
    spatial=torch.tensor(self.SE,dtype=batch['X'].dtype)
    x=self.input_fc(batch['X']);ste=self.st_embedding(spatial,values.to(x.dtype)[:,:,None])
    before,after=ste[:,:self.input_window],ste[:,self.input_window:]
    for layer in self.encoder: x=layer(x,before)
    x=self.trans_att(x,before,after)
    for layer in self.decoder: x=layer(x,after)
    x=F.dropout(x,p=.1,training=self.training);x=self.output_fc_1(x)
    return self.output_fc_2(F.dropout(x,p=.1,training=self.training))


@pytest.mark.parametrize('case',[(2,4,2,2,5,3,{}),(2,3,1,1,12,2,dict(L=5,K=8,D=64,add_day_in_week=False)),
    (2,3,2,2,3,5,dict(K=2,D=8,temporal_causal=False)),(1,1,1,1,1,1,dict(K=1,D=3))],
    ids=['multioutput','defaults','noncausal-explicit','singletons'])
def test_original_predictions_all_parameter_input_gradients_and_bn(case):
    batch,nodes,features,outputs,history,horizon,changes=case
    torch.set_num_threads(1);torch.manual_seed(17);params={**SMALL,**changes}
    meta=metadata(nodes,features,outputs,params['D']);model=GMAN(meta,history,horizon,**params).double()
    legacy=importlib.import_module('libcity.model.traffic_speed_prediction.GMAN')
    old=legacy.GMAN(dict(params,input_window=history,output_window=horizon,device='cpu'),
        dict(num_nodes=nodes,feature_dim=features,output_dim=outputs,D=params['D'],points_per_hour=1,
            SE=meta.static_data['spatial_embedding'],add_day_in_week=params['add_day_in_week'])).double()
    old.load_state_dict({key:value for key,value in model.state_dict().items() if key not in ('SE','spatial_ready')})
    old.forward=MethodType(reference_forward,old)
    for layer in [*old.encoder,*old.decoder]: layer.temp_att.mask=params['temporal_causal']
    if nodes==1: old.eval();model.eval()
    x=inputs(meta,batch,history,horizon);other={key:value.detach().clone().requires_grad_(key=='X') for key,value in x.items()}
    torch.manual_seed(23);expected=old(other)
    torch.manual_seed(23);actual=model(x)
    torch.testing.assert_close(actual,expected,rtol=2e-7,atol=2e-8)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(x['X'].grad,other['X'].grad,rtol=2e-5,atol=3e-7)
    for name,value in model.named_parameters():
        assert value.grad is not None,name
        torch.testing.assert_close(value.grad,dict(old.named_parameters())[name].grad,rtol=2e-5,atol=3e-7)
    for name,value in model.named_buffers():
        if name not in ('SE','spatial_ready'): torch.testing.assert_close(value,old.state_dict()[name],rtol=1e-9,atol=1e-9)


def test_temporal_attention_is_causal_and_batch_axes_are_independent():
    class FirstHalf(nn.Module):
        def forward(self,value): return value[...,:6]
    module=Attention(3,6,.1,False,True,True).double()
    module.input_query_fc=module.input_key_fc=module.input_value_fc=FirstHalf();module.output_fc=nn.Identity()
    torch.manual_seed(17);x=torch.randn(2,5,3,6,dtype=torch.float64,requires_grad=True);ste=torch.zeros_like(x)
    actual=module(x,ste);expected=[]
    for head in range(3):
        values=x[...,head*2:(head+1)*2].transpose(1,2)
        logits=values@values.transpose(-1,-2)/np.sqrt(2)
        expected.append((logits.masked_fill(~torch.ones(5,5,dtype=torch.bool).tril(),-torch.inf).softmax(-1)@values).transpose(1,2))
    torch.testing.assert_close(actual,torch.cat(expected,-1),rtol=1e-12,atol=1e-12)
    changed=x.detach().clone();changed[:,3:]+=100
    torch.testing.assert_close(actual[:,:3],module(changed,ste)[:,:3],rtol=0,atol=0)
    actual[0,2].sum().backward();assert torch.count_nonzero(x.grad[0,3:])==0 and torch.count_nonzero(x.grad[1])==0


def test_node2vec_spatial_vectors_match_direct_gensim_with_original_biased_walks():
    from gensim.models import Word2Vec
    graph=np.array([[0,1,2,0],[3,0,0,0],[0,4,0,0],[0,0,0,0]],dtype=np.float64)
    meta=walk_metadata_from_adjacency(graph,[71,3,108,400]);actual=fit_spatial_vectors(meta,EMBEDDING,17)
    corpus=WalkCorpus(meta,algorithm='node2vec',num_walks=3,walk_length=8,seed=17,p=2.,q=1.)
    walks=list(corpus);assert len(walks)==12 and any(len(walk)==1 and walk==['3'] for walk in walks)
    reference=Word2Vec(vector_size=4,window=2,min_count=0,sg=1,hs=0,negative=5,workers=1,epochs=2,sample=0.,
        seed=17,hashfxn=stable_token_hash,alpha=.025,min_alpha=.0001,shrink_windows=True,batch_words=10000)
    reference.build_vocab(walks);reference.train(walks,total_examples=len(walks),epochs=2)
    np.testing.assert_equal(actual['vectors'],np.stack([reference.wv[str(i)] for i in range(4)]))
    assert json.loads(actual['diagnostics'].item())['trained_words']>0


def test_pure_inference_static_ownership_no_label_rng_and_different_embedding_width():
    torch.manual_seed(17);meta=metadata(dimensions=4,features=3)
    model=GMAN(meta,5,3,**SMALL).double().eval();before=model.SE.clone();batch=inputs(meta,3,5,3)
    rng=torch.get_rng_state().clone();actual=model({**batch,'y':torch.tensor(float('nan'))})
    assert actual.shape==(3,3,4,2) and model.st_embedding.SE_fc.layers.conv2d1.in_channels==4
    torch.testing.assert_close(actual,torch.cat([model({key:value[i:i+1] for key,value in batch.items()}) for i in range(3)]),rtol=1e-10,atol=1e-10)
    assert torch.equal(rng,torch.get_rng_state());torch.testing.assert_close(model.SE,before,rtol=0,atol=0)
    actual[0].sum().backward();assert torch.count_nonzero(batch['X'].grad[1:])==0
    empty=GMAN(replace(meta,static_data={}),5,3,**SMALL)
    with pytest.raises(ValueError,match='not fitted'): empty({})
