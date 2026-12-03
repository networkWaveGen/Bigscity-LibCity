"""Corrected grid reference, causal semantic fitting and full DMVSTNet lifecycle."""
import builtins
from dataclasses import replace
import importlib
import json
from types import MethodType

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.executor.dmvstnet_train import initialize_semantic_embedding
from libcity.model.traffic_demand_prediction.runtime_dmvstnet import DMVSTNet
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import grid_fixture
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL=dict(local_image_size=3,cnn_hidden_dim_first=3,fc_oup_dim=5,lstm_oup_dim=4,semantic_dim=2)


def metadata(rows=2,columns=3,features=3,outputs=2,external=0,dimensions=4):
    nodes=rows*columns;positions=np.random.default_rng(19).permutation(nodes)
    names=['clock','weather'][:external]
    vectors=np.random.default_rng(17).normal(size=(nodes,dimensions)).astype(np.float32)
    return DatasetMetadata('tiny',nodes,features,outputs,static_data=dict(semantic_embedding=vectors),
        input_layout=dict(kind='grid_window',grid_shape=[rows,columns],node_positions=positions,
            historical_external_dim=external,history_features=dict(kind='global_covariates',columns=names),
            future_feature_names=names[:1],semantic_embedding=dict(line=dict(dimensions=dimensions))))


def same(left,right):
    if isinstance(left,torch.Tensor): torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left: same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True): same(a,b)
    else: assert left==right


def reference_forward(model,inputs,meta):
    values=inputs['X'];batch,steps=values.shape[:2];layout=meta.input_layout
    positions=torch.tensor(np.array(layout['node_positions']));order=positions.argsort()
    external=layout['historical_external_dim'];size=model.local_image_size
    if external: values=torch.cat((values,inputs['history_features'][:,:,None].expand(-1,-1,meta.num_nodes,-1)),-1)
    predictions=[]
    for step in range(model.output_window):
        grid=values.index_select(2,order).reshape(batch*steps,model.len_row,model.len_column,-1).permute(0,3,1,2)
        padded=F.pad(grid,(size//2,)*4);cells=[]
        for row in range(model.len_row):
            for column in range(model.len_column):
                patch=padded[:,:,row:row+size,column:column+size]
                features=model.spatial_forward(patch).reshape(batch,steps,model.fc_oup_dim).permute(1,0,2)
                temporal=model.temporalLayers(features)
                semantic=model.semanticLayer(row,column).expand(batch,-1)
                cells.append(model.fc2(torch.cat((temporal,semantic),-1)))
        prediction=torch.stack(cells,1).index_select(1,positions);predictions.append(prediction)
        if step+1<model.output_window:
            following=torch.cat((prediction[:,None],values[:,-1:,:,meta.output_dim:]),-1)
            names=layout['history_features']['columns']
            for index,name in enumerate(layout['future_feature_names']):
                following=following.clone();following[...,meta.feature_dim+names.index(name)]=inputs['future_features'][:,step:step+1,index,None]
            values=torch.cat((values[:,1:],following),1)
    return torch.stack(predictions,1)


@pytest.mark.parametrize('case',[
    (2,2,3,3,2,3,2,0,4,{}),
    (2,2,2,1,1,12,2,0,32,dict(local_image_size=5,cnn_hidden_dim_first=32,fc_oup_dim=64,lstm_oup_dim=32,semantic_dim=6)),
    (1,1,2,2,2,1,4,0,3,dict(local_image_size=1)),
    (1,1,1,1,1,2,2,2,3,dict(local_image_size=5)),
    (100,1,3,1,1,3,1,0,3,dict(local_image_size=3))],ids=['rectangular','defaults','long-singleton','covariates','bounded-eval'])
def test_corrected_original_forecasts_all_gradients_and_bn(case,monkeypatch):
    batch,rows,columns,features,outputs,history,horizon,external,dimensions,changes=case
    torch.set_num_threads(1);torch.manual_seed(17);params={**SMALL,**changes}
    meta=metadata(rows,columns,features,outputs,external,dimensions)
    native=DMVSTNet(metadata=meta,input_window=history,output_window=horizon,**params).double()
    legacy=importlib.import_module('libcity.model.traffic_demand_prediction.DMVSTNet')
    class SuppliedSemantic(nn.Module):
        def __init__(self,config,data):
            super().__init__();self.fc=nn.Linear(dimensions,params['semantic_dim'])
            self.embedding=torch.tensor(np.array(meta.static_data['semantic_embedding'])[np.argsort(meta.input_layout['node_positions'])],dtype=torch.float64).reshape(rows,columns,dimensions)
        def forward(self,row,column): return self.fc(self.embedding[row,column])
    monkeypatch.setattr(legacy,'SemanticView',SuppliedSemantic)
    old=legacy.DMVSTNet(dict(params,input_window=history,output_window=horizon,device='cpu'),
        dict(num_nodes=rows*columns,feature_dim=features+external,output_dim=outputs,len_row=rows,len_column=columns)).double()
    old.load_state_dict({key:value for key,value in native.state_dict().items() if key in old.state_dict()})
    if batch==1 and history==1 or batch==100: old.eval();native.eval()
    x=dict(X=torch.randn(batch,history,rows*columns,features,dtype=torch.float64,requires_grad=True))
    if external:
        x['history_features']=torch.randn(batch,history,external,dtype=torch.float64,requires_grad=True)
        x['future_features']=torch.randn(batch,horizon,1,dtype=torch.float64,requires_grad=True)
    other={key:value.detach().clone().requires_grad_(True) for key,value in x.items()}
    sizes=[];hook=native.local_conv1.register_forward_pre_hook(lambda module,args:sizes.append(args[0].shape[0]))
    actual=native(x);hook.remove();expected=reference_forward(old,other,meta)
    if batch==100: assert max(sizes)<=256
    torch.testing.assert_close(actual,expected,rtol=1e-8,atol=1e-9)
    actual.square().mean().backward();expected.square().mean().backward()
    for key in x:
        if other[key].grad is not None: torch.testing.assert_close(x[key].grad,other[key].grad,rtol=1e-6,atol=1e-8)
    for name,value in native.named_parameters():
        assert value.grad is not None,name
        torch.testing.assert_close(value.grad,dict(old.named_parameters())[name].grad,rtol=1e-6,atol=1e-8)
    for name,value in old.named_buffers(): torch.testing.assert_close(native.state_dict()[name],value,rtol=1e-12,atol=1e-12)


def configuration(root,name='run'):
    return dict(model=dict(name='DMVSTNet',params=SMALL),data=dict(dataset='GridTiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),
        input_window=4,output_window=3,pad_training=False,graph=dict(period_steps=4,threshold=.2,line=dict(dimensions=4)),
        features=dict(day_in_week=True,known_future_columns=['holiday'])),
        training=dict(epochs=3,batch_size=5,accumulation_steps=2,scheduler=dict(name='plateau',interval='metric',monitor='val_loss',factor=.5,patience=0)),
        evaluation=dict(batch_size=4),runtime=dict(device='cpu',seed=17,exp_id=name,output_dir=str(root/'runs')))


def test_grid_cells_edges_and_permutation_preserve_predictions():
    meta=metadata();model=DMVSTNet(metadata=meta,input_window=3,output_window=2,**SMALL).double().eval()
    permutation=np.array([3,0,5,1,2,4]);layout={**meta.input_layout,'node_positions':np.asarray(meta.input_layout['node_positions'])[permutation]}
    other=DMVSTNet(metadata=replace(meta,input_layout=layout,static_data={'semantic_embedding':np.asarray(meta.static_data['semantic_embedding'])[permutation]}),input_window=3,output_window=2,**SMALL).double().eval()
    other.load_state_dict({key:value for key,value in model.state_dict().items() if key not in ('node_positions','grid_order','semantic_embedding')},strict=False)
    values=torch.randn(2,3,6,3,dtype=torch.float64)
    torch.testing.assert_close(other(dict(X=values[:,:,permutation])),model(dict(X=values))[:,:,permutation],rtol=1e-12,atol=1e-12)
    with torch.no_grad(): model.fc2.weight.zero_();model.fc2.bias.fill_(1.)
    torch.testing.assert_close(model(dict(X=values)),torch.ones(2,2,6,2,dtype=torch.float64),rtol=0,atol=0)


def test_only_explicit_future_columns_advance_and_targets_are_never_inputs():
    model=DMVSTNet(metadata=metadata(features=3,outputs=1,external=2),input_window=2,output_window=3,**SMALL).double().eval();seen=[]
    def one(self,values): seen.append(values.detach().clone());return values[:,-1,:,:1]+1
    model.predict_one=MethodType(one,model)
    x=torch.arange(36,dtype=torch.float64).reshape(1,2,6,3)
    history=torch.tensor([[[10.,100.],[20.,200.]]],dtype=torch.float64);future=torch.tensor([[[30.],[40.],[50.]]],dtype=torch.float64)
    prediction=model(dict(X=x,history_features=history,future_features=future,y=torch.tensor(float('nan'))))
    torch.testing.assert_close(prediction[:,0],x[:,-1,:,:1]+1)
    for step,values in enumerate(seen):
        torch.testing.assert_close(values[:,-1,:,1:3],x[:,-1,:,1:3],rtol=0,atol=0)
        assert torch.all(values[:,-1,:,4]==200.) and torch.all(values[:,-1,:,3]==20.+step*10)


def test_training_only_semantic_cache_raw_cache_and_all_rng_isolation(tmp_path,monkeypatch):
    folder=grid_fixture(tmp_path/'raw',steps=60);first=make_context(configuration(tmp_path,'first'))
    try:
        before=rng_state();report=initialize_semantic_embedding(first);same(before,rng_state())
        assert report['status']=='miss' and report['fit_steps']==36 and report['profile_shape']==[6,4]
        assert report['line']['optimizer_steps']>0 and report['line']['positive_samples']>0
        vectors=first.model.semantic_embedding.clone();cache=report['cache']['path']
    finally: first.tracker.close()
    module=importlib.import_module('libcity.executor.dmvstnet_train');original=module.fit_semantic_vectors
    def denied(*args,**kwargs): raise AssertionError('semantic refit')
    monkeypatch.setattr(module,'fit_semantic_vectors',denied)
    warm=make_context(configuration(tmp_path,'warm'))
    try:
        assert warm.bundle.split_summary['cache']['status']=='hit' and initialize_semantic_embedding(warm)['status']=='hit'
        torch.testing.assert_close(warm.model.semantic_embedding,vectors,rtol=0,atol=0)
    finally: warm.tracker.close()
    monkeypatch.setattr(module,'fit_semantic_vectors',original)
    path=folder/'GridTiny.grid';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    frame.loc[frame['time']>=times[36],['value_0','value_1','value_2']]+=1000;frame.to_csv(path,index=False)
    future_cfg=configuration(tmp_path,'future');future_cfg['data']['cache']=False
    changed=make_context(future_cfg)
    try:
        assert initialize_semantic_embedding(changed)['status']=='disabled'
        torch.testing.assert_close(changed.model.semantic_embedding,vectors,rtol=0,atol=0)
    finally: changed.tracker.close()


def test_exact_cold_training_without_fastdtw_and_original_nan_zero_targets(tmp_path,monkeypatch):
    folder=grid_fixture(tmp_path/'raw',steps=60);path=folder/'GridTiny.grid';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    frame.loc[(frame['time']==times[50])&(frame['row_id']==0)&(frame['column_id']==0),'value_0']=np.nan;frame.to_csv(path,index=False)
    original=builtins.__import__
    def denied(name,*args,**kwargs):
        if name=='fastdtw' or name.startswith('fastdtw.'): raise AssertionError('FastDTW imported')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',denied)
    cfg=configuration(tmp_path,'exact');cfg['data']['graph']['backend']='exact';cfg['training']['epochs']=1
    cfg['data']['features']=dict(load_external=False,time_in_day=False,day_in_week=False,known_future_columns=[])
    result=run_experiment('train',config=cfg)
    with np.load(result.artifacts['predictions'],allow_pickle=False) as source:
        prediction,truth=source['prediction'],source['truth'];valid=np.isfinite(truth)
        assert np.isnan(truth).any() and np.any(truth==0)
        assert result.metrics['loss']==pytest.approx(np.square(prediction[valid]-truth[valid]).mean(),rel=2e-6)
    info=json.loads(result.artifacts['runtime_info'].read_text())
    assert info['split']['semantic_embedding_preprocessing']['backend']=='exact_numpy_antidiagonal_v1'


def test_pure_forward_static_ownership_no_label_rng_and_missing_vectors():
    meta=metadata();model=DMVSTNet(metadata=meta,input_window=2,output_window=4,**SMALL).double().eval()
    x=torch.randn(3,2,6,3,dtype=torch.float64,requires_grad=True);before=rng_state();actual=model(dict(X=x,y=torch.tensor(float('nan'))))
    same(before,rng_state())
    torch.testing.assert_close(actual,torch.cat([model(dict(X=value)) for value in x.split(1)]),rtol=1e-12,atol=1e-12)
    actual[0].sum().backward();assert torch.count_nonzero(x.grad[1:])==0
    empty=DMVSTNet(metadata=replace(meta,static_data={}),input_window=2,output_window=4,**SMALL)
    with pytest.raises(ValueError,match='not fitted'): empty({})
