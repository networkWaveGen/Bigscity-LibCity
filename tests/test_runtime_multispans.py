"""Source-network and independent mathematical references for native MultiSPANS."""
import ast
import builtins
from copy import deepcopy
import json
import math
from pathlib import Path
import typing

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.executor.multispans_train import initialize_static
from libcity.data.multispans_graph import laplacian_positions, spatial_head_masks
from libcity.model.traffic_flow_prediction.runtime_multispans import MultiSPANS, Attention, PatchEncoder, Decoder, position_table
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import multispans_fixture
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL=dict(embed_dim=16,num_heads=4,num_layers=3,skip_dim=12,conv_kernels=[1,2,3,6],gconv_hop_num=3)


def metadata(nodes=4,features=3,outputs=2,calendar=False):
    graph=np.roll(np.eye(nodes),1,axis=1) if nodes>1 else np.zeros((1,1))
    layout=dict(kind='window',multispans=dict(laplacian_dim=max(1,round(nodes*.5))))
    if calendar:layout['history_features']=dict(steps_per_day=288)
    return DatasetMetadata('Tiny',nodes,features,outputs,graph,input_layout=layout)


def ready(model,meta):
    basis=laplacian_positions(meta.adjacency,model.laplacian_dim)['basis'] if model.needs_laplacian else np.empty(0)
    # A single community is a valid explicit test input; actual Infomap is
    # independently compared with old/modern backends in the component tests.
    mask=spatial_head_masks(meta.adjacency,np.zeros((1,model.nodes),dtype=np.int64),model.heads) if model.needs_community else np.empty(0,dtype=bool)
    model.bind_static(basis,mask)
    return model


def original_module():
    path=Path(__file__).resolve().parents[1]/'libcity/model/traffic_flow_prediction/MultiSPANS.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    definitions=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef))]
    from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
    namespace=dict(math=math,np=np,torch=torch,nn=nn,Tensor=torch.Tensor,Optional=typing.Optional,
        sp=sp,nx=nx,AbstractTrafficStateModel=AbstractTrafficStateModel,getLogger=lambda:None)
    # Only the standard tensor indexing/count primitives used by old centrality;
    # no alternative message-passing or hierarchy implementation is substituted.
    namespace['dense_to_sparse']=lambda values:(values.nonzero().T,values[values!=0])
    namespace['degree']=lambda indices:torch.bincount(indices).to(torch.float32)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


@pytest.mark.parametrize('case',['default','small','skip_residual','no_graph','stride','layernorm','lsa','calendar'])
def test_original_complete_network_every_active_gradient_and_batchnorm(case):
    params={} if case in ('default','calendar') else dict(SMALL)
    steps,horizon=12,3
    if case=='skip_residual':params.update(skip_conv_flag=True,residual_conv_flag=True)
    if case=='no_graph':params.update(conv_if_gc=False)
    if case=='stride':params.update(conv_stride=3);steps,horizon=7,13
    if case=='layernorm':params.update(norm_type='LayerNorm',Tpe_learnable=True)
    if case=='lsa':params.update(att_scale='lsa')
    meta=metadata(calendar=case=='calendar')
    native=ready(MultiSPANS(meta,steps,horizon,att_dropout=0.,ffn_dropout=0.,**params).double(),meta)
    generator=torch.Generator().manual_seed(91)
    with torch.no_grad():
        for name,value in native.named_parameters():
            value.copy_(torch.randn(value.shape,generator=generator,dtype=value.dtype)*.15)
            if name.endswith('.weight') and value.ndim==1:value.add_(1.)
            # Negative/zero learned temperatures expose the source mask bug;
            # those intentional corrections have independent tests below.
            if name.endswith('.scale'):value.fill_(.37)
    namespace=original_module()
    namespace['Infomap_Multi_Mask_Generator']=lambda *args:None
    namespace['Graph_Mask_Generator']=lambda *args:None
    namespace['get_static_multihead_mask']=lambda *args,**kwargs:native.spatial_mask
    namespace['LaplacianPE']._cal_lape=lambda self,graph:native.laplacian_basis
    preset=json.loads((Path(__file__).resolve().parents[1]/'reference/config/model/traffic_state_pred/MultiSPANS.json').read_text())
    config=dict(preset,**params)
    config.update(input_window=steps,output_window=horizon,att_dropout=0.,ffn_dropout=0.,load_external=case=='calendar')
    original=namespace['MultiSPANS'](config,dict(adj_mx=np.array(meta.adjacency),num_nodes=meta.num_nodes,
        feature_dim=meta.feature_dim+(8 if case=='calendar' else 0),output_dim=meta.output_dim)).double()
    copied={}
    root={'road_support','in_degree','out_degree','laplacian_basis','spatial_mask','static_ready'}
    for name,value in native.state_dict().items():
        if name in root:continue
        copied['externalPEencoder.time_embedding.weight' if name=='time_embedding.weight' else name]=value
    result=original.load_state_dict(copied,strict=False)
    allowed={name for name in original.state_dict() if name.startswith('patchencoder.norm.') or
        name.startswith('externalPEencoder.day_embedding.') or case!='calendar' and name.startswith('externalPEencoder.time_embedding.') or
        name.startswith(f'residual_convs.{len(native.STencoders)-1}.')}
    # BatchNorm supplies a missing legacy batch counter itself during loading.
    assert set(result.missing_keys)=={name for name in allowed if not name.endswith('num_batches_tracked')} and not result.unexpected_keys
    source=torch.randn(2,steps,4,3,dtype=torch.float64,requires_grad=True)
    reference=source.detach().clone().requires_grad_(True)
    batch=dict(X=source)
    if case=='calendar':
        slots=(torch.arange(steps)%8)*36
        calendar=torch.stack((torch.zeros_like(slots),slots),-1)[None].expand(2,-1,-1)
        batch['history_features']=calendar
        packed=torch.cat(((slots/288)[None,:,None,None].double().expand(2,-1,4,1),
            F.one_hot(torch.zeros(2,steps,4,dtype=torch.long),7).double()),-1)
        old_batch=dict(X=torch.cat((reference,packed),-1))
    else:old_batch=dict(X=reference)
    actual,expected=native(batch),original(old_batch)
    assert actual.abs().max()>.01
    torch.testing.assert_close(actual,expected,rtol=3e-9,atol=3e-10)
    multiplier=torch.randn(actual.shape,generator=generator,dtype=actual.dtype)
    (actual*multiplier).sum().backward();(expected*multiplier).sum().backward()
    torch.testing.assert_close(source.grad,reference.grad,rtol=3e-7,atol=3e-8)
    old_parameters=dict(original.named_parameters())
    for name,value in native.named_parameters():
        key='externalPEencoder.time_embedding.weight' if name=='time_embedding.weight' else name
        assert value.grad is not None,name
        torch.testing.assert_close(value.grad,old_parameters[key].grad,rtol=3e-7,atol=3e-8)
    assert all(value.grad is None for name,value in old_parameters.items() if name in allowed)
    for name,value in native.named_buffers():
        if name not in root:torch.testing.assert_close(value,original.state_dict()[name],rtol=3e-10,atol=3e-10)


@pytest.mark.parametrize('kind',['S','T'])
@pytest.mark.parametrize('scale',[None,.37,'lsa'])
def test_independent_attention_masks_scale_zero_rows_and_all_gradients(kind,scale):
    module=Attention(kind,8,2,scale,0.).double();reference=deepcopy(module)
    source=[torch.randn(2,3,4,8,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    values=[value.detach().clone().requires_grad_(True) for value in source]
    mask=torch.ones(3,3,2,dtype=torch.bool);mask[0,:,0]=False;mask[1,2,1]=False
    actual=module(*source,mask if kind=='S' else None)
    v,k,q=[layer(value).unflatten(-1,(2,4)) for layer,value in zip((reference.values_proj,reference.keys_proj,reference.queries_proj),values,strict=True)]
    outputs=[]
    for node in range(3):
        times=[]
        for time in range(4):
            heads=[]
            for head in range(2):
                allowed=[index for index in range(3 if kind=='S' else 4) if kind=='T' or mask[node,index,head]]
                if allowed:
                    keys=torch.stack([k[:,index,time,head] if kind=='S' else k[:,node,index,head] for index in allowed],1)
                    tokens=torch.stack([v[:,index,time,head] if kind=='S' else v[:,node,index,head] for index in allowed],1)
                    scores=(q[:,node,time,head,None]*keys).sum(-1)*reference.scale
                    shifted=scores-scores.amax(-1,keepdim=True)
                    weights=shifted.exp()/shifted.exp().sum(-1,keepdim=True)
                    heads.append((weights[...,None]*tokens).sum(1))
                else:heads.append(v[:,node,time,head]*0)
            times.append(torch.cat(heads,-1))
        outputs.append(torch.stack(times,1))
    expected=reference.fc_out(torch.stack(outputs,1))
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    multiplier=torch.randn_like(actual)
    (actual*multiplier).sum().backward();(expected*multiplier).sum().backward()
    for value,old in zip(source,values,strict=True):torch.testing.assert_close(value.grad,old.grad,rtol=1e-10,atol=1e-10)
    for value,old in zip(module.parameters(),reference.parameters(),strict=True):torch.testing.assert_close(value.grad,old.grad,rtol=1e-10,atol=1e-10)


@pytest.mark.parametrize('temperature',[0.,-.5])
def test_learned_temperature_does_not_unmask_excluded_values_or_produce_nan_gradients(temperature):
    module=Attention('S',8,2,'lsa',0.).double()
    with torch.no_grad():module.scale.fill_(temperature)
    source=torch.randn(1,3,2,8,dtype=torch.float64,requires_grad=True)
    mask=torch.zeros(3,3,2,dtype=torch.bool);mask[0,1,1]=True
    prediction,scores,weights=module(source,source,source,mask,collect=True)
    assert torch.count_nonzero(weights[...,0])==0
    assert weights[0,0,1,:,1].tolist()==[1.,1.]
    prediction.sum().backward()
    assert torch.isfinite(source.grad).all() and torch.isfinite(module.scale.grad)


@pytest.mark.parametrize('stride',[1,2,3])
def test_multifilter_padding_and_graph_hops_match_independent_enumeration(stride):
    module=PatchEncoder(2,16,[1,2,3,6],stride,True,3,.3).double()
    reference=deepcopy(module)
    source=torch.randn(2,3,7,2,dtype=torch.float64,requires_grad=True);values=source.detach().clone().requires_grad_(True)
    support=torch.tensor([[.5,.5,0.],[0.,.25,.75],[1.,0.,0.]],dtype=torch.float64)
    actual=module(source,support)
    branches=[]
    for kernel,layer in zip((1,2,3,6),reference.tconvs,strict=True):
        times=[]
        for position in range(0,7,stride):
            indices=[min(6,max(0,position+offset-round((kernel-1)/2))) for offset in range(kernel)]
            times.append(torch.einsum('bnkc,ock->bno',values[:,:,indices],layer.weight)+layer.bias)
        branches.append(torch.stack(times,2))
    hidden=torch.cat(branches,-1);hops=[hidden]
    for _ in range(3):
        propagated=torch.stack([sum(hops[-1][:,origin]*support[origin,destination] for origin in range(3)) for destination in range(3)],1)
        hops.append(.3*hidden+.7*propagated)
    expected=torch.cat(hops,-1).tanh()
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(source.grad,values.grad,rtol=1e-11,atol=1e-11)
    for value,old in zip(module.parameters(),reference.parameters(),strict=True):torch.testing.assert_close(value.grad,old.grad,rtol=1e-11,atol=1e-11)


@pytest.mark.parametrize('steps,horizon',[(12,3),(3,13),(1,7),(4,4)])
def test_decoder_crop_matches_original_transpose_convolution_and_all_gradients(steps,horizon):
    namespace=original_module();old=namespace['depatching_conv'](8,4,2,steps,horizon).double()
    module=Decoder(8,steps,horizon,2).double();module.load_state_dict(old.state_dict(),strict=True)
    source=torch.randn(2,3,steps,8,dtype=torch.float64,requires_grad=True);reference=source.detach().clone().requires_grad_(True)
    actual,expected=module(source),old(reference)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(source.grad,reference.grad,rtol=1e-11,atol=1e-11)
    for value,original in zip(module.parameters(),old.parameters(),strict=True):torch.testing.assert_close(value.grad,original.grad,rtol=1e-11,atol=1e-11)


@pytest.mark.parametrize('kind',[None,'zero','zeros','normal','gauss','uniform','lin1d','exp1d','lin2d','exp2d','sincos'])
def test_position_tables_preserve_old_valid_values_without_initialization_prints(kind,capsys):
    namespace=original_module()
    torch.manual_seed(17);actual=position_table(kind,12,16)
    torch.manual_seed(17);original=namespace['Positional_Encoding'](kind,False,12,16)()
    torch.testing.assert_close(actual,original,rtol=1e-6,atol=1e-7)
    if kind in ('lin2d','exp2d'):assert capsys.readouterr().out
    capsys.readouterr();position_table(kind,12,16);assert not capsys.readouterr().out


@pytest.mark.parametrize('kind',['sincos','lin1d','exp1d','lin2d','exp2d'])
def test_odd_width_and_singleton_positions_are_finite(kind):
    values=position_table(kind,1,1)
    assert values.shape==(1,1) and torch.isfinite(values).all()
    assert torch.isfinite(position_table(kind,5,7)).all()


@pytest.mark.parametrize('nodes,steps,features,outputs,spatial,graph',[(4,7,3,2,'laplacian',True),(1,1,3,2,'laplacian',True),(4,3,1,1,'centrality',False)])
def test_pure_float64_forecasts_labels_batch_independence_and_attention_inspection(nodes,steps,features,outputs,spatial,graph,tmp_path,monkeypatch):
    meta=metadata(nodes,features,outputs);params=dict(SMALL,Satt_pe_type=spatial,conv_if_gc=graph,conv_stride=2)
    model=ready(MultiSPANS(meta,steps,5,**params).double(),meta).eval()
    source=torch.randn(2,steps,nodes,features,dtype=torch.float64,requires_grad=True)
    monkeypatch.chdir(tmp_path);before=torch.get_rng_state().clone()
    actual=model(dict(X=source,y=torch.full((1,),torch.nan)))
    torch.testing.assert_close(actual[:1],model(dict(X=source[:1])),rtol=1e-10,atol=1e-10)
    inspected,maps=model.forward_with_attention(dict(X=source))
    torch.testing.assert_close(actual,inspected,rtol=0,atol=0)
    assert len(maps)==3 and maps[0]['weights'].shape==(2,nodes,nodes,math.ceil(steps/2),4)
    assert list(tmp_path.iterdir())==[] and torch.equal(before,torch.get_rng_state())
    actual.square().sum().backward()
    for name,value in model.named_parameters():assert value.grad is not None and torch.isfinite(value.grad).all(),name


def configuration(root,name='run'):
    return dict(model=dict(name='MultiSPANS',params=dict(SMALL,conv_stride=2,skip_conv_flag=True,residual_conv_flag=True)),
        data=dict(dataset='SpansTiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),output_window=3,
            features=dict(calendar_embedding=True)),training=dict(epochs=3,batch_size=7,optimizer=dict(lr=.001),
            scheduler=dict(name='step',interval='epoch',step_size=1,gamma=.7)),evaluation=dict(batch_size=4),
        runtime=dict(device='cpu',seed=17,output_dir=str(root/'runs'),exp_id=name))


def same(left,right):
    if isinstance(left,torch.Tensor):torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True):same(a,b)
    else:assert left==right


def deny_optional(monkeypatch,*,spectral=False):
    original=builtins.__import__
    def blocked(name,*args,**kwargs):
        if name.split('.')[0] in ('infomap','torch_geometric','einops'):raise AssertionError('Unexpected optional backend: '+name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',blocked)
    if spectral:
        def no_eigen(*args,**kwargs):raise AssertionError('Unexpected spectral refit')
        monkeypatch.setattr(np.linalg,'eigh',no_eigen)


def test_actual_static_fitting_road_ids_calendar_stride_raw_targets_and_disjoint_windows(tmp_path):
    folder=multispans_fixture(tmp_path/'raw')
    times=sorted(pd.read_csv(folder/'SpansTiny.dyna')['time'].unique())
    pd.DataFrame(dict(ext_id=range(len(times)),time=times,weather=np.arange(len(times))*.1)).to_csv(folder/'SpansTiny.ext',index=False)
    cfg=configuration(tmp_path);cfg['data']['features']['load_external']=True
    context=make_context(cfg)
    try:
        before=rng_state();report=initialize_static(context);same(before,rng_state())
        assert report['community']['backend']=='infomap' and report['community']['edges']==3
        assert report['community']['cache']['status']==report['spectral']['cache']['status']=='miss'
        assert report['spectral']['effective_dimensions']==2 and report['spectral']['isolated_nodes']==1
        assert tuple(context.bundle.metadata.info['node_ids'])==(3,71,108,400)
        assert (context.bundle.metadata.feature_dim,context.bundle.metadata.output_dim,context.model.calendar_slots)==(4,2,24)
        ends=[]
        for loader in (context.bundle.train,context.bundle.val,context.bundle.test):
            windows=loader.dataset.windows
            selected={i for start in windows.target_starts for i in range(start,start+3)}
            assert not any(selected&other for other in ends);ends.append(selected)
        dataset=context.bundle.train.dataset;sample=dataset[-1]
        expected=dataset.positions[dataset.windows.target_starts[-1]+dataset.windows.offsets]
        np.testing.assert_array_equal(sample['history_features'],expected)
        slots=sample['history_features'][::2,1]
        assert torch.any(torch.diff(slots)<0) and slots.max()<24
        assert dataset.windows.targets[6,0,0]==0 and 'y_raw' in sample
        context.model.eval()
        captured=[]
        handle=context.model.time_embedding.register_forward_pre_hook(lambda _,args:captured.append(args[0].detach().clone()))
        batch=next(iter(context.bundle.train));actual=context.model(batch)
        torch.testing.assert_close(captured[0],batch['history_features'][:,::2,1],rtol=0,atol=0)
        handle.remove()
        corrupted={**batch,'y':torch.full_like(batch['y'],torch.nan),'future_features':torch.tensor(float('nan'))}
        torch.testing.assert_close(actual,context.model(corrupted),rtol=0,atol=0)
    finally:context.tracker.close()


def test_disabled_community_and_centrality_without_graph_need_no_optional_or_eigen_backend(tmp_path,monkeypatch):
    folder=multispans_fixture(tmp_path/'raw');(folder/'SpansTiny.rel').unlink()
    cfg=configuration(tmp_path);cfg['model']['params'].update(Smask_flag=False,Satt_pe_type='centrality',conv_if_gc=False)
    cfg['data']['graph']=dict(name='none');cfg['training']['epochs']=1
    deny_optional(monkeypatch,spectral=True)
    result=run_experiment('train',config=cfg)
    assert np.isfinite(result.metrics['loss'])
    report=json.loads(result.artifacts['runtime_info'].read_text())['split']['static_graph_preprocessing']
    assert not report['fitting_performed'] and 'community' not in report and 'spectral' not in report
