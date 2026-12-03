"""Independent DTW, semantic probabilities, LINE gradients and initializer isolation."""
import builtins
from datetime import datetime, timedelta
import json
import logging
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libcity.data.bundle import DatasetMetadata
from libcity.data.semantic_graph import periodic_training_profile,exact_dtw,dtw_semantic_graph,line_distributions
from libcity.executor.line_pretraining import negative_nodes,line_objective,fit_line_embeddings
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.model.road_representation.runtime_line import LINE
from libcity.utils.runtime_checkpoint import rng_state


def same(left,right):
    if isinstance(left,torch.Tensor): torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left: same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True): same(a,b)
    else: assert left==right


def clock(length,start='2024-01-03T06:00:00',interval=7200):
    return np.datetime64(start,'ns')+np.arange(length)*np.timedelta64(interval,'s')


def test_physical_profiles_match_independent_calendar_means_and_exclude_future():
    values=np.arange(60,dtype=float).reshape(20,3);values[1,0]=np.nan;values[2,1]=0.
    times=clock(20);profile,counts=periodic_training_profile(values,times,13,7200,4)
    groups=[[[] for _ in range(4)] for _ in range(3)]
    start=datetime(2024,1,3,6);anchor=datetime(1970,1,5)
    for index in range(13):
        phase=int(((start+timedelta(hours=2*index))-anchor).total_seconds()//7200)%4
        for node in range(3):
            if np.isfinite(values[index,node]): groups[node][phase].append(values[index,node])
    np.testing.assert_allclose(profile,[[np.mean(group) for group in node] for node in groups],rtol=0,atol=0)
    np.testing.assert_equal(counts,[[len(group) for group in node] for node in groups])
    changed=values.copy();changed[13:]=np.inf
    other,other_counts=periodic_training_profile(changed,times,13,7200,4)
    np.testing.assert_equal(profile,other);np.testing.assert_equal(counts,other_counts)


def test_default_week_is_anchored_on_monday_for_non_midnight_start():
    times=clock(180);slots=((times-np.datetime64('1970-01-05','ns'))//np.timedelta64(2,'h'))%84
    values=np.stack((slots,slots+100),-1).astype(float)
    profile,counts=periodic_training_profile(values,times,168,7200)
    np.testing.assert_equal(profile,np.stack((np.arange(84),np.arange(84)+100)))
    np.testing.assert_equal(counts,np.full((2,84),2))


@pytest.mark.parametrize('case',['missing_phase','missing_node','infinity','empty_nodes','bad_clock','bad_end','bad_interval','fractional_week','bad_period'])
def test_invalid_training_profile_is_rejected_without_future_filling(case):
    values=np.ones((12,2));times=clock(12);end=8;interval=7200;period=4
    if case=='missing_phase': end=3
    elif case=='missing_node': values[:8,1]=np.nan
    elif case=='infinity': values[0,0]=np.inf
    elif case=='empty_nodes': values=values[:,:0]
    elif case=='bad_clock': times[0]=np.datetime64('NaT')
    elif case=='bad_end': end=True
    elif case=='bad_interval': interval=0
    elif case=='fractional_week': interval=421;period=0
    elif case=='bad_period': period=-1
    with pytest.raises(ValueError): periodic_training_profile(values,times,end,interval,period)


def reference_dtw(left,right):
    # Independent full matrix, unlike the linear-memory antidiagonal implementation.
    cost=np.full((len(left)+1,len(right)+1),np.inf);cost[0,0]=0.
    for i,x in enumerate(left,1):
        for j,y in enumerate(right,1): cost[i,j]=abs(x-y)+min(cost[i-1,j],cost[i,j-1],cost[i-1,j-1])
    return cost[-1,-1]


@pytest.mark.parametrize('lengths',[(1,1),(1,7),(8,1),(4,7),(13,9),(10,10)])
def test_exact_dtw_matches_independent_full_matrix_and_symmetry(lengths):
    rng=np.random.default_rng(17);left=rng.integers(-3,4,lengths[0]);right=rng.integers(-3,4,lengths[1])
    expected=reference_dtw(left,right)
    assert exact_dtw(left,right)==expected and exact_dtw(right,left)==expected


def test_dtw_graph_matches_actual_fastdtw_and_original_similarity_formula():
    backend=pytest.importorskip('fastdtw');from scipy.spatial.distance import euclidean
    profiles=np.array([[0,1,1,3,2,1,0],[1,2,1,3,0,0,1],[4,5,6,5,4,4,3]],dtype=float)
    actual=dtw_semantic_graph(profiles,radius=2,threshold=.2)
    distances=np.array([[backend.fastdtw(x[:,None],y[:,None],radius=2,dist=euclidean)[0] for y in profiles] for x in profiles])
    np.testing.assert_allclose(actual['distance'],distances,rtol=0,atol=0)
    similarity=np.exp(-distances/distances.std())
    np.testing.assert_allclose(actual['similarity'],similarity,rtol=1e-15)
    np.testing.assert_equal(actual['weights'],np.where(similarity>.2,similarity,0.))
    assert actual['backend'].startswith('fastdtw 0.3.4:')


def test_exact_backend_never_imports_optional_fastdtw_and_has_clear_missing_backend_error(monkeypatch):
    original=builtins.__import__;attempted=[]
    def denied(name,*args,**kwargs):
        if name=='fastdtw' or name.startswith('fastdtw.'):
            attempted.append(name);raise ImportError('absent')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',denied)
    profiles=np.array([[0,1,2],[2,1,0]],dtype=float)
    actual=dtw_semantic_graph(profiles,backend='exact',threshold=0.)
    assert not attempted and actual['distance'][0,1]==reference_dtw(*profiles)
    with pytest.raises(ImportError,match='dtw'): dtw_semantic_graph(profiles)
    assert attempted==['fastdtw']


@pytest.mark.parametrize('nodes',[1,3])
def test_constant_profile_graph_has_finite_unit_weights(nodes):
    graph=dtw_semantic_graph(np.zeros((nodes,4)),backend='exact')
    assert graph['scale']==0
    np.testing.assert_equal(graph['weights'],np.ones((nodes,nodes)))
    edges,positive,noise=line_distributions(graph['weights'])
    np.testing.assert_allclose(positive,np.full(nodes*nodes,1/(nodes*nodes)))
    np.testing.assert_allclose(noise,np.full(nodes,1/nodes));assert edges.shape==(2,nodes*nodes)


def test_line_edge_and_degree_power_probabilities_are_independently_normalized():
    weights=np.array([[1.,2.,0.,0.],[0.,1.,4.,0.],[3.,0.,2.,0.],[0.,0.,0.,0.]])
    edges,positive,noise=line_distributions(weights)
    np.testing.assert_equal(edges,np.array([[0,0,1,1,2,2],[0,1,1,2,0,2]]))
    np.testing.assert_allclose(positive,np.array([1,2,1,4,3,2])/13)
    degrees=np.array([3.,5.,5.,0.]);expected=degrees**.75
    np.testing.assert_allclose(noise,expected/expected.sum())
    assert positive.sum()==pytest.approx(1) and noise.sum()==pytest.approx(1) and np.all(positive>0)
    np.testing.assert_equal(line_distributions(weights,0.)[2],np.full(4,.25))
    with pytest.raises(ValueError,match='positive edges'): line_distributions(np.zeros((2,2)))
    with pytest.raises(ValueError,match='nonnegative'): line_distributions(-np.ones((2,2)))


@pytest.mark.parametrize('nodes,count',[(1,5),(2,5),(3,5),(4,0)])
def test_negative_sampling_excludes_endpoints_and_terminates_when_no_candidate(nodes,count):
    sources=torch.zeros(3,dtype=torch.long);targets=torch.full((3,),nodes-1,dtype=torch.long)
    probabilities=torch.arange(1,nodes+1,dtype=torch.float64);probabilities/=probabilities.sum()
    values,valid=negative_nodes(sources,targets,probabilities,count,torch.Generator().manual_seed(17))
    assert values.shape==valid.shape==(3,count)
    if nodes<=2: assert not valid.any()
    elif count:
        assert valid.all() and torch.all(values!=sources[:,None]) and torch.all(values!=targets[:,None])
        if nodes==3: assert torch.all(values==1)


def test_negative_sampling_follows_conditional_degree_distribution():
    values,valid=negative_nodes(torch.zeros(25000,dtype=torch.long),torch.ones(25000,dtype=torch.long),
        torch.tensor([.2,.2,.15,.45],dtype=torch.float64),1,torch.Generator().manual_seed(17))
    assert valid.all() and not torch.any(values<2)
    assert float((values==2).double().mean())==pytest.approx(.25,abs=.012)


@pytest.mark.parametrize('order',[1,2])
@pytest.mark.parametrize('count',[0,2])
def test_line_loss_all_gradients_and_sgd_updates_match_original_kernel(order,count):
    from libcity.model.traffic_demand_prediction.DMVSTNet import Line
    torch.set_num_threads(1);torch.manual_seed(17)
    old=Line(5,4,order).double();new=LINE(metadata=DatasetMetadata('tiny',5),embedding_dim=4,order='first' if order==1 else 'second').double()
    mapping={'embed.node_emb.weight':'nodes_embeddings.weight'}
    if order==2: mapping['embed.context_emb.weight']='contextnodes_embeddings.weight'
    new.load_state_dict({key:old.state_dict()[value] for key,value in mapping.items()})
    optimizers=[torch.optim.SGD(model.parameters(),lr=.025,momentum=.9,nesterov=True) for model in (new,old)]
    for step in range(3):
        sources=torch.tensor([0,1,2]);targets=torch.tensor([1,2,3])
        negatives=torch.tensor([[3,4],[3,4],[0,1]])[:,:count];valid=torch.ones_like(negatives,dtype=torch.bool)
        optimizers[0].zero_grad();optimizers[1].zero_grad()
        actual=line_objective(new,sources,targets,negatives,valid);expected=old(sources,targets,negatives,'cpu')
        torch.testing.assert_close(actual,expected,rtol=1e-14,atol=1e-14)
        actual.backward();expected.backward()
        for key,value in mapping.items(): torch.testing.assert_close(dict(new.named_parameters())[key].grad,dict(old.named_parameters())[value].grad,rtol=1e-13,atol=1e-14)
        for optimizer in optimizers: optimizer.step()
        for key,value in mapping.items(): torch.testing.assert_close(new.state_dict()[key],old.state_dict()[value],rtol=1e-13,atol=1e-14)


@pytest.mark.parametrize('order',[1,2])
def test_complete_line_fit_returns_original_node_or_context_vectors(order):
    from libcity.model.traffic_demand_prediction.DMVSTNet import Line
    weights=np.array([[1.,2.,0.],[0.,1.,3.],[4.,0.,1.]])
    actual,report=fit_line_embeddings(weights,dimensions=4,order=order,negative_samples=2,batch_size=5,epochs=2,seed=17)
    model=Line(3,4,order);generator=torch.Generator().manual_seed(17)
    with torch.no_grad():
        if order==2: model.contextnodes_embeddings.weight.uniform_(-.5/4,.5/4,generator=generator)
        model.nodes_embeddings.weight.uniform_(-.5/4,.5/4,generator=generator)
    edge_list=[(i,j) for i in range(3) for j in range(3) if weights[i,j]>0]
    probabilities=torch.tensor([weights[i,j]/weights.sum() for i,j in edge_list],dtype=torch.float64)
    degrees=weights.sum(1)**.75;noise=torch.from_numpy(degrees/degrees.sum())
    optimizer=torch.optim.SGD(model.parameters(),lr=.025,momentum=.9,nesterov=True)
    for epoch in range(2):
        for start in range(0,len(edge_list),5):
            chosen=torch.multinomial(probabilities,min(5,len(edge_list)-start),replacement=True,generator=generator)
            pairs=torch.tensor([edge_list[int(index)] for index in chosen]);sources,targets=pairs.T
            conditional=noise[None].repeat(len(pairs),1)
            for row,(source,target) in enumerate(pairs): conditional[row,source]=conditional[row,target]=0.
            negative=torch.multinomial(conditional,2,replacement=True,generator=generator)
            optimizer.zero_grad();loss=model(sources,targets,negative,'cpu');loss.backward();optimizer.step()
    np.testing.assert_allclose(actual,model.get_embeddings().numpy(),rtol=1e-6,atol=1e-8)
    assert report['optimizer_steps']==4 and report['positive_samples']==12


@pytest.mark.parametrize('order',[1,2])
def test_impossible_negative_candidates_add_no_loss_or_gradient(order):
    model=LINE(metadata=DatasetMetadata('tiny',2),embedding_dim=4,order='first' if order==1 else 'second').double()
    sources=torch.tensor([0,1]);targets=torch.tensor([1,0])
    negative,valid=negative_nodes(sources,targets,torch.tensor([.5,.5]),5,torch.Generator().manual_seed(17))
    actual=line_objective(model,sources,targets,negative,valid)
    expected=-torch.nn.functional.logsigmoid(model(dict(I=sources,J=targets))).mean()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    left=torch.autograd.grad(actual,tuple(model.parameters()),retain_graph=True)
    right=torch.autograd.grad(expected,tuple(model.parameters()))
    for a,b in zip(left,right,strict=True): torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('order,nodes,count',[(1,3,2),(2,3,2),(2,1,5),(2,2,0)])
def test_line_fit_is_deterministic_preserves_rng_and_keeps_real_tail(order,nodes,count):
    torch.set_num_threads(1);weights=np.ones((nodes,nodes));before=rng_state()
    kwargs=dict(dimensions=4,order=order,negative_samples=count,batch_size=5,epochs=3,seed=17)
    vectors,report=fit_line_embeddings(weights,**kwargs);same(before,rng_state())
    other,other_report=fit_line_embeddings(weights,**kwargs);same(before,rng_state())
    np.testing.assert_equal(vectors,other);assert report==other_report
    assert vectors.shape==(nodes,4) and vectors.dtype==np.float32 and np.isfinite(vectors).all()
    assert report['positive_samples']==nodes*nodes*3 and report['optimizer_steps']==math.ceil(nodes*nodes/5)*3
    assert report['valid_negative_samples']==(nodes*nodes*3*count if nodes>=3 else 0)
    generator=torch.Generator().manual_seed(17)
    initial=torch.empty((nodes,4)).uniform_(-.5/4,.5/4,generator=generator)
    assert not np.array_equal(vectors,initial.numpy()) and report['final_loss']>0


@pytest.mark.parametrize('enabled',[False,True])
def test_cached_initializer_preserves_all_rng_on_build_hit_and_errors(tmp_path,enabled):
    context=SimpleNamespace(directory=tmp_path/'run',bundle=SimpleNamespace(split_summary={}),tracker=SimpleNamespace(logger=logging.getLogger(__name__)))
    data=dict(cache=enabled,data_dir=str(tmp_path),dataset='tiny',cache_dir=str(tmp_path/'cache'),features={},graph={})
    calls=[]
    def consume(): random.random();np.random.random();torch.rand(2)
    def build(): calls.append('build');consume();return dict(vectors=np.ones((2,3),dtype=np.float32))
    def cached(builder=build):
        return cached_preprocessing(context,data,namespace='test-semantic-v1',fields=('vectors',),build=builder)
    before=rng_state();arrays,report=cached();same(before,rng_state())
    assert report['status']==('miss' if enabled else 'disabled')
    arrays,report=cached();same(before,rng_state())
    assert report['status']==('hit' if enabled else 'disabled') and len(calls)==(1 if enabled else 2)
    def failed(*args): consume();raise RuntimeError('preprocessing failure')
    data['cache']=False
    with pytest.raises(RuntimeError,match='preprocessing failure'): cached(builder=failed)
    same(before,rng_state())
    path=preprocessing_report(context,'spatial_embedding_preprocessing',dict(status=report['status']),filename='spatial-embedding.json')
    assert path==context.directory/'training/spatial-embedding.json' and json.loads(path.read_text())==context.bundle.split_summary['spatial_embedding_preprocessing']
