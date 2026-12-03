"""FOGS preprocessing formulas, original constrained walks and real skip-gram."""
import importlib
import json
import random
import subprocess
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import torch

from libcity.data.fogs_graph import (training_profiles,trend_baseline,temporal_similarity,
    top_neighbours,learned_similarity,fused_adjacency,FOGSWalkCorpus,daily_baseline_lookup,baseline_from_history)
from libcity.data.walk_graph import walk_metadata_from_adjacency
from libcity.executor.gman_train import fit_spatial_vectors
from libcity.executor.walk_training import stable_token_hash


def same_rng(left,right):
    if isinstance(left,torch.Tensor): torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,np.ndarray): np.testing.assert_array_equal(left,right)
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True): same_rng(a,b)
    else: assert left==right


def clock(steps,minutes=60,start='2024-01-03T00:00'):
    return np.datetime64(start)+np.arange(steps)*np.timedelta64(minutes,'m')


@pytest.mark.parametrize('minutes',[5,30,60])
def test_physical_weekday_profile_nonzero_means_empty_phases_and_future_isolation(minutes):
    slots=1440//minutes;steps=7*slots+3
    raw=np.arange(steps*3*2,dtype=np.float64).reshape(steps,3,2)+1
    raw[0,0,0]=0.;raw[1,1,1]=np.nan;raw[2,2,0]=0.
    end=steps-1;times=clock(steps,minutes)
    actual,daily,report=training_profiles(raw,times,end,minutes*60)
    total=np.zeros((3,7*slots,2));count=np.zeros_like(total)
    origin=np.datetime64('1970-01-05T00:00')
    for step in range(end):
        phase=int((times[step]-origin)//np.timedelta64(minutes,'m'))%(7*slots)
        for node in range(3):
            for feature in range(2):
                value=raw[step,node,feature]
                if np.isfinite(value) and value!=0:
                    total[node,phase,feature]+=value;count[node,phase,feature]+=1
    expected=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_allclose(daily,expected.reshape(3,7,slots,2).mean(1),rtol=1e-14,atol=1e-14)
    changed=raw.copy();changed[end:]=np.inf
    again,after,_=training_profiles(changed,times,end,minutes*60)
    np.testing.assert_array_equal(actual,again);np.testing.assert_array_equal(daily,after)
    assert report['observed_nonzero_values']==np.count_nonzero(np.isfinite(raw[:end])&(raw[:end]!=0))
    assert report['fit_steps']==end and report['slots_per_day']==slots
    assert actual.shape==(3,7*slots,2) and report['empty_node_phase_targets']>0


def test_baseline_latest_measurement_actual_previous_phase_and_constant_are_nonmutating():
    history=np.array([[[2.,0.],[0.,0.]],[[0.,0.],[0.,0.]],[[0.,0.],[0.,np.nan]]])
    daily=np.zeros((2,6,2));daily[0,1,1]=14.;daily[1,0,0]=21.;daily[1,5,1]=999.
    original=history.copy();prior=daily.copy()
    result=trend_baseline(history,daily,3,constant=5.)
    np.testing.assert_array_equal(result,[[2.,14.],[21.,5.]])
    np.testing.assert_array_equal(history,original);np.testing.assert_array_equal(daily,prior)
    assert np.isfinite(result).all() and np.all(result!=0)


@pytest.mark.parametrize('nodes,slots',[(1,24),(4,288)])
def test_precomputed_baseline_lookup_matches_independent_phase_search_for_every_slot(nodes,slots):
    random=np.random.default_rng(17)
    daily=random.integers(-3,4,(nodes,slots,2)).astype(float);daily[:,:4]=0.
    history=random.integers(-2,3,(5,nodes,2)).astype(float);history[:,0,0]=0.;history[0,0,1]=np.nan
    lookup=daily_baseline_lookup(daily,5.)
    for slot in range(slots):
        expected=np.full((nodes,2),5.)
        for node in range(nodes):
            for target in range(2):
                observed=[value for value in history[:,node,target] if np.isfinite(value) and value!=0]
                prior=[value for value in daily[node,:slot+1,target] if value!=0]
                expected[node,target]=observed[-1] if observed else prior[-1] if prior else 5.
        np.testing.assert_array_equal(baseline_from_history(history,lookup[:,slot]),expected)
        np.testing.assert_array_equal(trend_baseline(history,daily,slot,5.),expected)


@pytest.mark.parametrize('scale',[1.,1e-200,1e200])
def test_temporal_gaussian_matches_original_nondegenerate_formula_at_different_scales(scale):
    values=np.array([[0.,1.,2.],[3.,7.,4.],[8.,2.,9.],[10.,11.,1.]])
    distance=np.linalg.norm(values[:,None]-values[None,:],axis=-1)
    off=distance[~np.eye(4,dtype=bool)];expected=np.exp(-np.square(distance/off.std()));np.fill_diagonal(expected,0.)
    np.testing.assert_allclose(temporal_similarity(values*scale),expected,rtol=1e-12,atol=1e-14)


def test_temporal_gaussian_identical_constant_positive_distance_and_single_node():
    np.testing.assert_array_equal(temporal_similarity(np.ones((3,4))),np.ones((3,3))-np.eye(3))
    np.testing.assert_array_equal(temporal_similarity(np.array([[0.],[2.]])),np.zeros((2,2)))
    np.testing.assert_array_equal(temporal_similarity(np.ones((1,5))),np.zeros((1,1)))


@pytest.mark.parametrize('directed',[True,False])
def test_top_neighbours_exclude_self_and_break_ties_by_node_order(directed):
    values=np.array([[10.,2.,2.],[1.,10.,3.],[1.,1.,10.]])
    expected=np.array([[False,True,False],[False,False,True],[True,False,False]])
    actual=top_neighbours(values,1,directed=directed)
    np.testing.assert_array_equal(actual,expected if directed else expected|expected.T)
    assert not np.diag(actual).any()
    np.testing.assert_array_equal(top_neighbours(np.ones((1,1)),99,directed=directed),[[False]])
    np.testing.assert_array_equal(top_neighbours(values,0,directed=directed),np.zeros((3,3),dtype=bool))


@pytest.mark.parametrize('directed',[True,False])
def test_learned_graph_shifted_cosine_topk_normalization_zero_vectors(directed):
    vectors=np.array([[1.,0.],[0.,1.],[1.,1.],[0.,0.]])
    similarity=np.zeros((4,4))
    for row in range(4):
        for column in range(4):
            if row!=column and np.linalg.norm(vectors[row])*np.linalg.norm(vectors[column]):
                similarity[row,column]=.5+.5*np.dot(vectors[row],vectors[column])/(np.linalg.norm(vectors[row])*np.linalg.norm(vectors[column]))
    expected=np.zeros_like(similarity)
    for row in range(4):
        indices=sorted((column for column in range(4) if column!=row),key=lambda column:(-similarity[row,column],column))[:2]
        total=sum(similarity[row,column] for column in indices)
        if total:
            for column in indices: expected[row,column]=similarity[row,column]/total
    if not directed: expected=np.maximum(expected,expected.T)
    np.testing.assert_allclose(learned_similarity(vectors,2,directed=directed),expected,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(learned_similarity(vectors*1e200,2,directed=directed),expected,rtol=1e-14,atol=1e-14)
    assert not expected[3].any() if directed else True


def test_four_frame_fusion_exact_blocks_and_directed_learned_orientation():
    spatial=np.array([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]])
    learned=np.array([[0.,.2,.8],[.3,0.,.7],[.4,.6,0.]])
    actual=fused_adjacency(spatial,learned);expected=np.zeros((12,12))
    for left in range(4):
        for right in range(4):
            if left==right: block=spatial if left in (1,2) else learned
            elif {left,right}=={0,3}: block=learned
            else: block=np.eye(3)
            expected[3*left:3*(left+1),3*right:3*(right+1)]=block
    np.fill_diagonal(expected,1.)
    np.testing.assert_array_equal(actual,expected)
    assert not np.array_equal(actual,actual.T)


@pytest.mark.parametrize('directed,retries,p,q',[(False,20,1.,1.),(True,20,2.,.5),(True,0,.5,2.),(False,1,3.,.25)])
def test_original_temporally_biased_walks_match_draw_for_draw(directed,retries,p,q,monkeypatch):
    legacy=importlib.import_module('libcity.data.dataset.dataset_subclass.fogs_dataset')
    adjacency=np.array([[0.,2.,1.,0.],[0.,0.,3.,0.],[4.,1.,0.,1.],[0.,0.,0.,0.]])
    if not directed: adjacency=np.maximum(adjacency,adjacency.T)
    meta=walk_metadata_from_adjacency(adjacency,[100,105,900,700])
    temporal=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],dtype=bool)
    options=dict(num_walks=3,walk_length=15,seed=17,p=p,q=q,retries=retries)
    actual=FOGSWalkCorpus(meta,temporal,**options)
    graph=nx.DiGraph();graph.add_nodes_from(range(4))
    for left,right in zip(*np.nonzero(adjacency)): graph.add_edge(int(left),int(right),weight=float(adjacency[left,right]))
    original=legacy.TraGraph(graph,temporal,directed,p,q,thres=retries);original.preprocess_transition_probs()
    python=random.Random(17);numpy=np.random.RandomState(17)
    monkeypatch.setattr(legacy,'random',SimpleNamespace(shuffle=python.shuffle))
    def draw(aliases,threshold):
        index=int(numpy.rand()*len(aliases));return index if numpy.rand()<threshold[index] else int(aliases[index])
    monkeypatch.setattr(legacy,'alias_draw',draw)
    expected=[[str(node) for node in walk] for walk in original.simulate_walks(3,15)]
    assert list(actual)==expected and list(actual)==expected


def test_walk_retries_and_second_order_cache_are_bounded_and_all_isolates_remain():
    graph=np.ones((7,7))-np.eye(7);graph[-1]=0.;graph[:,-1]=0.
    meta=walk_metadata_from_adjacency(graph,list(range(7)))
    corpus=FOGSWalkCorpus(meta,np.zeros((7,7),dtype=bool),retries=20,num_walks=4,walk_length=30,seed=4,p=2.,q=.5,cache_budget=10)
    before=(random.getstate(),np.random.get_state(),torch.get_rng_state())
    walks=list(corpus);same_rng(before,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
    assert len(walks)==28 and sum(walk==['6'] for walk in walks)==4
    assert max(map(len,walks))==30 and corpus.cache_size<=10
    assert sum(len(table[0]) for table in corpus.cache.values())==corpus.cache_size


def test_actual_temporal_corpus_skipgram_vectors_match_direct_backend():
    from gensim.models import Word2Vec
    graph=np.array([[0.,1.,1.,0.],[1.,0.,2.,0.],[1.,2.,0.,0.],[0.,0.,0.,0.]])
    meta=walk_metadata_from_adjacency(graph,[10,100,9,700])
    temporal=top_neighbours(np.ones((4,4)),1,directed=False)
    options=dict(dimensions=4,window_size=2,workers=1,epochs=3,subsample=0.,num_walks=4,walk_length=8,p=2.,q=.5)
    def corpus(): return FOGSWalkCorpus(meta,temporal,retries=20,num_walks=4,walk_length=8,seed=17,p=2.,q=.5)
    actual=fit_spatial_vectors(meta,options,17,corpus=corpus(),label='FOGS')
    backend=Word2Vec(vector_size=4,window=2,min_count=0,sg=1,hs=0,negative=5,workers=1,epochs=3,sample=0.,
        seed=17,hashfxn=stable_token_hash,alpha=.025,min_alpha=.0001,shrink_windows=True,batch_words=10000)
    backend.build_vocab(corpus());backend.train(corpus(),total_examples=backend.corpus_count,epochs=3)
    expected=np.stack([backend.wv[str(index)] for index in range(4)])
    np.testing.assert_array_equal(actual['vectors'],expected)
    diagnostics=json.loads(str(actual['diagnostics'].item()))
    assert diagnostics['trained_words']>0 and diagnostics['isolated_nodes']==1
    assert actual['vectors'].shape==(4,4) and np.isfinite(actual['vectors']).all()


def test_cold_profile_graph_and_walk_usage_does_not_import_gensim_or_legacy_dataset():
    script='''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('gensim','torchtext','dgl','ray') or name.endswith('fogs_dataset'): raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import numpy as np
from libcity.data.fogs_graph import training_profiles,temporal_similarity,top_neighbours,FOGSWalkCorpus
from libcity.data.walk_graph import walk_metadata_from_adjacency
history=np.arange(24*2,dtype=float).reshape(24,2,1)+1
clock=np.datetime64('2024-01-01')+np.arange(24)*np.timedelta64(1,'h')
profile,daily,_=training_profiles(history,clock,20,3600)
support=top_neighbours(temporal_similarity(profile[...,0]),1,directed=False)
meta=walk_metadata_from_adjacency(np.array([[0.,1.],[1.,0.]]),[100,900])
walks=list(FOGSWalkCorpus(meta,support,num_walks=2,walk_length=4,seed=1))
assert len(walks)==4 and daily.shape==(2,24,1)
'''
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
