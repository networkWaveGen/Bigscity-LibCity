"""Exact transport objectives, physical periods and true matrix spectral bases."""
import importlib
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import issparse

from libcity.data.dstagnn_graph import (complete_period_indices,day_measure,TransportConstraints,
    balanced_transport,transport_distance,transport_graph,scaled_laplacian,chebyshev_basis)


def clock(steps,minutes=60,start='2024-01-01T00:00'):
    return np.datetime64(start)+np.arange(steps)*np.timedelta64(minutes,'m')


@pytest.mark.parametrize('minutes,offset',[(60,0),(30,2),(5,2)])
def test_complete_utc_periods_use_fixed_sampling_phase_and_only_training_prefix(minutes,offset):
    slots=1440//minutes
    times=clock(4*slots,minutes,start=f'2024-01-03T11:{offset:02d}')
    end=3*slots
    indices,report=complete_period_indices(times,end,minutes*60)
    first=13*60//minutes
    expected=first+np.arange(2*slots).reshape(2,slots)
    np.testing.assert_array_equal(indices,expected)
    assert indices.max()<end and report['complete_periods']==2
    assert report['grid_offset_ns']==offset*60*1_000_000_000
    assert report['discarded_partial_or_missing_observations']==slots
    times[end:]=np.datetime64('NaT','m')
    np.testing.assert_array_equal(complete_period_indices(times,end,minutes*60)[0],indices)


def test_gap_drops_whole_physical_period_without_combining_different_days():
    times=np.delete(clock(48),10)
    indices,report=complete_period_indices(times,len(times),3600)
    np.testing.assert_array_equal(indices,np.arange(23,47)[None])
    assert report['complete_periods']==1 and report['discarded_partial_or_missing_observations']==23


def test_explicit_non_daily_period_and_partial_edges():
    times=clock(17,minutes=7,start='2024-01-01T00:01')
    indices,report=complete_period_indices(times,16,420,period_steps=4)
    for selected in indices:
        assert len(selected)==4
        np.testing.assert_array_equal(np.diff(times[selected]),np.full(3,np.timedelta64(7,'m')))
    assert report['period_steps']==4 and indices.max()<16


@pytest.mark.parametrize('scale',[1.,1e-200,1e200])
def test_day_measures_normalize_mass_and_directions_without_raw_squaring(scale):
    values=np.array([[3.,4.,0.],[0.,0.,0.],[6.,8.,0.],[np.nan,1.,2.]])*scale
    measure=day_measure(values)
    np.testing.assert_allclose(measure.weights,[1/3,2/3],rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(measure.directions,[[.6,.8,0.],[.6,.8,0.]],rtol=1e-14,atol=1e-14)
    assert measure.finite_periods==3 and measure.zero_periods==1


def test_zero_measure_cases_and_missing_period_rejection():
    zero=day_measure(np.zeros((3,4)));positive=day_measure(np.ones((3,4)))
    assert len(zero.weights)==0 and zero.zero_periods==3
    assert transport_distance(zero,zero)==0 and transport_distance(zero,positive)==1
    with pytest.raises(ValueError,match='no complete finite'): day_measure(np.full((3,4),np.nan))
    with pytest.raises(ValueError): day_measure(np.array([[np.inf,1.]]))


@pytest.mark.parametrize('rows,columns',[(2,3),(3,2),(1,7)])
def test_sparse_constraints_match_both_marginals_and_omit_only_redundant_equation(rows,columns):
    cache=TransportConstraints();matrix=cache.get(rows,columns)
    assert issparse(matrix) and matrix.shape==(rows+columns-1,rows*columns)
    assert matrix.nnz==2*rows*columns-rows
    p=np.arange(1,rows+1,dtype=float);p/=p.sum();q=np.arange(1,columns+1,dtype=float);q/=q.sum()
    np.testing.assert_allclose(matrix@np.outer(p,q).ravel(),np.r_[p,q[:-1]],rtol=1e-14,atol=1e-14)
    assert cache.get(rows,columns) is matrix and cache.hits==1


def test_constraint_cache_has_an_entry_budget_and_skips_oversized_matrices():
    cache=TransportConstraints(budget=20)
    cache.get(2,3);cache.get(3,2)
    assert cache.used==19 and len(cache.cache)==2
    cache.get(4,4);assert (4,4) not in cache.cache and cache.used==19
    cache.get(2,4)
    assert len(cache.cache)==1 and (2,4) in cache.cache and cache.used==14 and cache.peak==19
    assert cache.used==sum(value.nnz for value in cache.cache.values())


def test_exact_transport_known_two_by_two_problem_and_zero_mass_pruning():
    cache=TransportConstraints()
    assert balanced_transport([.4,.6],[.7,.3],[[0.,1.],[1.,0.]],cache)==pytest.approx(.3,abs=1e-12)
    assert balanced_transport([.4,0.,.6],[.7,.3,0.],[[0.,1.,2.],[2.,2.,2.],[1.,0.,2.]],cache)==pytest.approx(.3,abs=1e-12)
    assert cache.solves==2 and cache.builds==1 and cache.hits==1


@pytest.mark.parametrize('rows,columns',[(2,3),(3,2),(5,7)])
def test_sparse_highs_optimum_matches_independent_full_dense_marginal_system(rows,columns):
    random=np.random.default_rng(17);p=random.random(rows);p/=p.sum();q=random.random(columns);q/=q.sum()
    cost=random.random((rows,columns))*2
    row_equations=np.kron(np.eye(rows),np.ones((1,columns)))
    column_equations=np.tile(np.eye(columns),(1,rows))
    reference=linprog(cost.ravel(),A_eq=np.vstack((row_equations,column_equations)),b_eq=np.r_[p,q],bounds=(0,None),method='highs')
    assert reference.success
    assert balanced_transport(p,q,cost)==pytest.approx(reference.fun,abs=1e-10)


def test_singleton_and_constant_cost_transport_have_exact_analytic_optima():
    cache=TransportConstraints()
    assert balanced_transport([1.],[.25,.75],[[.1,1.3]],cache)==pytest.approx(1.)
    assert balanced_transport([.25,.75],[1.],[[.1],[1.3]],cache)==pytest.approx(1.)
    assert balanced_transport([.4,.6],[.2,.8],np.ones((2,2))*.75,cache)==.75
    assert cache.solves==0 and cache.builds==0


@pytest.mark.parametrize('failure',['failed','bad_coupling'])
def test_failed_or_infeasible_solver_result_has_a_clear_error(monkeypatch,failure):
    result=SimpleNamespace(success=False,fun=None,status=2,message='infeasible') if failure=='failed' else SimpleNamespace(success=True,fun=.3,x=np.zeros(4))
    monkeypatch.setattr('scipy.optimize.linprog',lambda *args,**kwargs:result)
    with pytest.raises(ValueError,match='LP failed' if failure=='failed' else 'invalid coupling'):
        balanced_transport([.4,.6],[.7,.3],[[0.,1.],[1.,0.]])


def test_original_nonzero_graphs_exact_objective_topology_binary_relevance_and_future_isolation():
    legacy=importlib.import_module('libcity.data.dataset.dataset_subclass.dstagnn_dataset')
    values=np.random.default_rng(29).uniform(.2,4.,(16,4));times=clock(16,minutes=360)
    original=legacy.DSTAGNNDataset.gen_ag_adj(SimpleNamespace(period=4,sparsity=.5,train_rate=.75),values[...,None])
    before=(random.getstate(),np.random.get_state())
    actual=transport_graph(values,times,12,21600,period_steps=4,sparsity=.5)
    assert random.getstate()==before[0]
    after=np.random.get_state();np.testing.assert_array_equal(after[1],before[1][1]);assert after[2:]==before[1][2:]
    np.testing.assert_array_equal(actual['adjacency'],original[0]);np.testing.assert_array_equal(actual['relevance'],original[1])
    assert actual['diagnostics']['lp_solves']==6 and actual['diagnostics']['constraint_builds']==1
    assert actual['diagnostics']['constraint_cache_hits']==5
    changed=values.copy();changed[12:]=np.inf;times[12:]=np.datetime64('NaT','m')
    second=transport_graph(changed,times,12,21600,period_steps=4,sparsity=.5)
    np.testing.assert_array_equal(actual['similarity'],second['similarity'])


@pytest.mark.parametrize('nodes',[1,2,4])
def test_default_small_graph_keeps_floor_sparsity_zero_and_has_finite_relevance(nodes):
    values=np.zeros((48,nodes));actual=transport_graph(values,clock(48),36,3600)
    np.testing.assert_array_equal(actual['adjacency'],np.zeros((nodes,nodes)))
    np.testing.assert_array_equal(actual['relevance'],np.eye(nodes))
    assert actual['diagnostics']['selected_per_row']==0 and actual['diagnostics']['lp_solves']==0


def test_signed_opposite_measures_preserve_binary_relevance_zero_mean_limit():
    values=np.array([[1.,-1.],[2.,-2.],[1.,-1.],[2.,-2.]])
    actual=transport_graph(values,clock(4,minutes=720),4,43200,sparsity=.5)
    np.testing.assert_allclose(actual['similarity'],[[0.,-1.],[-1.,0.]],rtol=0,atol=1e-14)
    np.testing.assert_array_equal(actual['adjacency'],np.eye(2))
    np.testing.assert_array_equal(actual['relevance'],np.eye(2))


@pytest.mark.parametrize('zero_day',[False,True])
def test_missing_node_periods_and_zero_mass_days_have_separate_counts(zero_day):
    values=np.random.default_rng(17).uniform(.1,5.,(80,2));values[25,0]=np.nan
    if zero_day: values[48:72,1]=0.
    original=values.copy();result=transport_graph(values,clock(80),72,3600,sparsity=.5)
    report=result['diagnostics']
    assert report['complete_periods']==3 and report['finite_periods']==[2,3]
    assert report['positive_mass_periods']==[2,2 if zero_day else 3]
    assert report['zero_periods']==[0,1 if zero_day else 0]
    assert report['lp_solves']==1 and np.isfinite(result['similarity']).all()
    np.testing.assert_array_equal(values,original)


def test_zero_versus_nonzero_ties_keep_stable_original_self_candidate_rule():
    values=np.ones((48,2));values[:,0]=0.
    result=transport_graph(values,clock(48),36,3600,sparsity=.5)
    np.testing.assert_array_equal(result['similarity'],np.zeros((2,2)))
    np.testing.assert_array_equal(result['adjacency'],[[1.,0.],[1.,0.]])
    np.testing.assert_array_equal(result['relevance'],np.eye(2))


@pytest.mark.parametrize('scale',[1.,1e-200,1e200])
def test_matrix_chebyshev_matches_independent_spectral_polynomials_with_large_self_weights(scale):
    graph=np.array([[0.,1.,.3],[1.,0.,2.],[.3,2.,0.]])
    laplacian=np.diag(graph.sum(1))-graph;values,vectors=np.linalg.eigh(laplacian)
    scaled_values=2*values/values.max()-1
    reference=[]
    for order in range(5):
        coefficients=np.zeros(order+1);coefficients[-1]=1
        reference.append((vectors*np.polynomial.chebyshev.chebval(scaled_values,coefficients))@vectors.T)
    supplied=graph*scale;np.fill_diagonal(supplied,1e300)
    np.testing.assert_allclose(chebyshev_basis(supplied,5),reference,rtol=1e-11,atol=1e-11)


def test_true_matrix_recurrence_reaches_two_hop_neighbor_and_supports_order_one():
    graph=np.array([[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]])
    scaled=scaled_laplacian(graph);basis=chebyshev_basis(graph,3)
    assert basis[2,0,2]!=0
    hadamard=2*scaled*scaled-np.eye(3);assert hadamard[0,2]==0
    np.testing.assert_array_equal(chebyshev_basis(graph,1),np.eye(3)[None])


@pytest.mark.parametrize('nodes',[1,3])
def test_zero_laplacian_has_finite_alternating_identity_polynomials(nodes):
    identity=np.eye(nodes)
    np.testing.assert_array_equal(chebyshev_basis(identity*1e300,5),np.stack([identity*(-1)**index for index in range(5)]))


def test_analytic_graph_usage_does_not_import_scipy_optimizer():
    script='''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name=='scipy.optimize' or name.startswith('scipy.optimize.'): raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import numpy as np
from libcity.data.dstagnn_graph import transport_graph,chebyshev_basis
clock=np.datetime64('2024-01-01')+np.arange(24)*np.timedelta64(1,'h')
values=np.ones((24,2))
result=transport_graph(values,clock,24,3600,sparsity=.5)
assert result['diagnostics']['lp_solves']==0
assert np.isfinite(chebyshev_basis(result['adjacency'],3)).all()
'''
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
