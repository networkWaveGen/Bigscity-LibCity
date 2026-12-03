"""Real community backends, independent spectral references and static mask roles."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from libcity.data.multispans_graph import propagation_support, centrality_indices, canonical_subspace, laplacian_positions, canonical_labels, infomap_hierarchy, spatial_head_masks
from libcity.utils.runtime_checkpoint import rng_state


def original_definitions(names):
    path=Path(__file__).resolve().parents[1]/'libcity/model/traffic_flow_prediction/MultiSPANS.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    selected=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names]
    assert {node.name for node in selected}==set(names)
    from infomap import Infomap
    namespace=dict(np=np,torch=torch,nn=torch.nn,Tensor=torch.Tensor,sp=sp,nx=nx,Infomap=Infomap)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


@pytest.mark.parametrize('scale',[1.,1e-200,1e200])
def test_propagation_support_matches_independent_long_double_normalization_and_direction(scale):
    graph=np.array([[2.,1.,0.,0.],[0.,0.,3.,0.],[1.,0.,0.,0.],[0.,0.,0.,0.]])*scale
    original=graph.copy();actual=propagation_support(graph)
    expected=graph.astype(np.longdouble)+np.eye(4,dtype=np.longdouble)
    expected=(expected/expected.sum(axis=1,keepdims=True)).astype(np.float64)
    np.testing.assert_allclose(actual,expected,rtol=2e-15,atol=0.)
    values=np.arange(8).reshape(4,2)
    aggregate=sum(actual[source,:,None]*values[source] for source in range(4))
    reference=np.array([sum(expected[source,destination]*values[source] for source in range(4)) for destination in range(4)])
    np.testing.assert_allclose(aggregate,reference,rtol=2e-15,atol=0.)
    np.testing.assert_array_equal(graph,original)


def test_large_row_sum_and_isolated_degree_keep_finite_support_and_all_nodes():
    graph=np.array([[0.,1e308,1e308,0.],[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
    support=propagation_support(graph)
    np.testing.assert_allclose(support[0],[5e-309,.5,.5,0.],rtol=1e-15,atol=0.)
    np.testing.assert_array_equal(support[1:],np.eye(4)[1:])
    degree=centrality_indices(graph)
    np.testing.assert_array_equal(degree['out_degree'],[2,0,0,0])
    np.testing.assert_array_equal(degree['in_degree'],[0,1,1,0])
    assert degree['in_degree'].dtype==degree['out_degree'].dtype==np.int64


def weighted_graph():
    values=np.random.default_rng(19).uniform(.1,2.,(7,7))
    values=np.maximum(values,values.T);np.fill_diagonal(values,0.)
    return values


@pytest.mark.parametrize('scale',[1.,1e-200,1e200])
def test_nontrivial_spectral_subspace_matches_independent_general_eigendecomposition(scale):
    graph=weighted_graph();result=laplacian_positions(graph*scale,3)
    degree=graph.sum(axis=1);inverse=np.diag(degree**-.5)
    laplacian=np.eye(7)-inverse@graph@inverse
    values,vectors=np.linalg.eig(laplacian);order=np.argsort(values);values=values[order];vectors=vectors[:,order]
    basis=result['basis']
    np.testing.assert_allclose(result['eigenvalues'],values[1:4],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(basis@basis.T,vectors[:,1:4]@vectors[:,1:4].T,rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(laplacian@basis,basis*result['eigenvalues'],rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(basis.T@basis,np.eye(3),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(basis.T@np.sqrt(degree),np.zeros(3),rtol=0,atol=1e-12)
    assert result['diagnostics']['effective_dimensions']==3


def test_valid_connected_legacy_spectral_subspace_is_retained_up_to_basis_orientation():
    graph=weighted_graph();native=laplacian_positions(graph,3)
    legacy=original_definitions({'LaplacianPE'})['LaplacianPE'](3,8)
    reference=legacy._cal_lape(graph).numpy()
    np.testing.assert_allclose(native['basis']@native['basis'].T,reference@reference.T,rtol=2e-6,atol=2e-6)


def test_isolated_rows_and_unavailable_columns_are_padded_instead_of_breaking_linear_shape():
    graph=np.zeros((5,5));graph[0,1]=graph[1,0]=1.
    result=laplacian_positions(graph)
    assert result['basis'].shape==(5,2) and result['diagnostics']['effective_dimensions']==1
    np.testing.assert_allclose(result['eigenvalues'],[2.,0.],rtol=1e-15,atol=1e-15)
    np.testing.assert_array_equal(result['basis'][2:],np.zeros((3,2)))
    np.testing.assert_array_equal(result['basis'][:,1],np.zeros(5))
    assert result['diagnostics']['components']==4 and result['diagnostics']['isolated_nodes']==3


@pytest.mark.parametrize('nodes',[1,2,5])
def test_edgeless_and_singleton_spectral_positions_have_fixed_finite_shapes(nodes):
    result=laplacian_positions(np.zeros((nodes,nodes)))
    assert result['basis'].shape==(nodes,max(1,round(nodes*.5)))
    assert np.count_nonzero(result['basis'])==0 and np.isfinite(result['basis']).all()
    assert result['diagnostics']['components']==nodes and result['diagnostics']['effective_dimensions']==0


def test_disconnected_components_with_extreme_relative_weights_keep_each_real_mode():
    graph=np.zeros((7,7))
    for left,weight in ((0,1.),(2,1e-250),(4,1e250)):graph[left,left+1]=graph[left+1,left]=weight
    result=laplacian_positions(graph,5);basis=result['basis']
    assert result['diagnostics']['components']==4 and result['diagnostics']['effective_dimensions']==3
    np.testing.assert_allclose(result['eigenvalues'],[2.,2.,2.,0.,0.],rtol=1e-15,atol=1e-15)
    np.testing.assert_allclose(basis[:,:3].T@basis[:,:3],np.eye(3),rtol=1e-14,atol=1e-14)
    for index in (0,2,4):assert np.linalg.norm(basis[index:index+2,:3])==pytest.approx(1.)
    np.testing.assert_array_equal(basis[6],np.zeros(5))


def test_self_only_components_have_no_nontrivial_spectral_modes():
    result=laplacian_positions(np.eye(3)*1e300,2)
    np.testing.assert_array_equal(result['basis'],np.zeros((3,2)))
    assert result['diagnostics']['components']==3 and result['diagnostics']['isolated_nodes']==0


def test_directed_road_spectral_view_is_explicit_maximum_without_modifying_input():
    graph=np.array([[0.,2.,0.],[1.,0.,3.],[0.,0.,0.]])
    before=graph.copy();result=laplacian_positions(graph,2)
    expected=laplacian_positions(np.maximum(graph,graph.T),2)
    np.testing.assert_array_equal(result['basis'],expected['basis'])
    np.testing.assert_array_equal(graph,before)
    assert result['diagnostics']['spectral_view']=='maximum_of_road_and_transpose'
    assert result['diagnostics']['isolated_nodes']==0


def test_canonical_subspace_is_independent_of_arbitrary_rotations():
    rng=np.random.default_rng(17);basis=np.linalg.qr(rng.normal(size=(8,3)))[0];rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
    left=canonical_subspace(basis,1e-13);right=canonical_subspace(basis@rotation,1e-13)
    np.testing.assert_allclose(left,right,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(left@left.T,basis@basis.T,rtol=1e-12,atol=1e-12)


def test_repeated_eigenvalue_rotations_do_not_change_cached_position_meaning(monkeypatch):
    graph=nx.to_numpy_array(nx.cycle_graph(6));expected=laplacian_positions(graph,3)
    eigh=np.linalg.eigh
    def rotated(matrix):
        values,vectors=eigh(matrix)
        rotation=np.array([[.6,-.8],[.8,.6]])
        for start in (1,3):vectors[:,start:start+2]=vectors[:,start:start+2]@rotation
        return values,vectors
    monkeypatch.setattr(np.linalg,'eigh',rotated)
    actual=laplacian_positions(graph,3)
    np.testing.assert_allclose(actual['basis'],expected['basis'],rtol=1e-12,atol=1e-12)


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('case',['hierarchical','directed_weighted'])
def test_actual_original_infomap_hierarchy_and_complete_static_mask_roles(case):
    graph=nx.to_numpy_array(nx.ring_of_cliques(12,4)) if case=='hierarchical' else np.array(
        [[0.,1.,0.,0.,0.],[0.,0.,2.,0.,0.],[3.,0.,0.,0.,0.],[0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.]])
    namespace=original_definitions({'Mask_Bias_Generator','Graph_Mask_Generator','Infomap_Multi_Mask_Generator','get_static_multihead_mask'})
    legacy=namespace['Infomap_Multi_Mask_Generator'](len(graph),graph)
    reference=namespace['get_static_multihead_mask'](8,[legacy,namespace['Graph_Mask_Generator'](len(graph),graph)]).numpy()
    result=infomap_hierarchy(graph);actual=spatial_head_masks(graph,result['labels'],8)
    np.testing.assert_array_equal(actual,reference)
    assert result['diagnostics']['backend']=='infomap' and np.isfinite(result['diagnostics']['codelength'])
    if case=='hierarchical':assert result['labels'].shape==(2,48) and result['diagnostics']['modules_per_level']==[6,12]
    else:assert result['labels'].shape[1]==5


@pytest.mark.parametrize('directed',[False,True])
def test_infomap_modern_direct_reference_and_global_rng_are_preserved(directed):
    import infomap
    graph=nx.to_numpy_array(nx.karate_club_graph());network=nx.DiGraph(graph) if directed else nx.Graph(graph)
    expected=infomap.run(network,seed=123,num_trials=20,num_threads=1)
    before=rng_state();actual=infomap_hierarchy(graph,directed=directed);after=rng_state()
    assert before['python']==after['python']
    for name in ('numpy','torch'):
        if isinstance(before[name],dict):
            for key,value in before[name].items():
                if isinstance(value,torch.Tensor):torch.testing.assert_close(value,after[name][key],rtol=0,atol=0)
                else:assert value==after[name][key]
        else:torch.testing.assert_close(before[name],after[name],rtol=0,atol=0)
    assert actual['diagnostics']['codelength']==pytest.approx(expected.codelength,rel=1e-10,abs=1e-10)
    for level,partition in enumerate(actual['labels'],1):
        modules=expected.modules(level=level)
        np.testing.assert_array_equal(partition,canonical_labels(np.array([modules[i] for i in range(len(graph))])))


@pytest.mark.parametrize('scale',[1e-200,1e200])
def test_real_infomap_weights_are_rescaled_without_changing_partition_or_codelength(scale):
    graph=nx.to_numpy_array(nx.ring_of_cliques(12,4));expected=infomap_hierarchy(graph)
    actual=infomap_hierarchy(graph*scale)
    np.testing.assert_array_equal(actual['labels'],expected['labels'])
    assert actual['diagnostics']['codelength']==pytest.approx(expected['diagnostics']['codelength'],abs=1e-12)
    assert actual['diagnostics']['weight_scale']==scale


def test_unrepresentable_edge_dynamic_range_is_rejected_instead_of_dropping_edges():
    graph=np.array([[0.,1e-300],[1e300,0.]])
    with pytest.raises(ValueError,match='dynamic range'):infomap_hierarchy(graph)


def test_independent_hierarchy_road_global_head_enumeration_and_budget():
    labels=np.array([[0,0,0,1],[0,0,1,2]])
    graph=np.array([[0.,1.,0.,0.],[0.,0.,2.,0.],[1.,0.,0.,0.],[0.,0.,0.,0.]])
    actual=spatial_head_masks(graph,labels,6)
    expected=np.array([[[labels[0,i]==labels[0,j],labels[1,i]==labels[1,j],graph[i,j]>0,True,True,True]
                        for j in range(4)] for i in range(4)])
    np.testing.assert_array_equal(actual,expected)
    assert not actual[3,:,2].any() and actual.dtype==bool
    with pytest.raises(ValueError,match='at least one global'):spatial_head_masks(graph,labels,3)


def test_cold_noncommunity_components_and_edgeless_hierarchy_need_no_optional_imports():
    script='''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('infomap','torch_geometric','einops'):raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import numpy as np
from libcity.data.multispans_graph import propagation_support,centrality_indices,laplacian_positions,infomap_hierarchy,spatial_head_masks
graph=np.zeros((1,1))
assert propagation_support(graph).item()==1
assert centrality_indices(graph)['in_degree'].item()==0
assert laplacian_positions(graph)['basis'].shape==(1,1)
result=infomap_hierarchy(graph)
assert result['labels'].shape==(0,1) and result['diagnostics']['backend']=='analytic_edgeless'
assert spatial_head_masks(graph,result['labels'],2).tolist()==[[[False,True]]]
'''
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_cold_actual_infomap_has_no_pyg_or_einops_dependency():
    script='''import builtins,json
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('torch_geometric','einops'):raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import numpy as np
from libcity.data.multispans_graph import infomap_hierarchy
graph=np.zeros((6,6))
for a,b in ((0,1),(1,2),(2,0),(3,4),(4,5),(5,3)):graph[a,b]=graph[b,a]=1
result=infomap_hierarchy(graph)
print(json.dumps(result['labels'].tolist()))
'''
    results=[subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True) for _ in range(2)]
    assert all(result.returncode==0 for result in results),[result.stderr for result in results]
    partitions=[json.loads(result.stdout) for result in results]
    assert partitions[0]==partitions[1]
    np.testing.assert_array_equal(partitions[0],[[0,0,0,1,1,1]])


def test_missing_required_backend_has_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules,'infomap',None)
    with pytest.raises(ImportError,match=r'infomap>=2.16,<3'):
        infomap_hierarchy(np.array([[0.,1.],[1.,0.]]))
