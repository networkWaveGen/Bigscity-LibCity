"""Sparse supports must preserve edge/value pairs on unequal weighted roads."""
import numpy as np
import pytest
import scipy.sparse as sparse
import torch

from libcity.model.traffic_speed_prediction import runtime_dcrnn


@pytest.mark.parametrize('filter_type',['random_walk','dual_random_walk','laplacian'])
def test_weighted_supports_match_independent_dense_graph_formulas(filter_type):
    adjacency=np.array([[0.,.25,1.5,0.,0.],[.75,0.,.1,.9,0.],
        [2.,.3,0.,.7,0.],[.8,1.3,.2,0.,0.],[0.,0.,0.,0.,0.]])
    def walk(graph):
        degree=graph.sum(axis=1,keepdims=True)
        return np.divide(graph,degree,out=np.zeros_like(graph),where=degree!=0).T
    if filter_type=='laplacian':
        graph=np.maximum(adjacency,adjacency.T)
        degree=graph.sum(axis=1)
        inverse=np.divide(1.,np.sqrt(degree),out=np.zeros_like(degree),where=degree!=0)
        laplacian=np.eye(len(graph))-inverse[:,None]*graph*inverse[None,:]
        expected=[2*laplacian/np.linalg.eigvalsh(laplacian).max()-np.eye(len(graph))]
    else:
        expected=[walk(adjacency)]
        if filter_type=='dual_random_walk':expected.append(walk(adjacency.T))
    actual=runtime_dcrnn.supports(adjacency,filter_type)
    assert len(actual)==len(expected)
    probe=torch.arange(15,dtype=torch.float32).reshape(5,3)/7
    for graph,dense in zip(actual,expected,strict=True):
        assert graph.is_coalesced()
        torch.testing.assert_close(graph.to_dense(),torch.tensor(dense,dtype=torch.float32),rtol=2e-6,atol=2e-6)
        torch.testing.assert_close(torch.sparse.mm(graph,probe),torch.tensor(dense,dtype=torch.float32)@probe,rtol=2e-6,atol=2e-6)


def test_unsorted_coo_duplicate_entries_stay_paired_and_sum(monkeypatch):
    matrix=sparse.coo_matrix(([.5,2.,1.25,3.],([2,0,2,1],[0,2,0,1])),shape=(3,3))
    monkeypatch.setattr(runtime_dcrnn,'calculate_random_walk_matrix',lambda _adjacency:matrix)
    actual=runtime_dcrnn.supports(np.zeros((3,3)),'random_walk')[0]
    expected=torch.tensor([[0.,0.,1.75],[0.,3.,0.],[2.,0.,0.]])
    torch.testing.assert_close(actual.to_dense(),expected,rtol=0,atol=0)
