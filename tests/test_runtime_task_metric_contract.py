"""Reject unsupported aliases before they can silently select another metric."""
from types import SimpleNamespace

import pytest
import torch

from libcity.data.bundle import DatasetMetadata
from libcity.executor.task_evaluation import RankingLoss, evaluate_task


class Fixed(torch.nn.Module):
    def __init__(self,prediction):super().__init__();self.register_buffer('prediction',prediction)
    def forward(self,_batch):return self.prediction


def ranking_case():
    metadata=DatasetMetadata('rank2',info={'location_ids':[10,20,30]},input_layout={'kind':'padded_trajectory'})
    loss=RankingLoss(SimpleNamespace(metadata=metadata),dict(name='nll'))
    prediction=torch.log_softmax(torch.tensor([[9.,8.,7.]]),dim=-1)
    return loss,prediction,[dict(y=torch.tensor([1]))]


def test_rank_two_distinguishes_recall_mrr_and_ndcg():
    loss,prediction,loader=ranking_case()
    result=evaluate_task(Fixed(prediction),loader,device=torch.device('cpu'),loss_fn=loss,
        evaluation=dict(metrics=['Recall@2','MRR@2','NDCG@2'],topk=[2],save_predictions=False))
    assert result.metrics['Recall@2']==1 and result.metrics['MRR@2']==.5
    assert result.metrics['NDCG@2']==pytest.approx(1/torch.log2(torch.tensor(3.)).item())
