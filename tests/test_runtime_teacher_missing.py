"""Missing supervised labels never become decoder inputs or repaired loss targets."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from libcity.executor.evaluate import ForecastLoss,model_inputs
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import periodic_fixture
from libcity.utils.runtime_checkpoint import rng_state,restore_rng
from runtime_helpers import make_context,tiny_config

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')

PARAMS={
    'DCRNN':dict(rnn_units=4,num_rnn_layers=1,max_diffusion_step=1),
    'Seq2Seq':dict(hidden_size=4,teacher_forcing_ratio=1.),
    'TrafficRNN':dict(hidden_size=4,teacher_forcing_ratio=1.),
    'TrafficLSTM':dict(hidden_size=4,teacher_forcing_ratio=1.),
    'ASTGNN':dict(num_layers=1,d_model=8,nb_head=2,dropout=0.,TE=False),
    'MegaCRN':dict(rnn_units=4,num_layers=1,cheb_k=2,mem_num=5,mem_dim=3),
    'GTS':dict(rnn_units=4,num_rnn_layers=1,max_diffusion_step=1,kernel_size=3,embedding_dim=8),
    'CCRNN':dict(hidden_size=4,n_dim=3,n_rnn_layers=1),
    'STG2Seq':dict(window=2,dim_out=4,ks=2),
    'ToGCN':dict(hidden_size=4,decoder_t=1,teacher_forcing_ratio=1.,num_layers=1,dropout=0.,graph_hidden=4),
}


def configuration(root,model,name='run',epochs=2,scaler='none'):
    config=tiny_config(root,name,epochs=epochs,batch_size=8,shuffle=False)
    config['model']=dict(name=model,params=deepcopy(PARAMS[model]))
    config['data'].update(output_window=3,scaler=dict(name=scaler))
    config['training']['scheduler']=dict(name='step',interval='epoch',step_size=1,gamma=.8)
    if model=='ASTGNN':config['training']['strategy']=dict(fine_tune_epochs=1,fine_tune_lr=.0003)
    return config


def forced_prediction(name,model,inputs,targets):
    if name=='DCRNN':
        model.sampling_threshold=lambda _batches:1.
        return model.forward_with_teacher(inputs,targets,0)
    if name=='MegaCRN':
        model.compute_sampling_threshold=lambda _batches:1.
        return model.forward_with_aux(inputs,targets=targets,batches_seen=0)[0]
    if name=='GTS':return model.forward_with_aux(inputs,targets=targets,teacher_mask=[True,True])[0]
    if name=='CCRNN':return model.forward_with_teacher(inputs,targets,[True,True])
    return model.forward_with_teacher(inputs,targets)


def same(left,right):
    if isinstance(left,torch.Tensor):
        torch.testing.assert_close(left.to_dense() if left.is_sparse else left,right.to_dense() if right.is_sparse else right,rtol=0,atol=0,equal_nan=True)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for name in left:same(left[name],right[name])
    elif isinstance(left,(tuple,list)):
        assert type(left) is type(right) and len(left)==len(right)
        for one,two in zip(left,right,strict=True):same(one,two)
    else:assert left==right


@pytest.mark.parametrize('name',list(PARAMS))
@pytest.mark.parametrize('missing',['partial','whole_first_step'])
def test_all_teacher_paths_have_finite_predictions_and_gradients_without_changing_targets(tmp_path,name,missing):
    periodic_fixture(tmp_path/'raw',name='Tiny',steps=80,nodes=4,features=3,outputs=2,interval_minutes=15)
    context=make_context(configuration(tmp_path,name))
    try:
        model=context.model.train();batch=next(iter(context.bundle.train));inputs=model_inputs(batch,2)
        targets=batch['y'].clone()
        if missing=='partial':targets[:,0,0,0]=torch.nan;targets[:,1,1,1]=torch.nan
        else:targets[:,0]=torch.nan
        targets[:,2,2,0]=0.
        original=targets.clone();raw=targets.clone()
        prediction=forced_prediction(name,model,inputs,targets)
        assert prediction.shape==targets.shape and torch.isfinite(prediction).all()
        loss=ForecastLoss(dict(name='masked_mae',mask_value=0.),context.bundle.scaler,2)
        result=loss(prediction,targets,raw)
        assert result.weight==int((torch.isfinite(raw)&(raw!=0)).sum())
        result.loss.backward()
        assert any(parameter.grad is not None for parameter in model.parameters())
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        same(targets,original);same(raw,original)
    finally:context.tracker.close()


@pytest.mark.parametrize('name',['DCRNN','Seq2Seq','TrafficRNN'])
def test_recurrent_feedback_uses_valid_teacher_components_and_prediction_for_missing_only(tmp_path,name):
    periodic_fixture(tmp_path/'raw',name='Tiny',steps=70,nodes=4,features=3,outputs=2,interval_minutes=15)
    context=make_context(configuration(tmp_path,name))
    try:
        model=context.model.eval();batch=next(iter(context.bundle.train));targets=batch['y'].clone();targets[:,0,0,0]=torch.nan
        seen=[]
        module=model.decoder_model if name=='DCRNN' else model.decoder if name=='Seq2Seq' else model.rnn
        handle=module.register_forward_pre_hook(lambda _module,args:seen.append(args[0].detach().clone()))
        try:prediction=forced_prediction(name,model,model_inputs(batch,2),targets)
        finally:handle.remove()
        if name=='TrafficRNN':actual=seen[1][-1].reshape(len(targets),4,-1)[...,:2]
        else:actual=seen[1].reshape(len(targets),4,2)
        expected=torch.where(torch.isfinite(targets[:,0]),targets[:,0],prediction[:,0])
        torch.testing.assert_close(actual,expected.detach())
        assert torch.isfinite(prediction).all()
    finally:context.tracker.close()


def test_astgnn_teacher_prefix_is_causal_and_preserves_initial_and_finite_zero_values(tmp_path):
    periodic_fixture(tmp_path/'raw',name='Tiny',steps=70,nodes=4,features=3,outputs=2,interval_minutes=15)
    context=make_context(configuration(tmp_path,'ASTGNN'))
    try:
        model=context.model.eval();batch=next(iter(context.bundle.train));targets=batch['y'].clone()
        targets[:,0,0,0]=torch.nan;targets[:,1,0,0]=torch.nan;targets[:,0,1,1]=0.
        original=targets.clone();seen=[]
        handle=model.trg_embed.register_forward_pre_hook(lambda _module,args:seen.append(args[0].detach().clone()))
        try:
            first=model.forward_with_teacher(model_inputs(batch,2),targets)
            changed=targets.clone();changed[:,2]=1e6
            second=model.forward_with_teacher(model_inputs(batch,2),changed)
        finally:handle.remove()
        expected=[batch['X'][:,-1,:,:2]]
        for teacher in targets[:,:-1].unbind(1):expected.append(torch.where(torch.isfinite(teacher),teacher,expected[-1]))
        torch.testing.assert_close(seen[0],torch.stack(expected,2))
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        assert torch.isfinite(first).all();same(targets,original)
    finally:context.tracker.close()


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_feedback_selects_per_component_with_gradients_and_retains_finite_zero(dtype):
    from libcity.model.runtime_teacher import teacher_feedback
    target=torch.tensor([0.,2.,torch.nan,torch.inf],dtype=dtype,requires_grad=True)
    prediction=torch.tensor([5.,6.,7.,8.],dtype=dtype,requires_grad=True)
    result=teacher_feedback(target,prediction)
    torch.testing.assert_close(result,torch.tensor([0.,2.,7.,8.],dtype=dtype))
    result.sum().backward()
    torch.testing.assert_close(target.grad,torch.tensor([1.,1.,0.,0.],dtype=dtype))
    torch.testing.assert_close(prediction.grad,torch.tensor([0.,0.,1.,1.],dtype=dtype))


@pytest.mark.parametrize('name',['DCRNN','Seq2Seq','ASTGNN'])
def test_fully_missing_labels_have_finite_predictions_but_zero_loss_weight(tmp_path,name):
    periodic_fixture(tmp_path/'raw',name='Tiny',steps=70,nodes=4,features=3,outputs=2,interval_minutes=15)
    context=make_context(configuration(tmp_path,name))
    try:
        targets=torch.full_like(next(iter(context.bundle.train))['y'],torch.nan)
        inputs=model_inputs(next(iter(context.bundle.train)),2)
        prediction=forced_prediction(name,context.model.train(),inputs,targets)
        assert torch.isfinite(prediction).all()
        result=ForecastLoss(dict(name='masked_mse',mask_value=0.),context.bundle.scaler,2)(prediction,targets,targets)
        assert result.weight==0 and result.loss==0
        result.loss.backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in context.model.parameters())
        assert torch.isnan(targets).all()
    finally:context.tracker.close()


@pytest.mark.parametrize('name',['DCRNN','Seq2Seq','TrafficRNN','ToGCN'])
def test_missing_pattern_does_not_change_random_draws(name,tmp_path):
    periodic_fixture(tmp_path/'raw',name='Tiny',steps=70,nodes=4,features=3,outputs=2,interval_minutes=15)
    context=make_context(configuration(tmp_path,name))
    try:
        batch=next(iter(context.bundle.train));inputs=model_inputs(batch,2)
        state=rng_state();forced_prediction(name,context.model.eval(),inputs,batch['y']);finite=rng_state()
        restore_rng(state);missing=batch['y'].clone();missing[:,0]=torch.nan
        forced_prediction(name,context.model,inputs,missing);same(rng_state(),finite)
    finally:context.tracker.close()


def missing_atomic_labels(root):
    folder=periodic_fixture(root/'raw',name='Tiny',steps=80,nodes=4,features=3,outputs=2,interval_minutes=15)
    path=folder/'Tiny.dyna';frame=pd.read_csv(path)
    positions=frame.groupby('entity_id',sort=False).cumcount()
    frame.loc[(frame['entity_id']==0)&(positions==15),'value_0']=np.nan
    frame.loc[(frame['entity_id']==1)&(positions==16),'value_1']=np.nan
    frame.to_csv(path,index=False)


def test_missing_atomic_labels_allow_training(tmp_path):
    missing_atomic_labels(tmp_path)
    cfg = configuration(tmp_path, 'DCRNN', 'missing-labels', scaler='standard')
    cfg['training']['epochs'] = 1
    result = run_experiment('train', config=cfg)
    assert np.isfinite(list(result.metrics.values())).all()
    state = torch.load(result.artifacts['last'], weights_only=True)
    assert state['train_state']['optimizer_steps'] > 0
