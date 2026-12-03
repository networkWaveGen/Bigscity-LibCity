import json
import numpy as np
import pytest
import torch

from libcity.config.runtime import load_config
from libcity.executor.train import train_loop
from libcity.model.runtime_registry import model_spec,resolve
from libcity.pipeline.experiment import run_experiment
from runtime_fixtures import task_fixture,atomic_fixture
from runtime_helpers import make_context,tiny_config


def configuration(root,name,exp='train'):
    params={'RNN':dict(hidden_size=8,loc_emb_size=4,tim_emb_size=3,dropout_p=.1),
            'DeepTTE':dict(hidden_size=8,num_filter=4,final_fc_size=8,num_final_fcs=1),
            'LINE':dict(embedding_dim=4)}[name]
    return dict(data=dict(dataset='TaskTiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache')),
        model=dict(name=name,params=params),training=dict(epochs=2,batch_size=3,shuffle=True),
        runtime=dict(device='cpu',seed=17,exp_id=exp,output_dir=str(root/'runs')))


@pytest.mark.parametrize('name',['RNN','DeepTTE','LINE'])
def test_atomic_task_train_independent_evaluate_and_label_free_forward(tmp_path,name,monkeypatch):
    task_fixture(tmp_path/'raw')
    cfg=configuration(tmp_path,name)
    context=make_context({**cfg,'runtime':{**cfg['runtime'],'exp_id':'inspect'}})
    batch=next(iter(context.bundle.test))
    inputs=context.loss_fn.inputs(batch)
    assert not {'y','y_raw','local_y_raw'}&inputs.keys()
    context.model.eval()
    prediction=context.model(inputs)
    assert isinstance(prediction,torch.Tensor) and torch.isfinite(prediction).all()
    assert not any(hasattr(module,key) for module in context.model.modules() for key in ('device','scaler','_scaler','_logger'))
    context.tracker.close()
    result=run_experiment('train',config=cfg)
    # Evaluation must not instantiate an optimizer or a training metric writer.
    import libcity.pipeline.experiment as pipeline
    def forbidden(*a,**kw):
        raise AssertionError('Evaluation attempted training construction')
    monkeypatch.setattr(pipeline,'build_context',forbidden)
    independent=run_experiment('evaluate',config=cfg,checkpoint=result.artifacts['best'],overrides={'runtime':{'exp_id':'eval'}})
    for metric,value in independent.metrics.items():
        assert value==pytest.approx(result.metrics[metric],rel=1e-7)
    assert not (tmp_path/'runs/eval/metrics.jsonl').exists()
    if name=='RNN':
        records=json.loads(independent.artifacts['predictions'].read_text())
        assert records and all(len(row['prediction'])==8 for row in records)
        assert context.config['training']['direction']=='max'
        best=torch.load(result.artifacts['last'],weights_only=True)
        assert best['early_stopper']['best']==max(json.loads(line)['val_Recall@1'] for line in (tmp_path/'runs/train/metrics.jsonl').read_text().splitlines())
    elif name=='DeepTTE':
        records=json.loads(independent.artifacts['predictions'].read_text())
        assert records and all(row['truth_seconds']>100 for row in records)
        assert context.bundle.split_summary['duration_unit']=='seconds'
    else:
        embedding=np.load(independent.artifacts['embeddings'],allow_pickle=False)
        assert embedding.shape==(8,4) and np.isfinite(embedding).all()
        assert json.loads(independent.artifacts['node_ids'].read_text())==list(range(10,18))




