"""Replacement contracts for deleted configuration, batch and checkpoint APIs."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch

from libcity.data.utils import TensorCollator, generate_dataloader_pad
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import task_fixture
from libcity.testing.fixtures import atomic_fixture
from runtime_helpers import make_context
from test_runtime_tasks import configuration


def test_tensor_collation_owns_values_and_padding_keeps_explicit_lengths():
    samples=[([1,2,3,4],np.array([1.,2.])),([8,9],np.array([3.,4.]))]
    before=copy.deepcopy(samples)
    loader=generate_dataloader_pad(samples,samples,samples,{'history':'int','y':'float'},2,0,
                                  pad_item={'history':0},pad_max_len={'history':3},shuffle=False)[0]
    batch=next(iter(loader))
    assert type(batch) is dict and all(isinstance(v,torch.Tensor) for v in batch.values())
    assert batch['history'].tolist()==[[2,3,4],[8,9,0]]
    assert batch['history_lengths'].tolist()==[3,2]
    batch['y'].fill_(99)
    assert samples[0][0]==before[0][0]
    np.testing.assert_array_equal(samples[0][1],before[0][1])
    with pytest.raises(ValueError,match='fields'):
        TensorCollator({'X':'float'})([(1,2)])


def test_native_eta_export_keeps_repeated_users_and_all_tail_trajectories(tmp_path):
    task_fixture(tmp_path/'raw')
    cfg=configuration(tmp_path,'DeepTTE','export')
    cfg['training']['epochs']=1
    cfg['evaluation']={'batch_size':3}
    context=make_context({**cfg,'runtime':{**cfg['runtime'],'exp_id':'inspect'}})
    expected={int(row['sample_id']) for row in context.bundle.test.dataset.rows}
    context.tracker.close()
    result=run_experiment('train',config=cfg)
    records=json.loads(result.artifacts['predictions'].read_text())
    assert {row['sample_id'] for row in records}==expected
    assert len(records)==len(expected)>1
    assert len({row['traj_id'] for row in records})==len(expected)


def test_visualization_cli_uses_explicit_paths_from_outside_source(tmp_path):
    atomic_fixture(tmp_path/'data')
    root=Path(__file__).resolve().parents[1]
    output=tmp_path/'geojson'
    process=subprocess.run([sys.executable,'-B',str(root/'visualize.py'),'--dataset','Tiny',
        '--data-dir',str(tmp_path/'data'),'--output-dir',str(output)],cwd=tmp_path.parent,
        capture_output=True,text=True)
    assert process.returncode==0,process.stderr
    records=json.loads(next(output.glob('*.json')).read_text())
    assert len(records['features'])==3
    assert records['features'][0]['geometry']['coordinates']==[0,0]
