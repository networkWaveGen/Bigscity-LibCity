"""Causal FOGS windows, original-scale baselines and explicit forecast units."""
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader

from libcity.data.calendar_bundle import calendar_positions
from libcity.data.fogs_graph import training_profiles,daily_baseline_lookup,baseline_from_history
from libcity.data.timeline import boundaries
from libcity.data.traffic_bundle import prepare_finite_traffic
from libcity.data.walk_graph import walk_metadata_from_adjacency
from libcity.utils.normalization import NoneScaler


class FOGSWindows(Dataset):
    def __init__(self,windows,positions,daily,weekly,constant,mode,fallback):
        self.windows,self.positions,self.daily,self.weekly=windows,positions,daily,weekly
        self.constant,self.mode,self.fallback=constant,mode,fallback

    def __len__(self): return len(self.windows)

    def __getitem__(self,index):
        sample=self.windows[index]
        start=self.windows.target_starts[index]
        indices=start+self.windows.offsets
        base=baseline_from_history(self.windows.targets[indices],self.fallback[:,self.positions[indices[-1],1]])
        sample['X'][-1,:,:self.windows.output_dim]=torch.as_tensor(self.windows.scaler.transform(base),dtype=torch.float32)
        sample['history_features']=torch.tensor(base,dtype=torch.float32)
        sample['future_features']=torch.from_numpy(self.positions[start:start+self.windows.horizon,1:].copy())
        if self.mode=='trend': sample['y']=sample['y_raw']
        return sample


def prepare_fogs(data,training,evaluation,seed,logger=None):
    graph={key:data['graph'][key] for key in ('name','symmetric','self_loops')}
    bundle=prepare_finite_traffic({**data,'graph':graph},training,evaluation,seed,logger)
    meta=bundle.metadata;windows=bundle.train.dataset
    interval=meta.info.get('time_intervals',300);positions=calendar_positions(windows.clock,interval)
    end=int(boundaries(len(windows.clock),data['split'],windows.clock)[0])
    weekly,daily,report=training_profiles(windows.targets,windows.clock,end,interval)
    daily=daily.astype(np.float32)
    fallback=daily_baseline_lookup(daily,data['baseline']['constant'])
    if data['graph']['channel']>=meta.output_dim:
        raise ValueError('FOGS graph channel must select a leading raw target observation')
    walk=walk_metadata_from_adjacency(meta.adjacency,meta.info['node_ids'],meta.name)
    input_scaler=dict(name=type(bundle.scaler).__name__,state=dict(vars(bundle.scaler)))
    descriptor=dict(target_mode=data['target_mode'],slots_per_day=86400//interval,
        profile=dict(algorithm='UTC_train_nonzero_weekday_mean_v1',daily_average='seven_weekday_means',fit_end_exclusive=str(windows.clock[end])),
        baseline=dict(data['baseline']),input_scaler=input_scaler,
        roads=dict(node_ids=list(meta.info['node_ids']),edge_index=walk.info['edge_index'],edge_weights=walk.info['edge_weights']),
        graph_parameters=dict(data['graph']))
    bundle.metadata=replace(meta,static_data={**meta.static_data,'baseline_profile':daily},
        input_layout={**meta.input_layout,'fogs':descriptor,
            'history_features':dict(kind='raw_nonzero_trend_baseline',axes=['node','target']),
            'future_features':dict(kind='UTC_time_slot',columns=['time_slot'],steps_per_day=86400//interval)})
    for name in ('train','val','test'):
        loader=getattr(bundle,name)
        dataset=FOGSWindows(loader.dataset,positions,daily,weekly,data['baseline']['constant'],data['target_mode'],fallback)
        setattr(bundle,name,DataLoader(dataset,batch_size=loader.batch_size,num_workers=loader.num_workers,
            shuffle=training['shuffle'] if name=='train' else False,generator=loader.generator))
    if data['target_mode']=='trend': bundle.scaler=NoneScaler()
    bundle.split_summary.update(fogs_profiles=report,fogs_input_scaler=input_scaler,
        target_mode=data['target_mode'],forecast_space='raw' if data['target_mode']=='trend' else 'normalized',
        baseline='latest_finite_nonzero_history_then_previous_daily_prior_then_constant',
        baseline_constant=data['baseline']['constant'],prior_ownership='checkpoint_model_buffer',
        baseline_lookup='precomputed_once_per_bound_prior',
        graph_fitting='fresh_training_initializer_only')
    return bundle


def bind_baseline_profile(model,loaders):
    # The checkpoint owns the fitted prior; data preparation owns its application.
    prior=model.baseline_profile.detach().cpu().double().numpy();prepared={}
    loaders=loaders if isinstance(loaders,(list,tuple)) else (loaders,)
    for loader in loaders:
        constant=loader.dataset.constant
        if constant not in prepared: prepared[constant]=daily_baseline_lookup(prior,constant)
        loader.dataset.daily=prior;loader.dataset.fallback=prepared[constant]
