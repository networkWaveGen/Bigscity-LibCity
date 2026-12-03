"""Full dual-graph STGODE with local ODE state and explicit solver controls."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.runtime_norm import SingletonBatchNorm2d


SOLVER=dict(method='euler',time=6.,step_size=None,rtol=1e-7,atol=1e-9)


def first_maximum(previous,current):
    take=(current>previous)|(current.isnan()&~previous.isnan())
    return torch.where(take,current,previous)


def require_ode_backend():
    try: from torchdiffeq import odeint
    except ImportError as error: raise ImportError('STGODE integration requires pip install -e ".[ode]"; ordinary models do not import this optional solver') from error
    return odeint


def solver_settings(options):
    options={**SOLVER,**(options or {})}
    if set(options)-set(SOLVER) or options['method'] not in ('euler','rk4','dopri5'):
        raise ValueError('STGODE solver requires euler/rk4/dopri5 and known settings')
    for key in ('time','rtol','atol'):
        if type(options[key]) not in (int,float) or not math.isfinite(options[key]) or options[key]<=0:
            raise ValueError('STGODE solver '+key+' must be positive and finite')
    step=options['step_size']
    if step is not None and (type(step) not in (int,float) or not math.isfinite(step) or step<=0 or options['method']=='dopri5'):
        raise ValueError('STGODE positive step_size is only for fixed-grid solvers')
    return options


class ODEFunc(nn.Module):
    def __init__(self,features,history,nodes):
        super().__init__();self.alpha=nn.Parameter(torch.full((nodes,),.8))
        self.w=nn.Parameter(torch.eye(features));self.d=nn.Parameter(torch.ones(features))
        self.w2=nn.Parameter(torch.eye(history));self.d2=nn.Parameter(torch.ones(history))

    def operators(self,dtype):
        w=self.w.to(dtype);w2=self.w2.to(dtype)
        return (self.alpha.to(dtype).sigmoid()[None,:,None,None],
            (w*self.d.to(dtype).clamp(0,1))@w.T,(w2*self.d2.to(dtype).clamp(0,1))@w2.T)

    def forward(self,time,state,graph,initial,operators):
        alpha,channels,temporal=operators
        spatial=torch.einsum('nm,bmtf->bntf',graph,state)
        features=torch.einsum('bntf,fg->bntg',state,channels)
        history=torch.einsum('bntf,ts->bnsf',state,temporal)
        return alpha/2*spatial-state+features-state+history-state+initial


class ODEblock(nn.Module):
    def __init__(self,features,history,nodes,solver):
        super().__init__();self.odefunc=ODEFunc(features,history,nodes);self.solver=solver_settings(solver)

    def forward(self,source,graph):
        odeint=require_ode_backend()
        # Adaptive tolerances and operator contractions need full precision,
        # while surrounding convolutions remain eligible for AMP.
        with torch.autocast(source.device.type,enabled=False):
            state=source.float() if source.dtype in (torch.float16,torch.bfloat16) else source
            initial=state.detach();operators=self.odefunc.operators(state.dtype);graph=graph.to(state.dtype)
            def rhs(time,values): return self.odefunc(time,values,graph,initial,operators)
            solver=self.solver;options={} if solver['step_size'] is None else dict(step_size=solver['step_size'])
            result=odeint(rhs,state,state.new_tensor([0.,solver['time']]),method=solver['method'],options=options,
                rtol=solver['rtol'],atol=solver['atol'])[-1]
        return result.to(source.dtype)


class ODEG(nn.Module):
    def __init__(self,features,history,nodes,solver):
        super().__init__();self.odeblock=ODEblock(features,history,nodes,solver)
    def forward(self,values,graph): return self.odeblock(values,graph).relu()


class Chomp(nn.Module):
    def __init__(self,padding): super().__init__();self.padding=padding
    def forward(self,values): return values[...,:-self.padding].contiguous() if self.padding else values


class TemporalConvNet(nn.Module):
    def __init__(self,inputs,channels,kernel=2,dropout=.2):
        super().__init__();layers=[]
        for index,width in enumerate(channels):
            dilation=2**index;padding=(kernel-1)*dilation
            conv=nn.Conv2d(inputs if index==0 else channels[index-1],width,(1,kernel),dilation=(1,dilation),padding=(0,padding))
            nn.init.normal_(conv.weight,0,.01)
            layers.append(nn.Sequential(conv,Chomp(padding),nn.ReLU(),nn.Dropout(dropout)))
        self.network=nn.Sequential(*layers)
        self.downsample=nn.Conv2d(inputs,channels[-1],1) if inputs!=channels[-1] else None
        if self.downsample is not None: nn.init.normal_(self.downsample.weight,0,.01)

    def forward(self,source):
        values=source.permute(0,3,1,2)
        residual=values if self.downsample is None else self.downsample(values)
        return (self.network(values)+residual).relu().permute(0,2,3,1)


class STGCNBlock(nn.Module):
    def __init__(self,inputs,channels,nodes,history,kernel,dropout,solver):
        super().__init__();self.temporal1=TemporalConvNet(inputs,channels,kernel,dropout)
        self.odeg=ODEG(channels[-1],history,nodes,solver)
        self.temporal2=TemporalConvNet(channels[-1],channels,kernel,dropout)
        self.batch_norm=SingletonBatchNorm2d(nodes)
    def forward(self,source,graph):
        values=self.odeg(self.temporal1(source),graph)
        return self.batch_norm(self.temporal2(values.relu()))


class STGODE(nn.Module):
    def __init__(self,*,metadata,input_window,output_window,channels=(64,32,64),branches=3,blocks=2,
                 head_width=32,kernel_size=2,dropout=.2,solver=None):
        super().__init__()
        for name,value in (('input_window',input_window),('output_window',output_window),('branches',branches),('blocks',blocks),('head_width',head_width),('kernel_size',kernel_size)):
            if type(value) is not int or value<1: raise ValueError('STGODE '+name+' must be a positive integer')
        if not channels or any(type(value) is not int or value<1 for value in channels): raise ValueError('STGODE channels must contain positive widths')
        if not math.isfinite(dropout) or not 0<=dropout<1: raise ValueError('STGODE dropout must be in [0,1)')
        if metadata.input_layout.get('kind')!='window' or metadata.num_nodes<1 or not 1<=metadata.output_dim<=metadata.feature_dim:
            raise ValueError('STGODE requires continuous point windows and leading targets')
        self.history,self.horizon,self.nodes,self.features,self.outputs=input_window,output_window,metadata.num_nodes,metadata.feature_dim,metadata.output_dim
        spatial=np.array(metadata.adjacency,copy=True);semantic=metadata.static_data.get('semantic_graph')
        for name,graph in (('spatial',spatial),('semantic',semantic)):
            if graph is not None and (graph.shape!=(self.nodes,self.nodes) or not np.isfinite(graph).all() or np.any((graph<0)|(graph>1))):
                raise ValueError('STGODE '+name+' graph must be finite [nodes,nodes] in [0,1]')
        self.register_buffer('A_sp_hat',torch.tensor(spatial,dtype=torch.float32))
        self.register_buffer('A_se_hat',torch.tensor(np.array(semantic,copy=True),dtype=torch.float32) if semantic is not None else torch.zeros(self.nodes,self.nodes))
        self.register_buffer('semantic_ready',torch.tensor(semantic is not None))
        settings=solver_settings(solver)
        for name in ('sp_blocks','se_blocks'):
            arms=nn.ModuleList(nn.ModuleList(STGCNBlock(self.features if index==0 else channels[-1],channels,self.nodes,input_window,
                kernel_size,dropout,settings) for index in range(blocks)) for _ in range(branches))
            setattr(self,name,arms)
        self.pred=nn.Sequential(nn.Linear(input_window*channels[-1],output_window*head_width),nn.ReLU(),
            nn.Linear(output_window*head_width,output_window*self.outputs))

    def forward(self,inputs):
        if not self.semantic_ready.item(): raise ValueError('STGODE semantic graph is not fitted or loaded')
        source=inputs['X']
        if source.ndim!=4 or source.shape[1:]!=(self.history,self.nodes,self.features): raise ValueError('STGODE X must match [B,history,nodes,features]')
        source=source.transpose(1,2);best=None
        for arms,graph in ((self.sp_blocks,self.A_sp_hat),(self.se_blocks,self.A_se_hat)):
            for arm in arms:
                values=source
                for block in arm: values=block(values,graph)
                # torch.max(stack) routes ties to the first arm. Preserve that
                # gradient rule without materializing the full stacked tensor.
                best=values if best is None else first_maximum(best,values)
        prediction=self.pred(best.flatten(2)).reshape(len(source),self.nodes,self.horizon,self.outputs)
        return prediction.permute(0,2,1,3)
