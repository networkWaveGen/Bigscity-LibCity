"""Three-branch STAG-GCN with sample-isolated attention and owned static graphs."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class GATConv(nn.Module):
    def __init__(self,inputs,outputs,heads=1):
        super().__init__();self.heads,self.outputs=heads,outputs
        self.linear=nn.Linear(inputs,heads*outputs,bias=False)
        self.attn_j=nn.Parameter(torch.empty(1,heads,outputs));self.attn_i=nn.Parameter(torch.empty(1,heads,outputs))
        self.bias=nn.Parameter(torch.zeros(outputs))
        for value in (self.linear.weight,self.attn_j,self.attn_i):
            # Retain LibCity's actual initialization; attention math follows
            # source -> destination, head mean, then the output bias.
            nn.init.uniform_(value,-math.sqrt(6/(value.shape[-2]*value.shape[-1])),math.sqrt(6/(value.shape[-2]*value.shape[-1])))

    def forward(self,source,edges):
        projected=self.linear(source).unflatten(-1,(self.heads,self.outputs));origin,destination=edges
        with torch.autocast(source.device.type,enabled=False):
            values=projected.float() if projected.dtype in (torch.float16,torch.bfloat16) else projected
            score=F.leaky_relu((values*self.attn_j).sum(-1)[:,origin]+(values*self.attn_i).sum(-1)[:,destination],.2)
            indices=destination[None,:,None].expand_as(score)
            maxima=score.new_full((source.shape[0],source.shape[1],self.heads),-torch.inf)
            maxima.scatter_reduce_(1,indices,score.detach(),reduce='amax')
            exponential=(score-maxima[:,destination]).exp()
            denominator=score.new_zeros(maxima.shape).index_add(1,destination,exponential)
            message=values[:,origin]*(exponential/denominator[:,destination]).unsqueeze(-1)
            aggregate=values.new_zeros(values.shape).index_add(1,destination,message)
            output=aggregate.mean(2)+self.bias
        return output.to(projected.dtype)


class TemporalBlock(nn.Module):
    def __init__(self,inputs,outputs,kernel,dilation,dropout):
        super().__init__();self.padding=(kernel-1)*dilation;self.dropout=dropout
        self.conv1=weight_norm(nn.Conv1d(inputs,outputs,kernel,padding=self.padding,dilation=dilation))
        self.conv2=weight_norm(nn.Conv1d(outputs,outputs,kernel,padding=self.padding,dilation=dilation))
        self.downsample=nn.Conv1d(inputs,outputs,1) if inputs!=outputs else None
        if self.downsample is not None: nn.init.normal_(self.downsample.weight,0,.01)

    def forward(self,source):
        values=source
        for conv in (self.conv1,self.conv2):
            values=conv(values)
            if self.padding: values=values[...,:-self.padding]
            values=F.dropout(values.relu(),self.dropout,self.training)
        residual=source if self.downsample is None else self.downsample(source)
        return (values+residual).relu()


class TemporalConvNet(nn.Module):
    def __init__(self,inputs,widths,kernel,dropout):
        super().__init__()
        self.network=nn.Sequential(*(TemporalBlock(inputs if index==0 else widths[index-1],width,kernel,2**index,dropout)
            for index,width in enumerate(widths)))
    def forward(self,values): return self.network(values)


class STCell(nn.Module):
    def __init__(self,nodes,history,features,outputs,graph_dim,tcn_dim,atten_head,choice,kernel_size,tcn_dropout,adaptive_dropout):
        super().__init__();self.nodes,self.history,self.features,self.outputs,self.width=nodes,history,features,outputs,graph_dim
        self.choice=tuple(choice);self.adaptive_dropout=adaptive_dropout
        if choice[0]:
            self.self_attn=nn.MultiheadAttention(nodes*features,atten_head)
            self.tcn=TemporalConvNet(features,[width*outputs for width in tcn_dim],kernel_size,tcn_dropout)
            self.tlinear=nn.Linear(outputs*tcn_dim[-1]*history,outputs*graph_dim)
        if choice[1] or choice[2]: self.seq_linear=nn.Linear(history*features,history*features)
        for prefix,enabled,last_heads in (('sp',choice[1],1),('dtw',choice[2],3)):
            if not enabled: continue
            setattr(self,prefix+'_origin',nn.Linear(history*features,outputs*graph_dim))
            source=nn.Parameter(torch.empty(nodes,12));target=nn.Parameter(torch.empty(12,nodes))
            nn.init.xavier_uniform_(source);nn.init.xavier_uniform_(target)
            self.register_parameter(prefix+'_source_embed',source);self.register_parameter(prefix+'_target_embed',target)
            for stage in range(1,5):
                inputs=history*features if stage==1 else outputs*graph_dim
                setattr(self,prefix+'_gconv'+str(stage),GATConv(inputs,outputs*graph_dim,3 if stage<4 else last_heads))
                setattr(self,prefix+'_linear_'+str(stage),nn.Linear(inputs,outputs*graph_dim))

    def graph_branch(self,initial,edges,prefix):
        adaptive=(getattr(self,prefix+'_source_embed')@getattr(self,prefix+'_target_embed')).relu().softmax(-1)
        output=getattr(self,prefix+'_origin')(initial)
        activations=(torch.tanh,F.leaky_relu,F.relu,F.relu)
        for stage in range(1,5):
            values=initial if stage==1 else output.tanh() if stage==2 else output.relu()
            graph=getattr(self,prefix+'_gconv'+str(stage))(values,edges)
            gate=getattr(self,prefix+'_linear_'+str(stage))(adaptive@F.dropout(values,self.adaptive_dropout,self.training)).sigmoid()
            output=activations[stage-1](graph)*gate+output*(1-gate)
        return output.unflatten(-1,(self.outputs,self.width))

    def forward(self,values,road,semantic):
        batch=values.shape[0];branches=[]
        if self.choice[0]:
            tokens=values.permute(1,0,3,2).reshape(self.history,batch,-1)
            attended=self.self_attn(tokens,tokens,tokens,need_weights=False)[0]
            temporal=(attended+tokens).tanh().reshape(self.history,batch,self.features,self.nodes).permute(1,3,2,0)
            temporal=self.tcn(temporal.reshape(batch*self.nodes,self.features,self.history)).flatten(1)
            branches.append(self.tlinear(temporal).reshape(batch,self.nodes,self.outputs,self.width))
        if self.choice[1] or self.choice[2]:
            source=values.permute(0,2,3,1).flatten(2);initial=self.seq_linear(source)+source
            if self.choice[1]: branches.append(self.graph_branch(initial,road,'sp'))
            if self.choice[2]: branches.append(self.graph_branch(initial,semantic,'dtw'))
        return torch.cat(branches,-1)


class STAGGCNModel(nn.Module):
    def __init__(self,nodes,history,horizon,features,outputs,**params):
        super().__init__();self.STCell=STCell(nodes,history,features,outputs,**params)
        self.output_linear=nn.Linear(sum(params['choice'])*params['graph_dim'],horizon)
    def forward(self,values,road,semantic):
        return self.output_linear(self.STCell(values,road,semantic)).permute(0,3,1,2)


class STAGGCN(nn.Module):
    def __init__(self,*,metadata,input_window,output_window,graph_dim=32,tcn_dim=(10,),atten_head=3,choice=(1,1,1),
                 kernel_size=2,tcn_dropout=.2,adaptive_dropout=.1):
        super().__init__()
        for name,value in (('input_window',input_window),('output_window',output_window),('graph_dim',graph_dim),('atten_head',atten_head),('kernel_size',kernel_size)):
            if type(value) is not int or value<1: raise ValueError('STAGGCN '+name+' must be positive integer')
        if len(choice)!=3 or any(type(value) is not int or value not in (0,1) for value in choice) or not any(choice):
            raise ValueError('STAGGCN choice must select at least one of three branches')
        if not tcn_dim or any(type(value) is not int or value<1 for value in tcn_dim): raise ValueError('STAGGCN tcn_dim must contain positive widths')
        if any(not math.isfinite(value) or not 0<=value<1 for value in (tcn_dropout,adaptive_dropout)): raise ValueError('STAGGCN dropout must be in [0,1)')
        if metadata.input_layout.get('kind')!='window' or metadata.num_nodes<1 or not 1<=metadata.output_dim<=metadata.feature_dim:
            raise ValueError('STAGGCN requires point windows with valid node/feature/target counts')
        if choice[0] and metadata.num_nodes*metadata.feature_dim%atten_head:
            raise ValueError('STAGGCN nodes*historical_features must be divisible by atten_head')
        self.history,self.horizon,self.nodes,self.features=input_window,output_window,metadata.num_nodes,metadata.feature_dim
        self.choice=tuple(choice)
        if choice[1]:
            road=np.array(metadata.adjacency,dtype=np.float64,copy=True)
            if road.shape!=(self.nodes,self.nodes) or not np.isfinite(road).all() or np.any((road!=0)&(road!=1)):
                raise ValueError('STAGGCN road graph must be binary [nodes,nodes]')
            np.fill_diagonal(road,1.)
        else: road=np.empty((0,0),dtype=bool)
        semantic=metadata.static_data.get('semantic_graph') if choice[2] else None
        if semantic is not None and (semantic.shape!=(self.nodes,self.nodes) or semantic.dtype!=np.bool_):
            raise ValueError('STAGGCN static semantic graph must be boolean [nodes,nodes]')
        ready=semantic is not None or not choice[2]
        self.register_buffer('road_graph',torch.tensor(road,dtype=torch.bool))
        self.register_buffer('semantic_graph',torch.tensor(np.array(semantic,copy=True),dtype=torch.bool) if semantic is not None else torch.zeros((self.nodes,self.nodes) if choice[2] else (0,0),dtype=torch.bool))
        self.register_buffer('semantic_ready',torch.tensor(ready))
        self.register_buffer('road_edges',torch.empty((2,0),dtype=torch.long),persistent=False)
        self.register_buffer('semantic_edges',torch.empty((2,0),dtype=torch.long),persistent=False)
        self.refresh_graphs();self.register_load_state_dict_post_hook(self._loaded_graphs)
        self.model=STAGGCNModel(self.nodes,input_window,output_window,metadata.feature_dim,metadata.output_dim,
            graph_dim=graph_dim,tcn_dim=tcn_dim,atten_head=atten_head,choice=choice,kernel_size=kernel_size,
            tcn_dropout=tcn_dropout,adaptive_dropout=adaptive_dropout)

    def refresh_graphs(self):
        if self.choice[1] and (self.road_graph.shape!=(self.nodes,self.nodes) or not self.road_graph.diagonal().all()):
            raise ValueError('STAGGCN road graph must contain every self edge')
        self.road_edges=self.road_graph.nonzero().T.contiguous()
        if self.choice[2] and self.semantic_ready.item():
            if (self.semantic_graph.shape!=(self.nodes,self.nodes) or not torch.equal(self.semantic_graph,self.semantic_graph.T) or
                    not self.semantic_graph.diagonal().all()): raise ValueError('STAGGCN semantic graph must be symmetric with every self edge')
        self.semantic_edges=self.semantic_graph.nonzero().T.contiguous()

    def _loaded_graphs(self,module,incompatible_keys): self.refresh_graphs()

    def forward(self,inputs):
        if not self.semantic_ready.item(): raise ValueError('STAGGCN semantic graph is not fitted or loaded')
        values=inputs['X']
        if values.ndim!=4 or values.shape[1:]!=(self.history,self.nodes,self.features): raise ValueError('STAGGCN X must match [B,history,nodes,features]')
        return self.model(values,self.road_edges,self.semantic_edges)
