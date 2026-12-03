"""Four-frame graph forecasts with explicit raw baselines and model-owned bias."""
import numpy as np
import torch
from torch import nn


class GraphOperation(nn.Module):
    def __init__(self,inputs,outputs,activation):
        super().__init__()
        self.outputs,self.activation=outputs,activation
        self.FC=nn.Linear(inputs,outputs*(2 if activation=='GLU' else 1))

    def forward(self,value,graph):
        value=self.FC(torch.einsum('nm,mbc->nbc',graph,value))
        if self.activation=='GLU':
            left,right=value.chunk(2,dim=-1)
            return left*right.sigmoid()
        return value.relu()


class SynchronousGraph(nn.Module):
    def __init__(self,nodes,inputs,widths,activation):
        super().__init__();self.nodes=nodes
        self.gcn_operations=nn.ModuleList(GraphOperation(left,right,activation)
            for left,right in zip([inputs,*widths[:-1]],widths))

    def forward(self,value,graph):
        outputs=[]
        for operation in self.gcn_operations:
            value=operation(value,graph)
            outputs.append(value[self.nodes:2*self.nodes])
        return torch.stack(outputs).max(dim=0).values


class TemporalGraphLayer(nn.Module):
    def __init__(self,history,nodes,inputs,widths,activation,temporal,spatial):
        super().__init__();self.history,self.nodes,self.inputs=history,nodes,inputs
        # Original Conv1d received a 2D kernel and 4D input. The mathematical gate is Conv2d.
        self.dilation_conv_1=nn.Conv2d(inputs,widths[-1],(1,2),dilation=(1,3))
        self.dilation_conv_2=nn.Conv2d(inputs,widths[-1],(1,2),dilation=(1,3))
        self.STSGCMS=nn.ModuleList(SynchronousGraph(nodes,inputs,widths,activation) for _ in range(history-3))
        if temporal: self.temporal_embedding=nn.Parameter(torch.empty(1,history,1,inputs))
        if spatial: self.spatial_embedding=nn.Parameter(torch.empty(1,1,nodes,inputs))

    def forward(self,value,graph):
        if hasattr(self,'temporal_embedding'): value=value+self.temporal_embedding
        if hasattr(self,'spatial_embedding'): value=value+self.spatial_embedding
        source=value.permute(0,3,2,1)
        residual=(self.dilation_conv_1(source).tanh()*self.dilation_conv_2(source).sigmoid()).permute(0,3,2,1)
        outputs=[]
        for index,operation in enumerate(self.STSGCMS):
            local=value[:,index:index+4].reshape(len(value),4*self.nodes,self.inputs).transpose(0,1)
            outputs.append(operation(local,graph).transpose(0,1))
        return torch.stack(outputs,dim=1)+residual


class OutputHead(nn.Module):
    def __init__(self,history,inputs,width,outputs):
        super().__init__()
        self.FC1=nn.Linear(history*inputs,width)
        self.FC2=nn.Linear(width,outputs)

    def forward(self,value):
        return self.FC2(self.FC1(value.permute(0,2,1,3).flatten(2)).relu())


class FOGS(nn.Module):
    def __init__(self,metadata,input_window,output_window,hidden_dims=((64,64,64),)*3,
                 first_layer_embedding_size=64,out_layer_dim=128,activation='GLU',
                 use_mask=True,temporal_emb=True,spatial_emb=True,trend_embedding=False):
        super().__init__()
        self.nodes,self.features,self.outputs=metadata.num_nodes,metadata.feature_dim,metadata.output_dim
        self.history,self.horizon=input_window,output_window
        descriptor=metadata.input_layout.get('fogs')
        if descriptor is None or descriptor.get('target_mode') not in ('trend','level'):
            raise ValueError('FOGS requires explicit target mode and fitted prior metadata')
        self.use_trend=descriptor['target_mode']=='trend'
        self.slots=descriptor['slots_per_day'];self.trend_embedding=trend_embedding
        if trend_embedding and not self.use_trend: raise ValueError('FOGS trend_embedding requires trend target mode')
        if (not hidden_dims or any(not widths or len(set(widths))!=1 or any(type(width) is not int or width<1 for width in widths) for widths in hidden_dims)
                or input_window<3*len(hidden_dims)+1 or activation not in ('GLU','relu')):
            raise ValueError('FOGS needs uniform positive widths per max-pooled block and enough four-frame history')
        prior=np.array(metadata.static_data.get('baseline_profile'),dtype=np.float32,copy=True)
        if prior.shape!=(self.nodes,self.slots,self.outputs) or not np.isfinite(prior).all():
            raise ValueError('FOGS requires a finite fitted [node,day slot,target] baseline prior')
        supplied=metadata.static_data.get('local_graph')
        graph=np.zeros((4*self.nodes,4*self.nodes),dtype=np.float32) if supplied is None else np.array(supplied,copy=True,dtype=np.float32)
        if graph.shape!=(4*self.nodes,4*self.nodes) or not np.isfinite(graph).all() or np.any(graph<0):
            raise ValueError('FOGS local graph must be finite nonnegative [4N,4N]')
        self.register_buffer('baseline_profile',torch.tensor(prior))
        self.register_buffer('local_graph',torch.tensor(graph))
        self.register_buffer('graph_ready',torch.tensor(supplied is not None))
        if trend_embedding: self.trend_bias_embeddings=nn.Embedding(self.slots,self.nodes*self.horizon*self.outputs)
        self.First_FC=nn.Linear(self.features,first_layer_embedding_size)
        self.STSGCLS=nn.ModuleList();history=input_window;inputs=first_layer_embedding_size
        for widths in hidden_dims:
            self.STSGCLS.append(TemporalGraphLayer(history,self.nodes,inputs,list(widths),activation,temporal_emb,spatial_emb))
            history-=3;inputs=widths[-1]
        self.predictLayer=nn.ModuleList(OutputHead(history,inputs,out_layer_dim,self.outputs) for _ in range(output_window))
        self.mask=nn.Parameter(torch.empty_like(self.local_graph)) if use_mask else None
        # The original global initializer overwrote the adjacency-valued mask too.
        for parameter in self.parameters():
            if parameter.ndim>1: nn.init.xavier_normal_(parameter,gain=.0003)
            else: nn.init.uniform_(parameter)

    def latent_prediction(self,source):
        if not self.graph_ready.item(): raise ValueError('FOGS graph is not fitted; train through the runtime or load fitted weights')
        if source.ndim!=4 or source.shape[1:]!=(self.history,self.nodes,self.features):
            raise ValueError('FOGS X must match [batch,history,node,feature] metadata')
        graph=self.local_graph if self.mask is None else self.local_graph*self.mask
        value=self.First_FC(source).relu()
        for layer in self.STSGCLS: value=layer(value,graph)
        return torch.stack([head(value) for head in self.predictLayer],dim=1)

    def forward_with_aux(self,inputs):
        latent=self.latent_prediction(inputs['X']);bias=None
        prediction=latent
        if self.use_trend:
            base=inputs.get('history_features')
            if base is None or base.shape!=(len(latent),self.nodes,self.outputs) or not torch.isfinite(base).all() or (base==0).any():
                raise ValueError('FOGS requires a finite nonzero raw baseline [batch,node,target]')
            prediction=(1+latent)*base[:,None]
            if self.trend_embedding:
                slots=inputs.get('future_features')
                if slots is None or slots.shape!=(len(latent),self.horizon,1) or slots.dtype not in (torch.int32,torch.int64) or (slots<0).any() or (slots>=self.slots).any():
                    raise ValueError('FOGS requires integer UTC forecast slots [batch,horizon,1]')
                bias=self.trend_bias_embeddings(slots[:,0,0]).reshape(-1,self.nodes,self.horizon,self.outputs).transpose(1,2)
                prediction=prediction+bias
        return prediction,dict(latent=latent,bias=bias)

    def forward(self,inputs):
        return self.forward_with_aux(inputs)[0]
