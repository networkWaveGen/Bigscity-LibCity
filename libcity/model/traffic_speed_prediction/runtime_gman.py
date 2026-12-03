"""GMAN's spatial/causal temporal attention with checkpoint-owned spatial vectors."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.runtime_attention import split_heads,merge_heads
from libcity.model.runtime_norm import SingletonBatchNorm2d


class FC(nn.Module):
    def __init__(self,inputs,units,activations,momentum,batch_norm=True,bias=True):
        super().__init__();self.layers=nn.Sequential()
        for index,(outputs,relu) in enumerate(zip(units,activations),1):
            convolution=nn.Conv2d(inputs,outputs,1,bias=bias)
            nn.init.xavier_normal_(convolution.weight)
            if bias: nn.init.zeros_(convolution.bias)
            self.layers.add_module('conv2d'+str(index),convolution)
            if relu:
                if batch_norm: self.layers.add_module('batch_norm'+str(index),SingletonBatchNorm2d(outputs,eps=1e-3,momentum=momentum))
                self.layers.add_module('activation'+str(index),nn.ReLU())
            inputs=outputs
    def forward(self,source): return self.layers(source.permute(0,3,1,2)).permute(0,2,3,1)


class Attention(nn.Module):
    def __init__(self,heads,hidden,momentum,batch_norm,temporal=False,causal=True):
        super().__init__();self.heads,self.width=heads,hidden//heads;self.temporal,self.causal=temporal,causal
        self.input_query_fc=FC(2*hidden,[hidden],[True],momentum,batch_norm)
        self.input_key_fc=FC(2*hidden,[hidden],[True],momentum,batch_norm)
        self.input_value_fc=FC(2*hidden,[hidden],[True],momentum,batch_norm)
        self.output_fc=FC(hidden,[hidden,hidden],[True,False],momentum,batch_norm)
    def forward(self,source,embedding):
        values=torch.cat((source,embedding),-1)
        q,k,v=[split_heads(layer(values),self.heads,self.width,self.temporal)
            for layer in (self.input_query_fc,self.input_key_fc,self.input_value_fc)]
        output=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=self.temporal and self.causal)
        return self.output_fc(merge_heads(output,self.temporal))


class GatedFusion(nn.Module):
    def __init__(self,hidden,momentum,batch_norm):
        super().__init__()
        self.HS_fc=FC(hidden,[hidden],[False],momentum,batch_norm,bias=False)
        self.HT_fc=FC(hidden,[hidden],[False],momentum,batch_norm)
        self.output_fc=FC(hidden,[hidden,hidden],[True,False],momentum,batch_norm)
    def forward(self,spatial,temporal):
        gate=(self.HS_fc(spatial)+self.HT_fc(temporal)).sigmoid()
        return self.output_fc(gate*spatial+(1-gate)*temporal)


class STAttBlock(nn.Module):
    def __init__(self,heads,hidden,momentum,batch_norm,causal):
        super().__init__()
        self.sp_att=Attention(heads,hidden,momentum,batch_norm)
        self.temp_att=Attention(heads,hidden,momentum,batch_norm,True,causal)
        self.gated_fusion=GatedFusion(hidden,momentum,batch_norm)
    def forward(self,source,embedding):
        return source+self.gated_fusion(self.sp_att(source,embedding),self.temp_att(source,embedding))


class TransformAttention(nn.Module):
    def __init__(self,heads,hidden,momentum,batch_norm):
        super().__init__();self.heads,self.width=heads,hidden//heads
        self.input_query_fc=FC(hidden,[hidden],[True],momentum,batch_norm)
        self.input_key_fc=FC(hidden,[hidden],[True],momentum,batch_norm)
        self.input_value_fc=FC(hidden,[hidden],[True],momentum,batch_norm)
        self.output_fc=FC(hidden,[hidden,hidden],[True,False],momentum,batch_norm)
    def forward(self,source,history,future):
        q=split_heads(self.input_query_fc(future),self.heads,self.width,True)
        k=split_heads(self.input_key_fc(history),self.heads,self.width,True)
        v=split_heads(self.input_value_fc(source),self.heads,self.width,True)
        return self.output_fc(merge_heads(F.scaled_dot_product_attention(q,k,v,dropout_p=0.),True))


class STEmbedding(nn.Module):
    def __init__(self,slots,dimensions,hidden,momentum,batch_norm,week):
        super().__init__();self.slots,self.week=slots,week
        self.SE_fc=FC(dimensions,[hidden,hidden],[True,False],momentum,batch_norm)
        self.TE_fc=FC(slots+7*int(week),[hidden,hidden],[True,False],momentum,batch_norm)
    def forward(self,spatial,tokens):
        values=F.one_hot(tokens[...,1],self.slots)
        if self.week: values=torch.cat((F.one_hot(tokens[...,0],7),values),-1)
        return self.SE_fc(spatial[None,None])+self.TE_fc(values.to(spatial.dtype)[:,:,None])


class GMAN(nn.Module):
    def __init__(self,metadata,input_window,output_window,L=5,K=8,D=64,add_day_in_week=False,batch_norm=True,bn_decay=.1,dropout=.1,temporal_causal=True):
        super().__init__()
        for name,value in dict(input_window=input_window,output_window=output_window,L=L,K=K,D=D).items():
            if type(value) is not int or value<1: raise ValueError('GMAN '+name+' must be a positive integer')
        if D%K or not math.isfinite(bn_decay) or not 0<bn_decay<=1 or not math.isfinite(dropout) or not 0<=dropout<1:
            raise ValueError('GMAN requires divisible heads, valid BN momentum and dropout')
        if any(type(value) is not bool for value in (add_day_in_week,batch_norm,temporal_causal)):
            raise ValueError('GMAN calendar, BN and causal switches must be boolean')
        history=metadata.input_layout.get('history_features',{});future=metadata.input_layout.get('future_features',{})
        if history.get('kind')!='calendar_positions' or history!=future:
            raise ValueError('GMAN requires explicit historical and future weekday/time-slot metadata')
        description=metadata.input_layout.get('gman_embedding',{});dimensions=description.get('dimensions')
        if type(dimensions) is not int or dimensions<1: raise ValueError('GMAN requires a declared spatial embedding dimension')
        supplied=metadata.static_data.get('spatial_embedding')
        values=np.zeros((metadata.num_nodes,dimensions),dtype=np.float32) if supplied is None else np.array(supplied,dtype=np.float32,copy=True)
        if values.shape!=(metadata.num_nodes,dimensions) or not np.isfinite(values).all():
            raise ValueError('GMAN spatial vectors must be finite [nodes, embedding_dimensions]')
        self.register_buffer('SE',torch.tensor(values));self.register_buffer('spatial_ready',torch.tensor(supplied is not None))
        self.steps,self.horizon,self.nodes,self.features,self.outputs=input_window,output_window,metadata.num_nodes,metadata.feature_dim,metadata.output_dim
        self.slots,self.dropout=history['steps_per_day'],dropout
        self.input_fc=FC(self.features,[D,D],[True,False],bn_decay,batch_norm)
        self.st_embedding=STEmbedding(self.slots,dimensions,D,bn_decay,batch_norm,add_day_in_week)
        self.encoder=nn.ModuleList(STAttBlock(K,D,bn_decay,batch_norm,temporal_causal) for _ in range(L))
        self.trans_att=TransformAttention(K,D,bn_decay,batch_norm)
        self.decoder=nn.ModuleList(STAttBlock(K,D,bn_decay,batch_norm,temporal_causal) for _ in range(L))
        self.output_fc_1=FC(D,[D],[True],bn_decay,batch_norm)
        self.output_fc_2=FC(D,[self.outputs],[False],bn_decay,batch_norm)

    def forward(self,batch):
        if not self.spatial_ready.item(): raise ValueError('GMAN spatial embedding is not fitted; train through the pipeline or load fitted weights')
        source=batch['X']
        if source.ndim!=4 or source.shape[1:]!=(self.steps,self.nodes,self.features): raise ValueError('GMAN X must match [B, history, nodes, features]')
        history,future=batch.get('history_features'),batch.get('future_features')
        for name,tokens,length in (('history_features',history,self.steps),('future_features',future,self.horizon)):
            if tokens is None or tokens.shape!=(len(source),length,2) or tokens.dtype not in (torch.int32,torch.int64):
                raise ValueError('GMAN '+name+' must be integer [B,time,2] weekday/slot tokens')
            if (tokens<0).any() or (tokens[...,0]>=7).any() or (tokens[...,1]>=self.slots).any(): raise ValueError('GMAN calendar tokens are out of range')
        embedding=self.st_embedding(self.SE,torch.cat((history,future),1))
        before,after=embedding[:,:self.steps],embedding[:,self.steps:]
        values=self.input_fc(source)
        for layer in self.encoder: values=layer(values,before)
        values=self.trans_att(values,before,after)
        for layer in self.decoder: values=layer(values,after)
        values=self.output_fc_1(F.dropout(values,self.dropout,self.training))
        return self.output_fc_2(F.dropout(values,self.dropout,self.training))
