"""MultiSPANS with static graph buffers and explicit historical calendar inputs."""
import math

import numpy as np
import torch
from torch import nn

from libcity.data.multispans_graph import centrality_indices, propagation_support
from libcity.model.runtime_norm import SingletonBatchNorm2d


class Permute(nn.Module):
    def __init__(self, *dimensions):
        super().__init__(); self.dimensions = dimensions

    def forward(self, source):
        return source.permute(*self.dimensions)


def normalization(kind, width):
    if kind == 'BatchNorm':
        return nn.Sequential(Permute(0, 3, 1, 2), SingletonBatchNorm2d(width), Permute(0, 2, 3, 1))
    if kind == 'LayerNorm': return nn.LayerNorm(width)
    raise ValueError('MultiSPANS norm_type must be BatchNorm or LayerNorm')


def position_table(kind, length, width):
    if kind is None or kind in ('zero', 'zeros', 'normal', 'gauss', 'uniform'):
        columns = width if kind is None or kind == 'zeros' else 1
        values = torch.empty(length, columns)
        if kind in ('normal', 'gauss'): return values.normal_(0., .1)
        return values.uniform_(0., .1) if kind == 'uniform' else values.uniform_(-.02, .02)
    if kind == 'sincos':
        phases = torch.arange(length)[:, None]*torch.exp(torch.arange(0, width, 2)*(-math.log(10000.)/width))
        values = torch.empty(length, width)
        values[:, 0::2] = phases.sin(); values[:, 1::2] = phases[:, :width//2].cos()
    elif kind in ('lin1d', 'exp1d'):
        values = 2*torch.linspace(0, 1, length)[:, None]**(.5 if kind == 'exp1d' else 1.)-1
    elif kind in ('lin2d', 'exp2d'):
        power = .5 if kind == 'exp2d' else 1.
        for _ in range(100):
            values = 2*torch.linspace(0, 1, length)[:, None]**power*torch.linspace(0, 1, width)[None, :]**power-1
            average = values.mean().item()
            if abs(average) <= 1e-3: break
            power += .001 if average > 1e-3 else -.001
    else: raise ValueError('Unknown MultiSPANS temporal position encoding')
    centered = values-values.mean()
    deviation = centered.std() if centered.numel() > 1 else centered.new_tensor(0.)
    return centered/(deviation*10) if deviation.item() > 0 else torch.zeros_like(centered)


class TemporalPositions(nn.Module):
    def __init__(self, kind, learn, length, width):
        super().__init__()
        values = position_table(kind, length, width)
        if learn and kind is not None: self.W_pos = nn.Parameter(values)
        else: self.register_buffer('W_pos', values)

    def forward(self): return self.W_pos


class LaplacianProjection(nn.Module):
    def __init__(self, rank, width):
        super().__init__(); self.embedding_lap_pos_enc = nn.Linear(rank, width)

    def forward(self, basis): return self.embedding_lap_pos_enc(basis)


class CentralityProjection(nn.Module):
    def __init__(self, nodes, width):
        super().__init__()
        self.in_degree_encoder = nn.Embedding(nodes+1, width, padding_idx=0)
        self.out_degree_encoder = nn.Embedding(nodes+1, width, padding_idx=0)

    def forward(self, incoming, outgoing):
        return self.in_degree_encoder(incoming)+self.out_degree_encoder(outgoing)


class SpatialPositions(nn.Module):
    def __init__(self, kind, nodes, rank, width):
        super().__init__(); self.kind = kind
        self.pe_encoder = LaplacianProjection(rank, width) if kind == 'laplacian' else CentralityProjection(nodes, width)

    def forward(self, basis, incoming, outgoing):
        return self.pe_encoder(basis) if self.kind == 'laplacian' else self.pe_encoder(incoming, outgoing)


class Mixhop(nn.Module):
    def __init__(self, depth, alpha):
        super().__init__(); self.depth, self.alpha = depth, alpha

    def forward(self, source, support):
        values, result = source, [source]
        for _ in range(self.depth):
            values = self.alpha*source+(1-self.alpha)*torch.einsum('bntc,nm->bmtc', values, support)
            result.append(values)
        return torch.cat(result, dim=-1)


class PatchEncoder(nn.Module):
    def __init__(self, features, width, kernels, stride, graph, depth, alpha):
        super().__init__(); self.width, self.graph = width, graph
        self.paddings = nn.ModuleList([nn.ReplicationPad1d((round((kernel-1)/2), kernel-1-round((kernel-1)/2))) for kernel in kernels])
        filters = nn.ModuleList([nn.Conv1d(features, width//(len(kernels)*(depth+1 if graph else 1)), kernel, stride=stride) for kernel in kernels])
        if graph: self.tconvs, self.gconv = filters, Mixhop(depth, alpha)
        else: self.convs = filters

    def forward(self, source, support):
        batch, nodes, steps, features = source.shape
        values = source.reshape(batch*nodes, steps, features).transpose(1, 2)
        filters = self.tconvs if self.graph else self.convs
        outputs = [layer(padding(values)).transpose(1, 2) for layer, padding in zip(filters, self.paddings, strict=True)]
        values = torch.cat(outputs, dim=-1).reshape(batch, nodes, outputs[0].shape[1], -1)
        if self.graph: values = self.gconv(values, support)
        return values.tanh()


class Attention(nn.Module):
    def __init__(self, kind, width, heads, scale, dropout):
        super().__init__(); self.kind, self.heads, self.head_dim = kind, heads, width//heads
        self.scale = nn.Parameter(torch.tensor(self.head_dim**-.5)) if scale == 'lsa' else width**-.5 if scale is None else scale
        self.values_proj = nn.Linear(width, width); self.keys_proj = nn.Linear(width, width)
        self.queries_proj = nn.Linear(width, width); self.fc_out = nn.Linear(width, width)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, value, key, query, mask=None, *, collect=False):
        batch, nodes, steps, width = query.shape
        values, keys, queries = (layer(source).reshape(batch, nodes, steps, self.heads, self.head_dim)
            for layer, source in ((self.values_proj, value), (self.keys_proj, key), (self.queries_proj, query)))
        if self.kind == 'S':
            values, keys, queries = (source.permute(0, 2, 3, 1, 4) for source in (values, keys, queries))
        else:
            values, keys, queries = (source.transpose(2, 3) for source in (values, keys, queries))
        with torch.autocast(query.device.type, enabled=False):
            if queries.dtype in (torch.float16, torch.bfloat16):
                queries, keys, values = queries.float(), keys.float(), values.float()
            scores = queries @ keys.transpose(-1, -2)
            visible = None
            if mask is not None:
                visible = mask.permute(2, 0, 1)[None, None]  # B,T,H,Q,K
            scaled = scores*self.scale
            # A learned scale may cross zero; excluded keys stay excluded.
            if visible is not None:
                scaled = scaled.masked_fill(~visible, -torch.inf)
                nonempty = visible.any(-1, keepdim=True)
                scaled = torch.where(nonempty, scaled, torch.zeros_like(scaled))
            weights = scaled.softmax(dim=-1)
            if visible is not None: weights = weights.masked_fill(~visible, 0.)
            weights = self.attn_dropout(weights)
            output = weights @ values
        output = (output.permute(0, 3, 1, 2, 4) if self.kind == 'S' else output.transpose(2, 3)).reshape(batch, nodes, steps, width)
        output = self.fc_out(output)
        if collect:
            # Match source map layouts without retaining graphs on the module.
            inspected = scores.masked_fill(~visible, -torch.inf) if visible is not None else scores
            dimensions = (0,3,4,1,2) if self.kind == 'S' else (0,1,3,4,2)
            return output, inspected.permute(*dimensions), weights.permute(*dimensions)
        return output


class Transformer(nn.Module):
    def __init__(self, kind, width, heads, norm, scale, att_dropout, proj_dropout):
        super().__init__()
        self.attention = Attention(kind, width, heads, scale, att_dropout)
        self.drop_attn = nn.Dropout(proj_dropout); self.norm_attn = normalization(norm, width)
        self.feed_forward = nn.Sequential(nn.Linear(width, 4*width), nn.Dropout(proj_dropout), nn.ReLU(), nn.Linear(4*width, width))
        self.norm_ffn = normalization(norm, width); self.dropout_ffn = nn.Dropout(proj_dropout)

    def forward(self, source, query, mask=None, *, collect=False):
        result = self.attention(source, source, query, mask, collect=collect)
        values = result[0] if collect else result
        values = self.norm_attn(query+self.drop_attn(values))
        values = self.norm_ffn(values+self.dropout_ffn(self.feed_forward(values)))
        return (values, result[1], result[2]) if collect else values


class STBlock(nn.Module):
    def __init__(self, width, heads, norm, scale, att_dropout, proj_dropout):
        super().__init__()
        self.STransformer = Transformer('S', width, heads, norm, scale, att_dropout, proj_dropout)
        self.TTransformer = Transformer('T', width, heads, norm, scale, att_dropout, proj_dropout)
        self.norm1, self.norm2 = normalization(norm, width), normalization(norm, width)
        self.dropout_layer = nn.Dropout(proj_dropout)

    def forward(self, source, node_positions, time_positions, mask, *, collect=False):
        hidden = self.norm1(self.TTransformer(source, source+node_positions)+source)
        result = self.STransformer(hidden, hidden+time_positions, mask, collect=collect)
        output = self.dropout_layer(self.norm2((result[0] if collect else result)+hidden))
        return (output, result[1], result[2]) if collect else output


class Decoder(nn.Module):
    def __init__(self, width, hidden_steps, horizon, outputs):
        super().__init__(); self.steps = hidden_steps
        self.stride = math.ceil(horizon/hidden_steps)
        self.padding = nn.ReplicationPad1d((round((self.stride-1)/2), self.stride-1-round((self.stride-1)/2)))
        self.tconv = nn.ConvTranspose1d(width, width//2, self.stride, stride=self.stride)
        self.seqlin = nn.Sequential(nn.Linear(hidden_steps*self.stride, horizon), Permute(0, 2, 1), nn.Linear(width//2, outputs))

    def forward(self, source):
        batch, nodes, steps, width = source.shape
        values = self.tconv(self.padding(source.reshape(batch*nodes, steps, width).transpose(1, 2)))
        left = self.stride*(self.stride-1)//2
        values = values[..., left:left+self.steps*self.stride].tanh()
        values = self.seqlin(values)
        return values.reshape(batch, nodes, values.shape[1], values.shape[2])


class MultiSPANS(nn.Module):
    def __init__(self, metadata, input_window, output_window, embed_dim=64, skip_conv_flag=False,
                 residual_conv_flag=False, skip_dim=64, num_layers=3, num_heads=8, conv_kernels=(1,2,3,6),
                 conv_stride=1, conv_if_gc=True, norm_type='BatchNorm', gconv_hop_num=3, gconv_alpha=0.,
                 att_scale=None, att_dropout=.1, ffn_dropout=.1, Satt_pe_type='laplacian',
                 Tatt_pe_type='sincos', Tpe_learnable=False, Smask_flag=True):
        super().__init__()
        for name, value in dict(input_window=input_window, output_window=output_window, embed_dim=embed_dim,
                skip_dim=skip_dim, num_layers=num_layers, num_heads=num_heads, conv_stride=conv_stride).items():
            if type(value) is not int or value < 1: raise ValueError('MultiSPANS '+name+' must be positive')
        if type(gconv_hop_num) is not int or gconv_hop_num < 0 or type(gconv_alpha) not in (int,float) or not 0 <= gconv_alpha <= 1:
            raise ValueError('MultiSPANS hop count/alpha is invalid')
        if not conv_kernels or any(type(value) is not int or value < 1 for value in conv_kernels):
            raise ValueError('MultiSPANS kernels must be positive integers')
        if any(type(value) is not bool for value in (skip_conv_flag,residual_conv_flag,conv_if_gc,Tpe_learnable,Smask_flag)):
            raise ValueError('MultiSPANS switches must be boolean')
        if any(type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value < 1 for value in (att_dropout,ffn_dropout)):
            raise ValueError('MultiSPANS dropout must be in [0,1)')
        if att_scale not in (None,'lsa') and (type(att_scale) not in (int,float) or not math.isfinite(att_scale) or att_scale <= 0):
            raise ValueError('MultiSPANS attention scale must be positive, lsa or null')
        divisor = len(conv_kernels)*(gconv_hop_num+1 if conv_if_gc else 1)
        if embed_dim%divisor or embed_dim%num_heads or (skip_dim if skip_conv_flag else embed_dim) < 2:
            raise ValueError('MultiSPANS width must divide heads/filter-hop channels and give decoder width >= 2')
        if Satt_pe_type not in ('laplacian','centrality') or metadata.input_layout.get('kind') != 'window':
            raise ValueError('MultiSPANS requires point windows and laplacian/centrality positions')
        self.steps, self.horizon, self.width, self.heads = input_window, output_window, embed_dim, num_heads
        self.nodes, self.features, self.outputs = metadata.num_nodes, metadata.feature_dim, metadata.output_dim
        if min(self.nodes,self.features,self.outputs) < 1: raise ValueError('MultiSPANS metadata dimensions must be positive')
        descriptor = metadata.input_layout.get('multispans', {})
        self.laplacian_dim = descriptor.get('laplacian_dim', max(1,round(self.nodes*.5)))
        self.needs_laplacian, self.needs_community = Satt_pe_type == 'laplacian', Smask_flag
        self.skip_conv_flag, self.residual_conv_flag, self.conv_stride = skip_conv_flag, residual_conv_flag, conv_stride
        self.hidden_steps = math.ceil(input_window/conv_stride)
        self.register_buffer('road_support', torch.tensor(propagation_support(metadata.adjacency), dtype=torch.float32) if conv_if_gc else torch.empty(0))
        degrees = centrality_indices(metadata.adjacency) if not self.needs_laplacian else None
        for name in ('in_degree','out_degree'):
            self.register_buffer(name, torch.from_numpy(degrees[name]) if degrees is not None else torch.empty(0,dtype=torch.long))
        self.register_buffer('laplacian_basis', torch.zeros(self.nodes,self.laplacian_dim) if self.needs_laplacian else torch.empty(0))
        self.register_buffer('spatial_mask', torch.ones(self.nodes,self.nodes,num_heads,dtype=torch.bool) if Smask_flag else torch.empty(0,dtype=torch.bool))
        self.register_buffer('static_ready', torch.tensor(False))
        self.patchencoder = PatchEncoder(self.features,embed_dim,conv_kernels,conv_stride,conv_if_gc,gconv_hop_num,gconv_alpha)
        self.nodePEencoder = SpatialPositions(Satt_pe_type,self.nodes,self.laplacian_dim,embed_dim)
        self.tseqPEencoder = TemporalPositions(Tatt_pe_type,Tpe_learnable,self.hidden_steps,embed_dim)
        calendar = metadata.input_layout.get('history_features')
        self.calendar_slots = calendar['steps_per_day'] if calendar else 0
        if self.calendar_slots: self.time_embedding = nn.Embedding(self.calendar_slots,embed_dim)
        self.STencoders = nn.ModuleList([STBlock(embed_dim,num_heads,norm_type,att_scale,att_dropout,ffn_dropout) for _ in range(num_layers)])
        effective_skip = skip_dim if skip_conv_flag else embed_dim
        if skip_conv_flag: self.skip_convs = nn.ModuleList([nn.Conv2d(embed_dim,skip_dim,1) for _ in range(num_layers+1)])
        if residual_conv_flag: self.residual_convs = nn.ModuleList([nn.Conv2d(embed_dim,embed_dim,1) for _ in range(num_layers-1)])
        self.lineardecoder = Decoder(effective_skip,self.hidden_steps,output_window,self.outputs)
        self.droput_layer = nn.Dropout(ffn_dropout)

    def bind_static(self, basis, masks):
        with torch.no_grad():
            for target, value in ((self.laplacian_basis,basis),(self.spatial_mask,masks)):
                value = np.asarray(value)
                target.copy_(torch.as_tensor(value,device=target.device,dtype=target.dtype))
            self.static_ready.fill_(True)

    def _run(self, batch, collect):
        source = batch['X']
        if source.ndim != 4 or source.shape[1:] != (self.steps,self.nodes,self.features):
            raise ValueError('MultiSPANS X must match [B,history,nodes,features]')
        if not self.static_ready.item(): raise ValueError('MultiSPANS requires initialized static inputs or a ready checkpoint')
        node_positions = self.nodePEencoder(self.laplacian_basis,self.in_degree,self.out_degree)[None,:,None]
        time_positions = self.tseqPEencoder()[None,None]
        if self.calendar_slots:
            positions = batch['history_features']
            if positions.dtype not in (torch.int32,torch.int64) or positions.shape != (len(source),self.steps,2):
                raise ValueError('MultiSPANS history_features must be integer [B,history,weekday/slot]')
            slots = positions[:,::self.conv_stride,1]
            if torch.any((slots < 0)|(slots >= self.calendar_slots)):
                raise ValueError('MultiSPANS calendar slot is outside one physical day')
            external = self.time_embedding(slots)[:,None]
            node_positions, time_positions = node_positions+external, time_positions+external
        source = self.patchencoder(source.transpose(1,2),self.road_support)
        skip = self.skip_convs[-1](source.permute(0,3,2,1)) if self.skip_conv_flag else source
        maps = []
        for index, block in enumerate(self.STencoders):
            result = block(source,node_positions,time_positions,self.spatial_mask if self.needs_community else None,collect=collect)
            hidden = result[0] if collect else result
            if collect: maps.append(dict(scores=result[1],weights=result[2]))
            skip = skip+(self.skip_convs[index](hidden.permute(0,3,2,1)) if self.skip_conv_flag else hidden)
            if index+1 < len(self.STencoders):
                source = hidden+(self.residual_convs[index](source.permute(0,3,2,1)).permute(0,3,2,1) if self.residual_conv_flag else source)
        skip = skip.permute(0,3,2,1) if self.skip_conv_flag else skip
        prediction = self.lineardecoder(self.droput_layer(skip)).transpose(1,2).contiguous()
        return (prediction,maps) if collect else prediction

    def forward(self, batch): return self._run(batch,False)

    def forward_with_attention(self, batch):
        """Explicit inspection; no state retention or filesystem output."""
        return self._run(batch,True)
