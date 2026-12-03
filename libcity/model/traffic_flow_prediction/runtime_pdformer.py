"""PDFormer with checkpoint-owned patterns, incoming masks and positions."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TokenEmbedding(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.token_embed = nn.Linear(inputs, width)

    def forward(self, values):
        return self.token_embed(values)


class PositionalEncoding(nn.Module):
    def __init__(self, steps, width):
        super().__init__()
        positions = torch.arange(steps).float()[:, None]
        frequency = (torch.arange(0, width, 2).float()*(-math.log(10000.)/width)).exp()
        values = torch.zeros(steps, width)
        values[:, 0::2] = (positions*frequency).sin()
        values[:, 1::2] = (positions*frequency[:width//2]).cos()
        self.register_buffer('pe', values[None])

    def forward(self, values):
        return self.pe[:, :, None]


class LaplacianPE(nn.Module):
    def __init__(self, dimensions, width):
        super().__init__()
        self.embedding_lap_pos_enc = nn.Linear(dimensions, width)

    def forward(self, positions):
        return self.embedding_lap_pos_enc(positions)[None, None]


class DataEmbedding(nn.Module):
    def __init__(self, features, width, position_dim, steps, drop, time, week):
        super().__init__()
        self.time, self.week = time, week
        self.value_embedding = TokenEmbedding(features, width)
        self.position_encoding = PositionalEncoding(steps, width)
        if time:
            self.daytime_embedding = nn.Embedding(1440, width)
        if week:
            self.weekday_embedding = nn.Embedding(7, width)
        self.spatial_embedding = LaplacianPE(position_dim, width)
        self.dropout = nn.Dropout(drop)

    def forward(self, source, positions, calendar):
        values = self.value_embedding(source)
        values = values+self.position_encoding(values)
        if self.time:
            values = values+self.daytime_embedding(calendar[..., 1])[:, :, None]
        if self.week:
            values = values+self.weekday_embedding(calendar[..., 0])[:, :, None]
        return self.dropout(values+self.spatial_embedding(positions))


class DropPath(nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability

    def forward(self, source):
        if not self.training or not self.probability:
            return source
        keep = 1-self.probability
        shape = (len(source),)+(1,)*(source.ndim-1)
        mask = (keep+torch.rand(shape, device=source.device, dtype=source.dtype)).floor()
        return source.div(keep)*mask


def attention(query, key, value, scale, dropout, mask=None):
    with torch.autocast(query.device.type, enabled=False):
        query, key, value = [part.float() if part.dtype in (torch.float16, torch.bfloat16) else part
                             for part in (query, key, value)]
        scores = (query@key.transpose(-1, -2))*scale
        if mask is None:
            weights = scores.softmax(-1)
        else:
            visible = (~mask).any(-1, keepdim=True)
            scores = scores.masked_fill(mask, -torch.inf)
            scores = torch.where(visible, scores, torch.zeros_like(scores))
            weights = scores.softmax(-1).masked_fill(mask, 0.)
        return (dropout(weights) if dropout is not None else weights)@value


class STSelfAttention(nn.Module):
    def __init__(self, width, geographic, semantic, temporal, outputs, bias, drop, attn_drop):
        super().__init__()
        self.heads = dict(geo=geographic, sem=semantic, t=temporal)
        self.head_dim = width//sum(self.heads.values())
        self.scale = self.head_dim**-.5
        self.pattern_q_linears, self.pattern_k_linears, self.pattern_v_linears = [nn.ModuleList(
            nn.Linear(width, geographic*self.head_dim) for _ in range(outputs)) for _ in range(3)]
        for name, heads in self.heads.items():
            for token in ('q', 'k', 'v'):
                setattr(self, name+'_'+token+'_conv', nn.Conv2d(width, heads*self.head_dim, 1, bias=bias))
            setattr(self, name+'_attn_drop', nn.Dropout(attn_drop))
        self.proj = nn.Linear(width, width)
        self.proj_drop = nn.Dropout(drop)

    def project(self, source, branch, token):
        return getattr(self, branch+'_'+token+'_conv')(source.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def split(self, source, branch):
        return source.reshape(*source.shape[:-1], self.heads[branch], self.head_dim).transpose(-3, -2)

    def forward(self, source, patterns, keys, geo_mask, sem_mask):
        batch, steps, nodes, width = source.shape
        query, key, value = [self.split(self.project(source, 't', token).transpose(1, 2), 't') for token in ('q', 'k', 'v')]
        temporal = attention(query, key, value, self.scale, self.t_attn_drop)
        temporal = temporal.transpose(-3, -2).reshape(batch, nodes, steps, -1).transpose(1, 2)
        geo_query, geo_key, geo_value = [self.project(source, 'geo', token) for token in ('q', 'k', 'v')]
        for index, (q_layer, k_layer, v_layer) in enumerate(zip(
                self.pattern_q_linears, self.pattern_k_linears, self.pattern_v_linears, strict=True)):
            # Pattern propagation uses head_dim scaling even though its vectors
            # span all geographic heads. Only geographic keys receive context.
            context = attention(q_layer(patterns[..., index]), k_layer(keys[..., index]),
                                v_layer(keys[..., index]), self.scale, None)
            geo_key = geo_key+context
        geographic = attention(self.split(geo_query, 'geo'), self.split(geo_key, 'geo'), self.split(geo_value, 'geo'),
                               self.scale, self.geo_attn_drop, geo_mask)
        geographic = geographic.transpose(-3, -2).reshape(batch, steps, nodes, -1)
        query, key, value = [self.split(self.project(source, 'sem', token), 'sem') for token in ('q', 'k', 'v')]
        semantic = attention(query, key, value, self.scale, self.sem_attn_drop, sem_mask)
        semantic = semantic.transpose(-3, -2).reshape(batch, steps, nodes, -1)
        return self.proj_drop(self.proj(torch.cat((temporal, geographic, semantic), -1)))


class Mlp(nn.Module):
    def __init__(self, width, ratio, drop):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, int(width*ratio)), nn.Linear(int(width*ratio), width)
        self.drop = nn.Dropout(drop)

    def forward(self, source):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(source)))))


class STEncoderBlock(nn.Module):
    def __init__(self, width, geo, sem, temporal, outputs, ratio, bias, drop, attn_drop, path, normalization):
        super().__init__()
        self.normalization = normalization
        self.norm1, self.norm2 = [nn.LayerNorm(width, eps=1e-6) for _ in range(2)]
        self.st_attn = STSelfAttention(width, geo, sem, temporal, outputs, bias, drop, attn_drop)
        self.drop_path = DropPath(path)
        self.mlp = Mlp(width, ratio, drop)

    def forward(self, source, patterns, keys, geo, sem):
        if self.normalization == 'pre':
            values = source+self.drop_path(self.st_attn(self.norm1(source), patterns, keys, geo, sem))
            return values+self.drop_path(self.mlp(self.norm2(values)))
        values = self.norm1(source+self.drop_path(self.st_attn(source, patterns, keys, geo, sem)))
        return self.norm2(values+self.drop_path(self.mlp(values)))


def historical_patterns(source, size, outputs):
    values = F.pad(source[..., :outputs], (0, 0, 0, 0, size-1, 0))
    return values.unfold(1, size, 1).transpose(-1, -2)


class PDFormer(nn.Module):
    def __init__(self, metadata, input_window, output_window, embed_dim=64, skip_dim=256,
                 geo_num_heads=4, sem_num_heads=2, t_num_heads=2, mlp_ratio=4., qkv_bias=True,
                 drop=0., attn_drop=0., drop_path=.3, enc_depth=6, type_ln='post',
                 add_time_in_day=True, add_day_in_week=True):
        super().__init__()
        integers = (input_window, output_window, embed_dim, skip_dim, geo_num_heads, sem_num_heads, t_num_heads, enc_depth)
        if any(type(value) is not int or value < 1 for value in integers) or embed_dim % (geo_num_heads+sem_num_heads+t_num_heads):
            raise ValueError('PDFormer needs positive dimensions and width divisible by its three head groups')
        if (type(mlp_ratio) not in (int, float) or not math.isfinite(mlp_ratio)
                or not math.isfinite(embed_dim*mlp_ratio) or int(embed_dim*mlp_ratio) < 1):
            raise ValueError('PDFormer MLP ratio must produce a positive finite width')
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1 for value in (drop, attn_drop, drop_path)):
            raise ValueError('PDFormer dropout probabilities must be in [0,1)')
        if type_ln not in ('pre', 'post') or any(type(value) is not bool for value in (qkv_bias, add_time_in_day, add_day_in_week)):
            raise ValueError('PDFormer needs pre/post normalization and boolean embedding/bias switches')
        descriptor = metadata.input_layout.get('pdformer', {})
        self.pattern_size, clusters, position_dim = (descriptor.get(name) for name in ('pattern_size', 'clusters', 'laplacian_dim'))
        if any(type(value) is not int or value < 1 for value in (self.pattern_size, clusters, position_dim)) or self.pattern_size > input_window:
            raise ValueError('PDFormer requires declared pattern/position dimensions and history >= pattern size')
        if (metadata.input_layout.get('kind') != 'window' or min(metadata.num_nodes, metadata.feature_dim, metadata.output_dim) < 1
                or metadata.output_dim > metadata.feature_dim):
            raise ValueError('PDFormer requires continuous node windows with positive feature/target dimensions')
        self.steps, self.horizon = input_window, output_window
        self.nodes, self.features, self.outputs = metadata.num_nodes, metadata.feature_dim, metadata.output_dim
        self.calendar = add_time_in_day or add_day_in_week
        self.register_buffer('pattern_keys', torch.zeros(clusters, self.pattern_size, self.outputs))
        self.register_buffer('laplacian_positions', torch.zeros(self.nodes, position_dim))
        self.register_buffer('geo_mask', torch.ones(self.nodes, self.nodes, dtype=torch.bool))
        self.register_buffer('sem_mask', torch.ones(self.nodes, self.nodes, dtype=torch.bool))
        self.register_buffer('static_ready', torch.tensor(False))
        self.pattern_embeddings = nn.ModuleList(TokenEmbedding(self.pattern_size, embed_dim) for _ in range(self.outputs))
        self.enc_embed_layer = DataEmbedding(self.features, embed_dim, position_dim, input_window, drop, add_time_in_day, add_day_in_week)
        paths = torch.linspace(0, drop_path, enc_depth).tolist()
        self.encoder_blocks = nn.ModuleList(STEncoderBlock(embed_dim, geo_num_heads, sem_num_heads, t_num_heads,
            self.outputs, mlp_ratio, qkv_bias, drop, attn_drop, paths[index], type_ln) for index in range(enc_depth))
        self.skip_convs = nn.ModuleList(nn.Conv2d(embed_dim, skip_dim, 1) for _ in range(enc_depth))
        self.end_conv1, self.end_conv2 = nn.Conv2d(input_window, output_window, 1), nn.Conv2d(skip_dim, self.outputs, 1)

    def bind_static(self, centers, positions, geo_mask, sem_mask):
        arrays = dict(pattern_keys=np.asarray(centers), laplacian_positions=np.asarray(positions),
                      geo_mask=np.asarray(geo_mask), sem_mask=np.asarray(sem_mask))
        with torch.no_grad():
            for name, values in arrays.items():
                target = getattr(self, name)
                target.copy_(torch.as_tensor(values, device=target.device, dtype=target.dtype))
            self.static_ready.fill_(True)

    def forward_with_laplacian(self, batch, positions):
        source = batch['X']
        if source.ndim != 4 or source.shape[1:] != (self.steps, self.nodes, self.features):
            raise ValueError('PDFormer X must match [B, history, nodes, observed features]')
        if not self.static_ready.item() or positions.shape != self.laplacian_positions.shape:
            raise ValueError('PDFormer requires fitted static inputs and aligned Laplacian positions')
        calendar = batch.get('history_features')
        if self.calendar:
            if calendar is None or calendar.shape != (len(source), self.steps, 2) or calendar.dtype != torch.long:
                raise ValueError('PDFormer calendar must be integer [B, history, weekday/minute]')
            if torch.any((calendar[..., 0] < 0) | (calendar[..., 0] >= 7)) or torch.any((calendar[..., 1] < 0) | (calendar[..., 1] >= 1440)):
                raise ValueError('PDFormer calendar tokens are outside weekday/minute vocabularies')
        patterns = historical_patterns(source, self.pattern_size, self.outputs)
        patterns = torch.stack([embedding(patterns[..., index]) for index, embedding in enumerate(self.pattern_embeddings)], -1)
        keys = torch.stack([embedding(self.pattern_keys[..., index]) for index, embedding in enumerate(self.pattern_embeddings)], -1)
        values = self.enc_embed_layer(source, positions, calendar)
        skip = None
        for encoder, projection in zip(self.encoder_blocks, self.skip_convs, strict=True):
            values = encoder(values, patterns, keys, self.geo_mask, self.sem_mask)
            current = projection(values.permute(0, 3, 2, 1))
            skip = current if skip is None else skip+current
        prediction = self.end_conv1(skip.permute(0, 3, 2, 1).relu())
        return self.end_conv2(prediction.permute(0, 3, 2, 1).relu()).permute(0, 3, 2, 1)

    def forward(self, batch):
        return self.forward_with_laplacian(batch, self.laplacian_positions)
