"""Node vectors fitted by an external optimizer."""
import math

import torch
from torch import nn


class WalkEmbeddings(nn.Module):
    def __init__(self,*,metadata,algorithm,output_dim=128,num_walks=10,walk_length=80,p=1.,q=1.,restart=0.):
        super().__init__()
        if min(output_dim,num_walks,walk_length)<1 or not all(math.isfinite(v) and v>0 for v in (p,q)) or not 0<=restart<=1:
            raise ValueError('Walk embeddings require positive dimensions/walks/length/p/q and restart in [0,1]')
        self.algorithm,self.num_walks,self.walk_length = algorithm,num_walks,walk_length
        self.p,self.q,self.restart = float(p),float(q),float(restart)
        self.register_buffer('vectors',torch.zeros(metadata.num_nodes,output_dim))
        self.register_buffer('fitted',torch.tensor(False))

    def embeddings(self):
        if not bool(self.fitted):
            raise ValueError('Walk embeddings have not been fitted')
        return self.vectors

    def forward(self,batch):
        return self.embeddings()[batch['node_indices']]


def create_node2vec(*,metadata,output_dim=128,num_walks=10,walk_length=80,p=2.,q=1.):
    return WalkEmbeddings(metadata=metadata,algorithm='node2vec',output_dim=output_dim,num_walks=num_walks,walk_length=walk_length,p=p,q=q)


def create_deepwalk(*,metadata,output_dim=128,num_walks=10,walk_length=80,restart=0.):
    return WalkEmbeddings(metadata=metadata,algorithm='deepwalk',output_dim=output_dim,num_walks=num_walks,walk_length=walk_length,restart=restart)
