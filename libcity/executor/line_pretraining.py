"""Bounded conditional negative sampling and deterministic LINE initialization."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.data.semantic_graph import line_distributions
from libcity.model.road_representation.runtime_line import LINE


def negative_nodes(sources,targets,probabilities,count,generator):
    weights=probabilities[None].expand(len(sources),-1).clone()
    weights.scatter_(1,sources[:,None],0.);weights.scatter_(1,targets[:,None],0.)
    valid=weights.sum(1)>0
    if count==0: return sources.new_empty((len(sources),0)),valid[:,None].expand(-1,0)
    weights[~valid,0]=1.
    values=torch.multinomial(weights,count,replacement=True,generator=generator)
    return values,valid[:,None].expand(-1,count)


def line_objective(model,sources,targets,negatives,valid):
    positive=model(dict(I=sources,J=targets))
    if negatives.shape[1]:
        logits=model(dict(I=sources[:,None].expand_as(negatives).reshape(-1),J=negatives.reshape(-1))).reshape_as(negatives)
        negative=torch.where(valid,F.logsigmoid(-logits),torch.zeros_like(logits)).sum(-1)
    else: negative=torch.zeros_like(positive)
    return -(F.logsigmoid(positive)+negative).mean()


def fit_line_embeddings(weights,*,dimensions=32,order=2,negative_samples=5,batch_size=5,epochs=2,learning_rate=.025,negative_power=.75,seed=0):
    for name,value,minimum in [('dimensions',dimensions,1),('order',order,1),('negative_samples',negative_samples,0),('batch_size',batch_size,1),('epochs',epochs,1),('seed',seed,0)]:
        if type(value) is not int or value<minimum: raise ValueError('LINE '+name+' is invalid')
    if order not in (1,2) or not math.isfinite(learning_rate) or learning_rate<=0: raise ValueError('LINE order or learning rate is invalid')
    edges,probabilities,noise=line_distributions(weights,negative_power)
    generator=torch.Generator(device='cpu').manual_seed(seed)
    edges=torch.from_numpy(edges);probabilities=torch.from_numpy(probabilities);noise=torch.from_numpy(noise)
    steps=positives=negatives_used=0;final_loss=0.
    # Module construction uses CPU RNG; fitting never advances the experiment.
    with torch.random.fork_rng(devices=[]),torch.device('cpu'):
        model=LINE(metadata=DatasetMetadata('semantic',len(weights)),embedding_dim=dimensions,order='first' if order==1 else 'second').float()
        with torch.no_grad():
            if order==2: model.embed.context_emb.weight.uniform_(-.5/dimensions,.5/dimensions,generator=generator)
            model.embed.node_emb.weight.uniform_(-.5/dimensions,.5/dimensions,generator=generator)
        optimizer=torch.optim.SGD(model.parameters(),lr=learning_rate,momentum=.9,nesterov=True)
        for _ in range(epochs):
            for start in range(0,edges.shape[1],batch_size):
                size=min(batch_size,edges.shape[1]-start)
                chosen=torch.multinomial(probabilities,size,replacement=True,generator=generator)
                sources,targets=edges[:,chosen]
                negative,valid=negative_nodes(sources,targets,noise,negative_samples,generator)
                optimizer.zero_grad(set_to_none=True)
                loss=line_objective(model,sources,targets,negative,valid)
                if not torch.isfinite(loss): raise ValueError('LINE pretraining loss is nonfinite')
                loss.backward();optimizer.step()
                steps+=1;positives+=size;negatives_used+=int(valid.sum());final_loss=float(loss.detach())
        embedding=model.embed.node_emb if order==1 else model.embed.context_emb
        vectors=embedding.weight.detach().numpy().copy()
    if not np.isfinite(vectors).all(): raise ValueError('LINE produced nonfinite semantic vectors')
    return vectors,dict(optimizer_steps=steps,positive_samples=positives,valid_negative_samples=negatives_used,
        final_loss=final_loss,order=order,epochs=epochs,seed=seed)
