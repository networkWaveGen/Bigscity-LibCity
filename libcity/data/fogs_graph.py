"""Physical training profiles and the original temporally constrained FOGS walks."""
import numpy as np

from libcity.data.calendar_bundle import calendar_positions
from libcity.data.walk_graph import WalkCorpus


def training_profiles(history,clock,end,interval):
    """Weekly nonzero means and their original seven-weekday daily average."""
    history=np.asarray(history,dtype=np.float64);clock=np.asarray(clock)
    if history.ndim!=3 or not all(history.shape) or clock.shape!=(len(history),):
        raise ValueError('FOGS profiles require [time,node,target] and aligned timestamps')
    if type(end) is not int or not 0<end<=len(history):
        raise ValueError('FOGS profile training boundary must select a nonempty prefix')
    positions=calendar_positions(clock[:end],interval);slots=86400//interval
    observed=history[:end]
    if np.isinf(observed).any(): raise ValueError('FOGS training profile cannot contain infinities')
    phases=positions[:,0]*slots+positions[:,1]
    valid=np.isfinite(observed)&(observed!=0)
    total=np.zeros((7*slots,*observed.shape[1:]),dtype=np.float64)
    count=np.zeros(total.shape,dtype=np.int64)
    np.add.at(total,phases,np.where(valid,observed,0.));np.add.at(count,phases,valid)
    if not np.isfinite(total).all(): raise ValueError('FOGS training profile sums overflowed')
    profile=np.divide(total,count,out=np.zeros_like(total),where=count>0).transpose(1,0,2)
    daily=(profile.reshape(history.shape[1],7,slots,history.shape[2])/7).sum(axis=1)
    return profile,daily,dict(fit_steps=end,weekly_slots=7*slots,slots_per_day=slots,
        observed_nonzero_values=int(valid.sum()),empty_node_phase_targets=int(np.count_nonzero(count==0)),
        phase_basis='UTC Monday=0; actual time_intervals',empty_phase_value=0.,zeros_excluded_from_profile=True)


def daily_baseline_lookup(daily,constant=5.):
    """Prepare the previous-nonzero phase and constant fallback once per prior."""
    daily=np.asarray(daily,dtype=np.float64)
    if daily.ndim!=3 or not all(daily.shape) or not np.isfinite(daily).all():
        raise ValueError('FOGS daily prior must be finite [node,day slot,target]')
    if type(constant) not in (int,float) or not np.isfinite(constant) or constant<=0:
        raise ValueError('FOGS baseline constant must be finite and positive')
    previous=np.maximum.accumulate(np.where(daily!=0,np.arange(daily.shape[1])[None,:,None],-1),axis=1)
    prior=np.take_along_axis(daily,np.maximum(previous,0),axis=1)
    return np.where(previous>=0,prior,float(constant))


def baseline_from_history(history,prior):
    """Choose recent measurements with a prepared raw prior for this time slot."""
    history=np.asarray(history,dtype=np.float64);prior=np.asarray(prior,dtype=np.float64)
    if history.ndim!=3 or not all(history.shape) or prior.shape!=history.shape[1:]:
        raise ValueError('FOGS baseline requires [history,node,target] and [node,target] prior')
    if np.isinf(history).any() or not np.isfinite(prior).all() or np.any(prior==0):
        raise ValueError('FOGS baseline needs finite nonzero priors and no infinite observations')
    valid=np.isfinite(history)&(history!=0)
    latest=np.where(valid,np.arange(len(history))[:,None,None],-1).max(axis=0)
    last=np.take_along_axis(history,np.maximum(latest,0)[None],axis=0)[0]
    return np.where(latest>=0,last,prior)


def trend_baseline(history,daily,slot,constant=5.):
    """Convenience API; datasets reuse a precomputed daily lookup instead."""
    daily=np.asarray(daily)
    if daily.ndim!=3 or type(slot) not in (int,np.int64,np.int32) or not 0<=slot<daily.shape[1]:
        raise ValueError('FOGS baseline slot is out of range')
    return baseline_from_history(history,daily_baseline_lookup(daily,constant)[:,int(slot)])


def temporal_similarity(profile):
    """exp(-(L2/std(L2))**2), with zero diagonal and explicit zero-spread limits."""
    profile=np.asarray(profile,dtype=np.float64)
    if profile.ndim!=2 or not all(profile.shape) or not np.isfinite(profile).all():
        raise ValueError('FOGS temporal similarity requires finite [node,weekly phase]')
    nodes=len(profile);distance=np.zeros((nodes,nodes),dtype=np.float64)
    for left in range(nodes):
        delta=profile[left+1:]-profile[left]
        peak=np.max(np.abs(delta),axis=1,initial=0.)
        normalized=np.divide(delta,peak[:,None],out=np.zeros_like(delta),where=peak[:,None]>0)
        distance[left,left+1:]=distance[left+1:,left]=peak*np.sqrt(np.square(normalized).sum(axis=1))
    if not np.isfinite(distance).all(): raise ValueError('FOGS profile distances overflowed')
    mask=~np.eye(nodes,dtype=bool);known=distance[mask];similarity=np.zeros_like(distance)
    if len(known):
        peak=known.max()
        if peak==0: similarity[mask]=1.
        else:
            scaled=known/peak;spread=scaled.std()
            if spread>0: similarity[mask]=np.exp(-np.square(scaled/spread))
            else: similarity[mask]=(known==0).astype(np.float64)
    return similarity


def top_neighbours(values,count,*,directed):
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=2 or not len(values) or values.shape[0]!=values.shape[1] or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('FOGS neighbours require a nonnegative finite square similarity')
    if type(count) is not int or count<0 or type(directed) is not bool:
        raise ValueError('FOGS neighbour count/direction are invalid')
    result=np.zeros_like(values,dtype=bool)
    for row in range(len(values)):
        scores=values[row].copy();scores[row]=-np.inf
        indices=np.argsort(-scores,kind='stable')[:min(count,len(values)-1)]
        result[row,indices]=True
    return result if directed else result|result.T


def learned_similarity(vectors,count,*,directed):
    vectors=np.asarray(vectors,dtype=np.float64)
    if vectors.ndim!=2 or not all(vectors.shape) or not np.isfinite(vectors).all() or type(directed) is not bool:
        raise ValueError('FOGS learned graph requires finite node vectors')
    peak=np.abs(vectors).max(axis=1)
    scaled=np.divide(vectors,peak[:,None],out=np.zeros_like(vectors),where=peak[:,None]>0)
    norm=np.sqrt(np.square(scaled).sum(axis=1))
    unit=np.divide(scaled,norm[:,None],out=np.zeros_like(scaled),where=norm[:,None]>0)
    cosine=.5+.5*np.clip(unit@unit.T,-1.,1.)
    cosine[(norm[:,None]==0)|(norm[None,:]==0)]=0.;np.fill_diagonal(cosine,0.)
    selected=top_neighbours(cosine,count,directed=True)
    weights=np.where(selected,cosine,0.);total=weights.sum(axis=1,keepdims=True)
    weights=np.divide(weights,total,out=np.zeros_like(weights),where=total>0)
    return weights if directed else np.maximum(weights,weights.T)


def fused_adjacency(spatial,learned):
    spatial=np.asarray(spatial,dtype=np.float64);learned=np.asarray(learned,dtype=np.float64)
    if spatial.ndim!=2 or not len(spatial) or spatial.shape[0]!=spatial.shape[1] or learned.shape!=spatial.shape:
        raise ValueError('FOGS fusion requires two aligned square graphs')
    if not np.isfinite(spatial).all() or not np.isfinite(learned).all() or np.any(spatial<0) or np.any(learned<0):
        raise ValueError('FOGS fusion requires finite nonnegative graphs')
    nodes=len(spatial);graph=np.zeros((4,nodes,4,nodes),dtype=np.float64);identity=np.eye(nodes)
    for step in range(4): graph[step,:,step,:]=spatial if step in (1,2) else learned
    for left,right in ((0,1),(1,2),(2,3),(0,2),(1,3)):
        graph[left,:,right,:]=graph[right,:,left,:]=identity
    graph[0,:,3,:]=graph[3,:,0,:]=learned
    graph=graph.reshape(4*nodes,4*nodes);np.fill_diagonal(graph,1.)
    return graph


class FOGSWalkCorpus(WalkCorpus):
    """Original start-conditioned rejection; fallback proposals are first-order."""
    def __init__(self,metadata,temporal,*,retries=20,**options):
        super().__init__(metadata,algorithm='node2vec',**options)
        temporal=np.asarray(temporal)
        nodes=metadata.num_nodes
        if temporal.shape!=(nodes,nodes) or temporal.dtype!=np.bool_ or type(retries) is not int or retries<0:
            raise ValueError('FOGS temporal walk support/retry count is invalid')
        self.temporal=temporal.copy();self.temporal.setflags(write=False);self.retries=retries

    def sample_node(self,previous,current,numpy,*,start=None):
        node=super().sample_node(previous,current,numpy,start=start)
        count=0
        while node!=start and not self.temporal[start,node] and count<self.retries:
            count+=1
            node=super().sample_node(-1,current,numpy,start=start)
        return node
