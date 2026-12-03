"""Local grid CNN/LSTM with checkpoint-owned semantic vectors and causal rollout."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.runtime_norm import SingletonBatchNorm2d


class SpatialViewConv(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__()
        self.conv=nn.Conv2d(inputs,outputs,3,padding=1)
        self.batch=SingletonBatchNorm2d(outputs)
        self.relu=nn.ReLU()

    def forward(self,values): return self.relu(self.batch(self.conv(values)))


class TemporalView(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__();self.lstm=nn.LSTM(inputs,outputs)
    def forward(self,values): return self.lstm(values)[1][0][0]


class SemanticView(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__();self.fc=nn.Linear(inputs,outputs)
    def forward(self,values): return self.fc(values)


class DMVSTNet(nn.Module):
    def __init__(self,*,metadata,input_window,output_window,local_image_size=5,cnn_hidden_dim_first=32,
                 fc_oup_dim=64,lstm_oup_dim=32,semantic_dim=6):
        super().__init__()
        for name,value in (('input_window',input_window),('output_window',output_window),('local_image_size',local_image_size),
                           ('cnn_hidden_dim_first',cnn_hidden_dim_first),('fc_oup_dim',fc_oup_dim),('lstm_oup_dim',lstm_oup_dim),('semantic_dim',semantic_dim)):
            if type(value) is not int or value<1:
                raise ValueError('DMVSTNet '+name+' must be a positive integer')
        if local_image_size%2!=1: raise ValueError('DMVSTNet local_image_size must be odd')
        layout=metadata.input_layout;shape=layout.get('grid_shape',())
        if layout.get('kind')!='grid_window' or len(shape)!=2 or any(type(value) is not int or value<1 for value in shape):
            raise ValueError('DMVSTNet requires a complete rectangular grid_window')
        self.height,self.width=shape;self.num_nodes=self.height*self.width
        positions=np.asarray(layout.get('node_positions'),dtype=np.float64)
        if (metadata.num_nodes!=self.num_nodes or positions.shape!=(self.num_nodes,) or not np.isfinite(positions).all() or
                not np.array_equal(np.sort(positions),np.arange(self.num_nodes))):
            raise ValueError('DMVSTNet node_positions must be a permutation of all grid cells')
        self.register_buffer('node_positions',torch.tensor(positions,dtype=torch.long))
        self.register_buffer('grid_order',torch.tensor(np.argsort(positions),dtype=torch.long))
        self.feature_dim,self.output_dim=metadata.feature_dim,metadata.output_dim
        if not 1<=self.output_dim<=self.feature_dim: raise ValueError('DMVSTNet targets must be leading observation columns')
        columns=tuple(layout.get('history_features',{}).get('columns',()))
        known=tuple(layout.get('future_feature_names',()))
        if (any(not isinstance(name,str) for name in columns+known) or len(set(columns))!=len(columns) or
                len(set(known))!=len(known) or set(known)-set(columns) or len(columns)!=layout.get('historical_external_dim',0)):
            raise ValueError('DMVSTNet requires distinct historical/known-future covariate names')
        self.history_dim,self.future_dim=len(columns),len(known)
        self.register_buffer('future_positions',torch.tensor([self.feature_dim+columns.index(name) for name in known],dtype=torch.long))
        dimensions=layout.get('semantic_embedding',{}).get('line',{}).get('dimensions',0)
        if type(dimensions) is not int or dimensions<1: raise ValueError('DMVSTNet semantic embedding width is missing')
        vectors=metadata.static_data.get('semantic_embedding')
        if vectors is not None and (vectors.shape!=(self.num_nodes,dimensions) or not np.isfinite(vectors).all()):
            raise ValueError('DMVSTNet semantic vectors must be finite [nodes,dimensions]')
        self.register_buffer('semantic_embedding',torch.tensor(np.array(vectors,copy=True),dtype=torch.float32) if vectors is not None else torch.zeros(self.num_nodes,dimensions))
        self.register_buffer('semantic_ready',torch.tensor(vectors is not None))
        self.input_window,self.output_window=input_window,output_window
        self.local_image_size,self.fc_oup_dim=local_image_size,fc_oup_dim
        self.local_conv1=SpatialViewConv(self.feature_dim+self.history_dim,cnn_hidden_dim_first)
        self.local_conv2=SpatialViewConv(cnn_hidden_dim_first,cnn_hidden_dim_first)
        self.local_conv3=SpatialViewConv(cnn_hidden_dim_first,cnn_hidden_dim_first)
        self.fc1=nn.Linear(cnn_hidden_dim_first*local_image_size**2,fc_oup_dim)
        self.temporalLayers=TemporalView(fc_oup_dim,lstm_oup_dim)
        self.semanticLayer=SemanticView(dimensions,semantic_dim)
        self.fc2=nn.Linear(lstm_oup_dim+semantic_dim,self.output_dim)

    def spatial_forward(self,patches):
        return self.fc1(self.local_conv3(self.local_conv2(self.local_conv1(patches))).flatten(1))

    def predict_one(self,values):
        batch,steps=values.shape[:2];size=self.local_image_size
        grid=values.index_select(2,self.grid_order).reshape(batch*steps,self.height,self.width,-1).permute(0,3,1,2)
        padded=F.pad(grid,(size//2,)*4)
        patches=padded.unfold(2,size,1).unfold(3,size,1)
        features=[]
        if self.training:
            # Preserve original per-cell BN statistics and row-major update order.
            for node in range(self.num_nodes): features.append(self.spatial_forward(patches[:,:,node//self.width,node%self.width]))
            features=torch.stack(features)
        else:
            # Eval BN is independent per patch. Bound CNN activations rather than
            # materializing every node/time patch and hidden feature together.
            cells=max(1,256//(batch*steps))
            for start in range(0,self.num_nodes,cells):
                nodes=torch.arange(start,min(start+cells,self.num_nodes),device=values.device)
                selected=patches[:,:,nodes//self.width,nodes%self.width].permute(2,0,1,3,4)
                selected=selected.reshape(-1,values.shape[-1],size,size)
                embedded=torch.cat([self.spatial_forward(part) for part in selected.split(256)])
                features.append(embedded.reshape(len(nodes),batch*steps,self.fc_oup_dim))
            features=torch.cat(features)
        sequence=features.reshape(self.num_nodes,batch,steps,self.fc_oup_dim).permute(2,1,0,3).reshape(steps,batch*self.num_nodes,self.fc_oup_dim)
        temporal=self.temporalLayers(sequence).reshape(batch,self.num_nodes,-1)
        semantic=self.semanticLayer(self.semantic_embedding.index_select(0,self.grid_order)).expand(batch,-1,-1)
        return self.fc2(torch.cat((temporal,semantic),-1)).index_select(1,self.node_positions)

    def forward(self,inputs):
        if not self.semantic_ready.item(): raise ValueError('DMVSTNet semantic vectors are not fitted or loaded')
        values=inputs['X'];batch=values.shape[0]
        if values.ndim!=4 or values.shape[1:]!=(self.input_window,self.num_nodes,self.feature_dim):
            raise ValueError('DMVSTNet X must have shape [B,input_window,N,F]')
        history,future=inputs.get('history_features'),inputs.get('future_features')
        if self.history_dim:
            if history is None or history.shape!=(batch,self.input_window,self.history_dim): raise ValueError('DMVSTNet historical covariates have the wrong shape')
            values=torch.cat((values,history.to(values.dtype)[:,:,None].expand(-1,-1,self.num_nodes,-1)),-1)
        if self.future_dim and (future is None or future.shape!=(batch,self.output_window,self.future_dim)):
            raise ValueError('DMVSTNet known-future covariates have the wrong shape')
        predictions=[]
        for step in range(self.output_window):
            prediction=self.predict_one(values);predictions.append(prediction)
            if step+1<self.output_window:
                following=torch.cat((prediction[:,None],values[:,-1:,:,self.output_dim:]),-1)
                if self.future_dim:
                    following=following.scatter(-1,self.future_positions.expand(batch,1,self.num_nodes,-1),
                        future[:,step:step+1,None].to(following.dtype).expand(-1,-1,self.num_nodes,-1))
                values=torch.cat((values[:,1:],following),1)
        return torch.stack(predictions,1)
