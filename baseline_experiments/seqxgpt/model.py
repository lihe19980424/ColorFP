"""Official shared-CNN/Transformer architecture adapted from four to N proxies.

Reference: upstream/SeqXGPT/SeqXGPT/model.py (Apache-2.0).
The original CRF transitions remain zero because training uses token CE only;
inference is therefore Viterbi on BMES-constrained emission scores.
"""
from collections import Counter
import torch
from torch import nn


def bmes_targets(length, label):
    if length < 1:
        raise ValueError('Empty feature sequence')
    if length == 1:
        return [4*label+3]
    return [4*label]+[4*label+1]*(length-2)+[4*label+2]


def transition_mask(classes):
    tags=4*classes
    allowed=torch.zeros(tags,tags,dtype=torch.bool)
    for i in range(tags):
        for j in range(tags):
            a,b=i%4,j%4
            allowed[i,j]=(a in (0,1) and b in (1,2) and i//4==j//4) or (a in (2,3) and b in (0,3))
    return allowed


def decode(emissions, lengths):
    """CRF-equivalent zero-transition Viterbi; padding never affects decoding."""
    batch,steps,tags=emissions.shape
    mask=transition_mask(tags//4).to(emissions.device)
    transitions=torch.where(mask,0.,-10000.)
    score=emissions[:,0]
    history=[]
    for t in range(1,steps):
        candidate=score[:,:,None]+transitions[None]
        value,index=candidate.max(dim=1)
        next_score=value+emissions[:,t]
        score=torch.where((t<lengths)[:,None],next_score,score)
        history.append(index)
    last=score.argmax(dim=-1)
    paths=[]
    history=torch.stack(history).cpu() if history else None
    for b,n in enumerate(lengths.tolist()):
        tag=int(last[b]);path=[tag]
        for t in range(n-2,-1,-1):
            tag=int(history[t,b,tag]);path.append(tag)
        paths.append(list(reversed(path)))
    return paths


def majority(path):
    # Counter preserves earliest occurrence to resolve ties, as upstream does.
    return Counter(tag//4 for tag in path).most_common(1)[0][0]


class SeqXGPT(nn.Module):
    def __init__(self, proxies=2,classes=8,max_length=1024):
        super().__init__()
        layers=[];channels=1
        for dim,k in [(64,5),(128,3),(128,3),(128,3),(64,3)]:
            layers.extend([nn.Conv1d(channels,dim,k,padding=k//2,bias=False),nn.Dropout(0.),nn.ReLU()]);channels=dim
        self.conv=nn.Sequential(*layers)
        width=64*proxies
        self.norm=nn.LayerNorm(width)
        layer=nn.TransformerEncoderLayer(width,16,512,0.1,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.dropout=nn.Dropout(.1);self.classifier=nn.Linear(width,4*classes)
        # Preserve the nonstandard exponent used by the official implementation.
        pos=torch.arange(max_length,dtype=torch.float32)[:,None]
        dims=torch.arange(width,dtype=torch.float32)[None,:]
        angles=pos/(10000**(2*dims/width))
        encoding=torch.where((torch.arange(width)%2)[None,:]==0,angles.sin(),angles.cos())
        self.register_buffer('position_encoding',encoding)

    def forward(self,features,lengths):
        b,s,p=features.shape
        hidden=self.conv(features.transpose(1,2).reshape(b*p,1,s))
        hidden=hidden.reshape(b,p,64,s).permute(0,3,1,2).reshape(b,s,p*64)
        hidden=self.norm(hidden+self.position_encoding[:s])
        padding=torch.arange(s,device=features.device)[None,:]>=lengths[:,None]
        return self.classifier(self.dropout(self.encoder(hidden,src_key_padding_mask=padding)))
