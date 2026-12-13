import copy
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
COMPONENTS=("I","C","M")

class SharedTransformer(nn.Module):
    def __init__(self, dimensions, width=16):
        super().__init__()
        self.batch_projection = nn.ModuleDict({c:nn.Linear(dimensions[c][0],width) for c in COMPONENTS})
        self.candidate_projection = nn.ModuleDict({c:nn.Linear(width+dimensions[c][1]+dimensions[c][2]+1,width) for c in COMPONENTS})
        self.task = nn.Embedding(3,width)
        def encoder():
            return nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,
                dropout=0.,activation='gelu',batch_first=True),1)
        self.batch_encoder = encoder(); self.candidate_encoder = encoder()
        self.gain_head = nn.Linear(width,1)

    def forward(self, component, batch, candidate, context, marker):
        b,k,n,f = batch.shape
        h = self.batch_encoder(self.batch_projection[component](batch.reshape(b*k,n,f))).mean(1).reshape(b,k,-1)
        h = self.candidate_projection[component](torch.cat((h,candidate,context[:,None,:].expand(-1,k,-1),marker),-1))
        h = self.candidate_encoder(h+self.task.weight[COMPONENTS.index(component)])
        raw = self.gain_head(h).squeeze(-1)
        return torch.cat((torch.zeros_like(raw[:,:1]),raw[:,1:]),1)


class IndependentBank(nn.Module):
    """Same task network architecture but no parameters shared across tasks."""
    def __init__(self,dimensions,width=16):
        super().__init__();initial=SharedTransformer(dimensions,width)
        self.networks=nn.ModuleDict({c:copy.deepcopy(initial) for c in COMPONENTS})
    def forward(self,c,*x):return self.networks[c](c,*x)


def decide(pred,mask,lam,threshold,disabled=False):
    if disabled:return 0
    scores=pred.mean(0)-lam*pred.std(0)
    scores=np.where(mask,scores,-np.inf);scores[0]=0
    i=int(np.argmax(scores));return i if i and scores[i]>threshold else 0


def validation_score(rows,preds,norm,lam,threshold,disabled=False,targets=None):
    group=defaultdict(lambda:defaultdict(list));switch=[]
    for i,row in enumerate(rows):
        a=decide(preds[:,i],row['legal_mask'],lam,threshold,disabled)
        target=labels(row,norm) if targets is None else targets[i]
        group[row['configuration']][row['instance']].append(float(target[a]));switch.append(a!=0)
    per={c:float(np.mean([np.mean(x) for x in instances.values()])) for c,instances in group.items()}
    return {'mean_gain':float(np.mean(list(per.values()))),'switch_fraction':float(np.mean(switch)),'per_configuration':per}

legacy_learning=SimpleNamespace(validation_score=validation_score)

def choose_gates(rows, pred, targets, scale, settings):
    choices=[]
    for lam in settings['gate_lambda']:
        for threshold in settings['gate_threshold_scaled']:
            q=legacy_learning.validation_score(rows,pred,None,lam,threshold,targets=targets/scale)
            choices.append(dict(q,lambda_value=lam,threshold_scaled=threshold,disabled=False))
    choices.append({'mean_gain':0.,'switch_fraction':0.,'per_configuration':{c:0. for c in settings['configurations']},
                    'lambda_value':0.,'threshold_scaled':0.,'disabled':True})
    best=min(choices,key=lambda v:(-v['mean_gain'],v['switch_fraction'],v['lambda_value'],v['threshold_scaled'],not v['disabled']))
    best['lambda']=best.pop('lambda_value')
    best['mean_raw_gain']=best['mean_gain']*scale
    best['per_configuration_raw_gain']={c:x*scale for c,x in best['per_configuration'].items()}
    return best
