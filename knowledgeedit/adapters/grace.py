"""GRACE codebook port: same scoring boundary as target optimization."""
from types import SimpleNamespace
import torch
from torch import nn
from knowledgeedit.adapters.vendor.grace_core import _wrap_once
from knowledgeedit.adapters.prompt_scope import prompt_spans
from knowledgeedit.editors.base import fill_template

class GraceAdapter:
    def __init__(self,model,tok,config,**kwargs):
        self.model,self.tok=model,tok
        self.hp=SimpleNamespace(**config)
        model.requires_grad_(False)
        self.adapter=_wrap_once(model,self.hp)
        self.hits=0
        self.adapter.forward_hits=0
    def apply(self,requests):
        records=[]
        for request in requests:
            prompt=fill_template(request.prompt,request.subject)
            prefix=self.tok.encode(prompt,add_special_tokens=True)
            suffix=self.tok.encode(request.target_new,add_special_tokens=False)
            ids=torch.tensor([prefix+suffix],device=self.model.device)
            spans=[(len(prefix),len(suffix))]
            a=self.adapter
            with torch.no_grad(),prompt_spans(spans):
                a._capture={}
                self.model(input_ids=ids,attention_mask=torch.ones_like(ids))
                key,warm=a._capture['key'],a._capture['warm']
            index=a.plan_entry(key,request.target_new)
            if self.hp.val_init=='warm':
                with torch.no_grad():a.values[index].copy_(warm)
            a._capture=None
            opt=torch.optim.Adam([a.values[index]],lr=self.hp.edit_lr)
            losses=[];grad_norm=None
            with prompt_spans(spans):
                for step in range(self.hp.n_iter):
                    opt.zero_grad()
                    logits=self.model(input_ids=ids,attention_mask=torch.ones_like(ids)).logits
                    loss=nn.functional.cross_entropy(logits[0,len(prefix)-1:-1].float(),ids[0,len(prefix):],reduction='sum')
                    if not torch.isfinite(loss):raise FloatingPointError('GRACE nonfinite loss')
                    loss.backward();grad_norm=float(a.values[index].grad.norm())
                    opt.step();losses.append(float(loss.detach()))
                    if losses[-1]<self.hp.early_stop_nll:break
            records.append(dict(request_id=request.case_id,losses=losses,grad_norm=grad_norm,entry=index))
        return dict(method='grace',requests_consumed=len(requests),codebook_size=len(self.adapter.keys),training=records)
    def state_dict(self):
        a=self.adapter
        return dict(keys=[x.cpu() for x in a.keys],values=[x.detach().cpu() for x in a.values],eps=list(a.eps),labels=list(a.labels))
    def load_state_dict(self,s):
        a=self.adapter;device=self.model.device
        a.keys=[x.to(device) for x in s['keys']]
        a.values=nn.ParameterList([nn.Parameter(x.to(device)) for x in s['values']])
        a.eps=list(s['eps']);a.labels=list(s['labels']);a._capture=None
    def reset(self):self.load_state_dict(dict(keys=[],values=[],eps=[],labels=[]))
