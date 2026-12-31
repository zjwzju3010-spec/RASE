"""Training-only rationale and domain-rule chain ports; all generation audited."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import torch
from knowledgeedit.editors.base import fill_template
from knowledgeedit.adapters.cache import cache_lock

def generate(model,tok,prompt,max_tokens=192):
    ids=tok.encode(prompt,add_special_tokens=True,return_tensors='pt').to(model.device)
    if ids.shape[1]+max_tokens>model.config.max_position_embeddings:raise ValueError('Generation context overflow')
    with torch.no_grad():
        out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                           max_new_tokens=max_tokens,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    return tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip()

def parse_rationale(raw,target):
    match=re.search(r'\[ANSWER\]\s*([^\n]*)',raw,re.I)
    answer=match.group(1).strip() if match else ''
    # Base models may continue another example after answering. Never train on
    # those extra examples; only this explanation before the first answer.
    explanation=raw[:match.start()] if match else raw
    steps=re.findall(r'\[STEP\]\s*(.*?)(?=\[STEP\]|$)',explanation,re.S|re.I)
    steps=[' '.join(x.split()) for x in steps if x.strip()]
    return ' '.join(steps),bool(steps) and answer.casefold().rstrip('.。')==target.casefold().rstrip('.。')

class GeneratedAdapter:
    def __init__(self,model,tok,config,method,cache_dir,**kwargs):
        self.model,self.tok,self.config,self.method=model,tok,config,method
        self.cache_dir=Path(cache_dir);self.cache_dir.mkdir(parents=True,exist_ok=True)
        self.records=[];self.rationales={}
    def prepare(self,bundles):
        if self.method!='sgr_memit':return
        # Called before any edits: rationale targets are frozen from the base.
        for b in bundles:
            facts='\n'.join(fill_template(r['prompt'],r['subject'])+' '+r['target_new'] for r in b['requests'])
            for r in b['requests']:
                q=fill_template(r['prompt'],r['subject'])
                prompt=('The following are explicitly counterfactual experimental facts, not real legal or clinical advice. '
                        'Explain the given answer using ONLY these supplied facts. Do not invent mechanisms, citations or statutes. '
                        'Use [STEP] for a short explanation and [ANSWER] followed by the exact answer. '
                        'Copy the Given answer verbatim; never translate it. 答案必须逐字复制 Given answer，不要翻译。\n'
                        'Format example (fictional registry, unrelated to the task):\n'
                        'Supplied facts: The registry assigns blue to object A.\n'
                        'Question: What color is assigned to object A?\n'
                        'Given answer: blue\n'
                        'Explanation:\n[STEP] The supplied registry directly assigns blue to object A.\n[ANSWER] blue\n'
                        'End of format example. Now explain the following case:\n'
                        f'Supplied facts:\n{facts}\nQuestion: {q}\nGiven answer: {r["target_new"]}\nExplanation:\n')
                digest=hashlib.sha256((self.config['model_name']+prompt).encode()).hexdigest();path=self.cache_dir/(digest+'.json')
                with cache_lock(path):
                    if path.exists():entry=json.loads(path.read_text())
                    else:
                        raw=generate(self.model,self.tok,prompt,self.config.get('generation_max_tokens',192))
                        rationale,valid=parse_rationale(raw,r['target_new'])
                        # Keep every case; explicitly count original-target fallbacks.
                        entry=dict(raw=raw,rationale=rationale,validated=valid,
                                   target=rationale if valid else r['target_new'],fallback_to_supplied_answer=not valid,
                                   provenance='base-model generation, training facts only',input_sha256=digest)
                        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(entry,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
                entry=dict(entry,request_id=r['request_id'])
                self.rationales[r['request_id']]=entry
    def transform(self,requests):
        if self.method=='sgr_memit':
            entries=[self.rationales[r.case_id] for r in requests]
            self.records.extend(entries)
            return [replace(r,target_new=e['target']) for r,e in zip(requests,entries)],dict(
                rationale_requests=len(entries),validated=sum(e['validated'] for e in entries),
                fallbacks=sum(e['fallback_to_supplied_answer'] for e in entries))
        # Domain rules are supplied-template application/substitution, not
        # arbitrary undirected Excel relationships or held-out endpoints.
        main=requests[0];main_q=fill_template(main.prompt,main.subject)
        supplied=f'{main_q} {main.target_new}'
        extras=[];records=[]
        for i,r in enumerate(requests[1:self.config.get('chainedit_chain_cap',8)+1]):
            q=fill_template(r.prompt,r.subject)
            if 'counterfactual' in main_q.lower():
                rule='Designated-link substitution: if the designated drug for X is Y, an attribute of that designated drug is an attribute of Y; it is not an attribute transferred to X.'
                native=q.replace('the drug designated as resembling '+main.subject,main.target_new).replace('the drug designated as interacting with '+main.subject,main.target_new)
                query=f'{rule}\nSupplied link: {supplied}\nQuery the attribute using the new linked entity:\n{native}\nAnswer:'
                aux='Under the designated-link substitution rule, '+q
            else:
                rule='规则应用：将明确提供的新规则代入当前情境；其他前提保持不变。不得从主题相邻推断法条蕴含。'
                query=f'{rule}\n本实验规则：{supplied}\n应用问题：{q}\n仅回答应用结论：'
                aux='按本次更新后的规则作出判断：'+q
            answer=generate(self.model,self.tok,query,self.config.get('generation_max_tokens',48)).split('\n')[0].strip()
            valid=bool(answer) and answer.lower() not in ('none','unknown','无法判断')
            records.append(dict(rule=rule,query=query,auxiliary_prompt=aux,generated_target=answer,accepted=valid,
                                source_request=r.case_id,source='current training prompt and main update only'))
            if valid:extras.append(replace(r,case_id=r.case_id+'#chain',prompt=aux,target_new=answer))
        self.records.extend(records)
        return list(requests)+extras,dict(chain_slots=len(records),chain_filled=len(extras),
            rules='domain-template application/substitution port; not official Wikidata mining',chains=records)
    def state_dict(self):return dict(records=self.records,rationales=self.rationales)
    def load_state_dict(self,s):self.records=list(s['records']);self.rationales=dict(s['rationales'])
    def reset(self):self.records=[]
