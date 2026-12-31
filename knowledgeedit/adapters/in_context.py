"""IKE demonstrations and ICE factual context with time-causal retrieval.

Adaptations: multilingual dense retriever, query-only retrieval for all probes,
training-only demonstration construction (copy/update/retain; no held-out gold).
"""
import copy
import hashlib
import torch
from knowledgeedit.editors.base import fill_template

class InContextAdapter:
    def __init__(self,model,tok,config,development_bundles,method,**kwargs):
        from sentence_transformers import SentenceTransformer
        self.model,self.tok,self.config,self.method=model,tok,config,method
        self.encoder=SentenceTransformer(config['sentence_model_path'],device='cpu',local_files_only=bool(config.get('local_files_only', False)))
        self.memory=[];self.vectors=[];self.query_cache={};self.diagnostics=[]
        self.demonstrations=[]
        if method=='ike':
            # Every statement and answer is a development TRAINING fact; the
            # counterfactual paraphrase/retain examples below are algorithmic.
            for bundle in development_bundles:
                rows=bundle['requests']
                for i,r in enumerate(rows):
                    prompt=fill_template(r['prompt'],r['subject']);fact=prompt+' '+r['target_new']
                    self.demonstrations.append(dict(query=prompt,text=f'New Fact: {fact}\nPrompt: {fact}\n\n',source=bundle['case_id']))
                    self.demonstrations.append(dict(query=prompt,text=f'New Fact: {fact}\nPrompt: Apply the new fact: {prompt} {r["target_new"]}\n\n',source=bundle['case_id']))
                    if len(rows)>1:
                        other=rows[(i+1)%len(rows)];q=fill_template(other['prompt'],other['subject'])
                        self.demonstrations.append(dict(query=q,text=f'New Fact: {fact}\nOther supplied fact: {q} {other["target_new"]}\nPrompt: {q} {other["target_new"]}\n\n',source=bundle['case_id']))
            self.demo_vectors=self.encode([r['query'] for r in self.demonstrations])
        model._ke_prompt_augmenter=self.augment
    def encode(self,texts):
        return self.encoder.encode(texts,convert_to_tensor=True,normalize_embeddings=True,show_progress_bar=False).cpu()
    def apply(self,requests):
        entries=[dict(request_id=r.case_id,prompt=fill_template(r.prompt,r.subject),answer=r.target_new) for r in requests]
        vectors=self.encode([r['prompt'] for r in entries])
        self.memory.extend(entries);self.vectors.extend(vectors)
        self.query_cache.clear()
        return dict(method=self.method,requests_consumed=len(entries),memory_entries=len(self.memory))
    def augment(self,prompt):
        if not self.memory:return prompt
        if prompt in self.query_cache:return self.query_cache[prompt]
        query=self.encode([prompt])[0]
        scores=torch.stack(self.vectors)@query
        ids=sorted(range(len(self.memory)),key=lambda i:(-float(scores[i]),-i))[:self.config['retrieval_top_k']]
        budget=min(self.config['context_token_budget'],getattr(self.model.config,'max_position_embeddings',8192)-256)-16
        if len(self.tok.encode(prompt))>=budget:raise ValueError('Query exceeds context budget; cannot truncate evaluation question')
        blocks=[];used=[]
        def add(text):
            if len(self.tok.encode(''.join(blocks)+text+prompt))<=budget:
                blocks.append(text);return True
            return False
        for i in ids:
            r=self.memory[i]
            block=f"New Fact: {r['prompt']} {r['answer']}\n" if self.method=='ike' else f"Assume the following supplied update is true: {r['prompt']} {r['answer']}\n"
            if add(block):used.append(r['request_id'])
        demo_ids=[]
        if self.method=='ike' and len(self.demonstrations):
            ds=self.demo_vectors@query
            for i in sorted(range(len(ds)),key=lambda i:-float(ds[i]))[:self.config['demonstration_k']]:
                if add(self.demonstrations[i]['text']):demo_ids.append(i)
        result=''.join(blocks)+('Prompt: ' if self.method=='ike' else 'Question: ')+prompt
        # Budget accounts for the small fixed final marker as well.
        if len(self.tok.encode(result))>budget:raise ValueError('Context exceeded configured budget')
        self.query_cache[prompt]=result
        self.diagnostics.append(dict(query_sha256=hashlib.sha256(prompt.encode()).hexdigest(),memory_size=len(self.memory),retrieved=used,demonstrations=demo_ids,tokens=len(self.tok.encode(result))))
        return result
    def state_dict(self):return dict(memory=copy.deepcopy(self.memory),vectors=[v.cpu() for v in self.vectors],retrieval_log=list(self.diagnostics))
    def load_state_dict(self,s):
        self.memory=copy.deepcopy(s['memory']);self.vectors=[v.cpu() for v in s['vectors']];self.diagnostics=list(s['retrieval_log']);self.query_cache.clear()
    def reset(self):self.load_state_dict(dict(memory=[],vectors=[],retrieval_log=[]))
