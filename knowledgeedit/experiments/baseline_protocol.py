"""Shared, explicit training-only input boundary for the eleven-baseline suite.

These utilities prepare requests; they do not claim that every legacy backend
already consumes them or implements checkpointing.
"""
from dataclasses import replace

from knowledgeedit.editors.base import EditRequest, fill_template


BASELINES = ('rome','memit','alphaedit','ft','grace','ike','ice',
             'sgr_memit','chainedit','lyaplock','prune')
DISPLAY = dict(zip(BASELINES, ('ROME','MEMIT','AlphaEdit','FT','GRACE','IKE','ICE',
                              'SGR-Edit*','ChainEdit*','LyapLock','PRUNE')))


def expand_training_request(request):
    """Main first, then supplied cascade order; no nested re-expansion."""
    rows=[replace(request,cascade_train=[],neighbor_ids=[],neighbor_subjects=[],optimization_role='main')]
    for index,pair in enumerate(request.cascade_train):
        if not pair.target_new.strip():raise ValueError('Empty cascade supervision')
        rows.append(EditRequest(case_id=f'{request.case_id}#{pair.edge_id}#{index}',
            prompt=pair.prompt,subject=pair.subject,target_new=pair.target_new,
            target_old=pair.target_old,optimization_role='cascade'))
    return rows


def training_bundle(ds, case_id):
    """Whitelist fields instead of serializing a case's raw record or graph."""
    case=ds.cases_by_id[case_id]
    main=EditRequest(case_id=case_id,unit_id=case.unit_id,prompt=case.rewrite.prompt,
        subject=case.rewrite.subject,target_new=case.rewrite.target_new,target_old=case.rewrite.target_old)
    rows=[dict(request_id=case_id,role='main',prompt=main.prompt,subject=main.subject,
        target_new=main.target_new,target_old=main.target_old)]
    for index,pair in enumerate(ds.cascade_pairs_for(case_id,'train')):
        if not pair['target_new'].strip():raise ValueError('Empty cascade supervision')
        rows.append(dict(request_id=f"{case_id}#{pair['edge_id']}#{index}",role='cascade',
            edge_id=pair['edge_id'],prompt=pair['prompt'],subject=pair['subject'],
            target_new=pair['target_new'],target_old=pair['target_old']))
    if len(rows)<2:raise ValueError('Every case must have cascade supervision')
    return dict(case_id=case_id,unit_id=case.unit_id,requests=rows)


def assert_heldout_separation(bundles, ds):
    # A shared answer string is not leakage; crossing question identities is.
    def canonical(prompt,subject=''):
        return ''.join(fill_template(prompt,subject).split())
    used={canonical(r['prompt'],r['subject']) for b in bundles for r in b['requests']}
    heldout={canonical(r['prompt'],r['subject']) for r in ds.cascade_test}
    if used & heldout:raise ValueError('Cascade evaluation question reached training input')


def balanced_smoke_cases(ds,limit=4):
    """Choose deterministically by supervision count, without model scores."""
    cases=sorted(ds.cases,key=lambda c:(len(ds.cascade_pairs_for(c.case_id,'train')),c.case_id))
    selected=[]
    for c in [cases[0],cases[-1],*cases]:
        if c.case_id not in selected:selected.append(c.case_id)
        if len(selected)==min(limit,len(cases)):break
    return selected


def editor_graph_view(ds):
    """Graph metadata and auxiliary questions only; no bulk future targets.

    Main/cascade desired answers are delivered at the current editing step via
    training_bundle. This view cannot be passed off as an already validated
    logical-rule extraction algorithm.
    """
    units=[]
    for uid,u in ds.units_by_id.items():
        if not u.get('editor_visible',True):continue
        row={k:u[k] for k in ('unit_id','unit_role','subject') if k in u}
        row['editor_visible']=True
        if u.get('canonical_probe'):
            row['canonical_probe']={k:u['canonical_probe'][k] for k in ('prompt','subject') if k in u['canonical_probe']}
        units.append(row)
    visible={u['unit_id'] for u in units}
    edges=[{k:e[k] for k in ('edge_id','source','target','relation_type','mechanism_code','direction') if k in e}
        for e in ds.edges_by_id.values() if e.get('editor_visible',True) and e['source'] in visible and e['target'] in visible]
    return dict(units=units,edges=edges,answers_in_graph=False)
