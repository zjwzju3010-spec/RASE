"""Fixed two-domain metrics; use all held-out probes and conditional retention."""
from __future__ import annotations


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def success(row, normalized=False, answer_set=False):
    scores = row['scores']
    target = row.get('target_new', row.get('expected_target'))
    candidates = [target]
    competitors = list(row.get('distractors', []))
    if row.get('target_old') is not None:
        competitors.append(row['target_old'])
    if answer_set:
        candidates = row.get('accepted_target_new', row.get('accepted_targets', candidates))
        competitors += row.get('accepted_target_old', [])
    competitors = set(competitors) - set(candidates)
    if not competitors:
        raise ValueError('Missing explicit incorrect comparison targets')
    def value(text):
        score = scores[text]
        return score['nll_sum'] / score['n_tokens'] if normalized else score['nll_sum']
    return min(value(t) for t in candidates) < min(value(t) for t in competitors)


def key(row):
    return row.get('edge_id') or row['prompt']


def accuracy(data, order, kind, **kwargs):
    return mean(success(row, **kwargs) for cid in order for row in data[cid][kind])


def retention(immediate, later, order, kind, common=None):
    """Macro over cases, each averaging its immediately successful probes.

    Exclude the last edit in the evaluated prefix: no subsequent interference.
    Empty success sets are undefined, never zero or perfect stability.
    """
    case_values, n_probes = [], 0
    for cid in order[:-1]:
        targets = {key(r): r for r in later[cid][kind]}
        eligible = [r for r in immediate[cid][kind] if success(r) and
                    (common is None or (cid, key(r)) in common)]
        if eligible:
            case_values.append(mean(success(targets[key(r)]) for r in eligible))
            n_probes += len(eligible)
    return dict(value=mean(case_values), eligible_cases=len(case_values), eligible_probes=n_probes)


def trajectory(immediate, checkpoints, order, kind):
    """Average strictly later checkpoints per eligible case, then across cases."""
    positions = {cid: i + 1 for i, cid in enumerate(order)}
    values = []
    for cid in order[:-1]:
        eligible = [key(r) for r in immediate[cid][kind] if success(r)]
        if not eligible:
            continue
        later = []
        for cp in checkpoints:
            if cp['step'] <= positions[cid]:
                continue
            rows = {key(r): r for r in cp['cases'][cid][kind]}
            later.append(mean(success(rows[k]) for k in eligible))
        if later:
            values.append(mean(later))
    return dict(value=mean(values), eligible_cases=len(values))


def locality(data, pre, order, group):
    def selected(r):
        if group == 'general':
            return r.get('domain') == 'general_knowledge'
        if group == 'domain':
            return r.get('kind') == 'locality_A_unrelated' and r.get('domain') != 'general_knowledge'
        if group == 'related':
            return r.get('kind') == 'locality_B_related_unchanged'
        if group == 'multihop':
            return r.get('kind') == 'locality_C_multihop'
        return r.get('kind') == 'locality_A_unrelated'
    current, previous = [], []
    for cid in order:
        old = {r['prompt']: r for r in pre[cid]['locality']}
        for row in data[cid]['locality']:
            if selected(row):
                current.append(row)
                previous.append(old[row['prompt']])
    eligible = [i for i, r in enumerate(previous) if success(r)]
    return dict(value=mean(success(r) for r in current), n=len(current),
        pre=mean(success(r) for r in previous), initially_correct=len(eligible),
        preservation=mean(success(current[i]) for i in eligible))


def summarize_job(job, manifest, pre, rows, final, checkpoints):
    order = manifest['order']
    immediate = {r['case_id']: r['immediate'] for r in rows}
    result = dict(**job, n_cases=len(order))
    for kind, label in [('rewrite', 'Eff'), ('paraphrase', 'Gen'), ('cascade', 'Casc'), ('cascade_train', 'TrainCasc')]:
        result[label] = accuracy(immediate, order, kind)
        result[label + '_pre'] = accuracy(pre, order, kind)
        result[label + '_final'] = accuracy(final, order, kind)
        result[label + '_token_mean'] = accuracy(immediate, order, kind, normalized=True)
        result[label + '_answer_set'] = accuracy(immediate, order, kind, answer_set=True)
    result['Ret'] = result['Eff_final']
    result['retention_curve'] = []
    for kind, label in [('rewrite', 'main'), ('cascade', 'cascade'), ('paraphrase', 'paraphrase')]:
        sequential = job['protocol'] == 'sequential'
        cond = retention(immediate, final, order, kind) if sequential else dict(value=None, eligible_cases=0, eligible_probes=0)
        result[label + '_Stab'] = cond['value']
        result[label + '_Stab_denominator'] = cond
        if kind != 'paraphrase':
            result[label + '_trajectory_Stab'] = trajectory(immediate, checkpoints, order, kind) if sequential else None
        values = []
        for cid in order:
            old = {key(r): r for r in pre[cid][kind]}
            values.extend(success(r) for r in immediate[cid][kind] if not success(old[key(r)]))
        result[label + '_initially_wrong_n'] = len(values)
        result[label + '_success_on_initially_wrong'] = mean(values)
    for cp in checkpoints:
        prefix = order[:cp['step']]
        result['retention_curve'].append(dict(step=cp['step'], **{
            k: retention(immediate, cp['cases'], prefix, k) for k in ('rewrite', 'cascade')}))
    for group in ('all', 'general', 'domain', 'related', 'multihop'):
        name = 'Spec' if group == 'all' else 'Spec_' + group
        result[name] = locality(immediate, pre, order, group)
        result[name + '_final'] = locality(final, pre, order, group)
    result.update(rejected=sum(r['guard']['rejected'] for r in rows),
        partial=sum(0 < r['guard']['alpha'] < 1 for r in rows),
        mean_edit_seconds=mean(r['apply']['elapsed'] for r in rows),
        mean_candidate_seconds=mean(r['apply']['candidate_seconds'] for r in rows),
        total_gradient_updates=manifest['total_gradient_updates'], peak_GiB=manifest['peak_cuda_allocated_GiB'])
    return result
