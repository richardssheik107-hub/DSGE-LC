"""Distinguish new output stored today from inventory inherited at the opening."""
import argparse
from pathlib import Path

import numpy as np

from . import origin_stock_check as audit, carry_summary as cs, pre_state, early_output as observed
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory, read,
                     require, write_json)

FILES = list(dict.fromkeys([*cs.FILES, cs.OUT, *pre_state.FILES, pre_state.OUT,
                             *observed.FILES, observed.OUT, *audit.FILES, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_origin_stock_20261220.json'
PLAN = audit.PLAN
trial = audit.trial


def variation(base):
    _, log = observed.m.empirical(base)
    p,q = log.T
    out = {}
    for tag, sl in (('full',slice(0,69)), ('late',slice(34,69))):
        inv = np.exp(-np.diff(q[sl]))
        out[tag] = dict(n=len(inv), high=float(max(inv)), low=float(min(inv)))
    return out


def assess(m, frozen, rec, result, predecessor, market):
    idx = rec['index']
    q,u = PLAN['grid'][idx]
    require(predecessor['index']==idx and [predecessor['q_ratio'],predecessor['c_ratio']]==[q,u] and
            rec['x']==trial.state(m,idx).tolist() and result['index']==idx, 'Grid')
    x = dict(index=idx, q_prev=q, contract=u, conditional=result['passed'],
             history_conflict=predecessor['kkt_excluded'], historical_distance=predecessor['geometry']['all']['distance'],
             scaled=result.get('scaled'), reduced=rec['target'], relaxed_gap=rec.get('gap0'), levels=[],
             cause=result.get('reason',rec.get('error')))
    if idx==0:
        require(rec['seed']==frozen[0] and result['borrowed']==frozen[1], 'Reference bytes')
        result = frozen[2]
        x['scaled'] = result['scaled']
    if 'nodes' not in result:
        require(not result['passed'] and x['cause'], 'Missing origin replay')
        return x
    levels = [cs.level(rows,j) for j,rows in enumerate(result['nodes'])]
    require(result['failures']==[z['bad'] for z in levels] and
            result['passed']==(rec['target'] and not sum(result['failures']) and bool(result['probe'].get('passed'))),
            'Audit success flag')
    x.update(levels=levels, cause=cs.reasons(levels,x['cause']), link=result['link'],
             peak=max(v['peak'] for v in levels))
    root, first = result['nodes'][0]['root'], result['nodes'][1]
    if 'peak' not in root:
        return x
    fields = cs.fields(m,root,first)
    state = root['state']
    require(state['inventory_prev']==0 and fields['opening']==0 and
            state['q_prev']==predecessor['lag_Q'] and state['commitment_prev']==predecessor['lag_C'],
            'No carried endowment')
    ratio = state['q_prev']/fields['Q']
    x.update(fields, Q_ratio=ratio, stock_fraction=fields['stock']/fields['Q'],
             above_full=ratio>market['full']['high'],above_late=ratio>market['late']['high'],
             lag_commitment=state['commitment_prev'],flexible=root['choice']['flexible'],
             basis=fields['F']-fields['P'])
    return x


def validate(rec):
    check_hashes(rec,FILES)
    prior = read(pre_state.OUT)['summary']
    require(rec['policy']==prior['policy'] and rec['market']['full']['n']==68 and
            rec['market']['late']['n']==34 and len(rec['cases'])==len(PLAN['grid']), 'Coverage')
    for j,r in enumerate(rec['cases']):
        require(r['index']==j and PLAN['grid'][j]==[r['q_prev'],r['contract']] and
                r['history_conflict']==prior['grid'][j]['kkt_excluded'], 'Reachability flags')
        if not r['conditional']:
            require(r['cause'], 'Unclassified failure')
            continue
        require(r['reduced'] and r['scaled']<=PLAN['reduced'] and r['opening']==0. and
                r['peak']<=PLAN['raw'] and r['link']<PLAN['transition'] and
                [v['n'] for v in r['levels']]==[1,16,256,4096] and
                all(not v['bad'] and v['settlement']<=PLAN['settle'] and v['slack']>0 for v in r['levels']),
                'Conditional acceptance')
        close(r['Q'],r['flexible']+r['lag_commitment']+r['stock'],PLAN['raw'])
        close(r['P1']-r['F'],r['premium'],1e-12)
        require(r['stock']>=0 and ((r['stock']>0 and abs(r['E24'])<=PLAN['raw']) or
                (r['stock']==0 and r['E24']>0)), 'Positive storage condition')
    return rec


def report(base,root,source,lab,out):
    sig = fingerprints(FILES)
    m,info = trial.d.header(base,root,source)
    prior = read(pre_state.OUT)
    pre_state.validate(prior)
    original = cs.validate(read(cs.OUT))
    observed.validate(read(observed.OUT))
    market = variation(base)
    a = lab/'无期初货/联立'
    b = lab/'无期初货/原式'
    i,j = read(a/'index.json'), read(b/'index.json')
    check_hashes(i,trial.FILES)
    check_hashes(j,audit.FILES)
    require(j['solves']==digest(a/'index.json') and set(i['files'])==set(j['files'])==
            {trial.name(k) for k in range(len(PLAN['grid']))},'Replay seals')
    anchor = lab/'三期复核'
    frozen = []
    for leaf,sha in zip(('联立','原式'),original['tree_archives'],strict=True):
        path = anchor/leaf
        require(digest(path/'index.json')==sha, 'Root archive')
        frozen.append(read(path/'index.json')['files'][trial.d.name(None,0)])
    require(digest(anchor/'原式'/trial.d.name(None,0))==frozen[1], 'Baseline verification')
    frozen.append(read(anchor/'原式'/trial.d.name(None,0)))
    cases = []
    for k,v in enumerate(prior['summary']['grid']):
        key = trial.name(k)
        r,z = [cs.old.read_case(dir_,key,index) for dir_,index in [(a,i),(b,j)]]
        require(r['policy']==info['policy'] and z['solution']==i['files'][key], 'Conditional solution identity')
        cases.append(assess(m,frozen,r,z,v,market))
    rec = validate(dict(sha256_lf=sig,market=market,cases=cases,policy=info['policy'],
                        inputs=digest(a/'index.json'),checks=digest(b/'index.json')))
    keys = list(dict.fromkeys(k for r in cases for k in r if k!='levels'))
    return finish(private_directory(out),rec,{'supply.csv':[{k:r.get(k) for k in keys} for r in cases]})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for var in ('base','root','source','lab','out'):
        parser.add_argument('--'+var,type=Path)
    parser.add_argument('--publish',action='store_true')
    args = vars(parser.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()), 'Replay arguments')
        v = report(**args)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Full replay needed')
        v = validate(read(OUT))
    print([(c['index'],c['conditional'],c.get('stock'),c['cause']) for c in v['cases']])
