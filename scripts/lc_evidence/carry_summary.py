"""Public aggregate of both regimes and the finite continuation-depth check."""
import argparse
from pathlib import Path
from collections import Counter

import numpy as np

from . import carry_choice_check as joint, carry_tree_check as tree, depth_solve_report as old, carry_signs
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory, read,
                     require, write_json)

FILES = list(dict.fromkeys([*old.FILES, old.OUT, *joint.FILES, *tree.FILES, *carry_signs.FILES, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_carry_choice_20261220.json'
d, s = joint.d, joint.s
A, B = joint.PLAN, tree.PLAN


def load(source, code, checker, policy):
    a = source/'联立'
    b = source/'原式'
    x, y = old.stage_files(a, code, policy), old.stage_files(b, checker, policy)
    require(digest(a/'index.json') == y['solves'] and x['files'].keys()==y['files'].keys(), 'Index pairing')
    cases = {}
    for name in x['files']:
        r, v = old.read_case(a,name,x), old.read_case(b,name,y)
        check_hashes(r,code)
        require(r['policy']==policy and r['ratio']==v['ratio'], 'Controls and audit pairing')
        if 'solution' in v:
            require(v['solution']==x['files'][name], 'Three-date solution identity')
        if v['passed']:
            require(v.get('probe',v.get('scalar',{})).get('passed'), 'Missing scalar replay')
        cases[name] = (r,v)
    return cases, [digest(f/'index.json') for f in (a,b)]


def level(nodes, depth):
    require(len(nodes)==16**depth, 'Branch count')
    reasons = Counter()
    largest = 0.
    parity = 0.
    gaps, eq, slack, stock = [], [], [], []
    for v in nodes.values():
        if 'peak' in v:
            g = v['E24']
            ok = (v['peak']<=A['raw'] and v['settlement']<=A['settlement'] and
                  min(v['margin'].values()) > 0 and abs(v['parity']-g) <= A['raw'])
            parity = max(parity,abs(v['parity']-g))
            if v['active']:
                require('choice' in v, 'Unobserved positive quantity')
                ok = ok and abs(g)<=A['raw'] and v['choice']['inventory']>0
                eq.append(abs(g))
                stock.append(v['choice']['inventory'])
            else:
                ok = ok and g>0
                gaps.append(g)
            if 'choice' in v:
                require(len(v['residuals'])==431 and max(map(abs,v['residuals'].values()))==v['peak'],
                        'Raw residual table')
                if not v['active']:
                    require(v['choice']['inventory']==0,'Liquidation control')
            require(v['passed']==ok, 'Independent regime check')
            slack.append(min(v['margin'].values()))
            largest = max(largest,v['peak'])
        if not v['passed']:
            reasons.update(v['reasons'])
    return dict(depth=depth, n=len(nodes), bad=sum(not v['passed'] for v in nodes.values()),
                reasons=dict(reasons), peak=largest, active=len(eq), gap_error=max(eq,default=None),
                min_gap=min(gaps,default=None), parity_error=parity, slack=min(slack,default=None),
                settlement=max(z['settlement'] for z in nodes.values()), max_stock=max(stock,default=0.))


def fields(m, head, first):
    z, x = head['choice'], head['state']
    i0, i1 = x['inventory_prev'], z['inventory']
    used = z['flexible']+x['commitment_prev']
    close(z['q']+m.p.inventory_survival*i0-i1, used, A['raw'])
    children = [v['choice'] for v in first.values()]
    return dict(P=z['spot'], Q=z['q'], F=z['forward'], J=z['investment'], C=z['commitment'],
                rate=z['gross_rate'], stock=i1, end=i1/m.c0.q, D=used, E24=head['E24'],
                opening=i0, H=z['positions'][0], premium=head['premium'],
                P1=float(np.mean([v['spot'] for v in children])), Q1=float(np.mean([v['q'] for v in children])),
                min_I1=min(v['inventory'] for v in children), max_I1=max(v['inventory'] for v in children))


def reasons(levels, fallback):
    problems = [f"h{v['depth']} {k} ({n})" for v in levels for k,n in v['reasons'].items()]
    return ' | '.join(problems) or fallback


def two(m, prior, cases):
    expected = [v for v in prior['grid'] if v['E24']<0 or (v['draw'] is None and v['ratio'] in A['control'])]
    require({d.name(v['draw'],v['ratio']) for v in expected}==set(cases), 'Regime coverage')
    rows = []
    for v in expected:
        name = d.name(v['draw'],v['ratio'])
        r, a = cases[name]
        close(v['E24'],r['gap0'],A['match'])
        require(r['source']==a['source'] and r['draw']==a['draw']==v['draw'] and
                a['ratio']==v['ratio'],'Signed comparison')
        out = dict(key=name, draw=r['draw'], ratio=r['ratio'], target=r['target'], gap0=r['gap0'],
                   full_sale=v['passed'], passed=a['passed'], reason=a.get('reason',r.get('error')),
                   signed=a.get('end_ratio'), levels=[])
        if 'controls' in r:
            tail = r['history'][-1]
            if 'end_ratio' in a:
                close(tail['ratio'],a['end_ratio'],1.e-14)
                close(tail['size'],a['scaled'],A['match'])
            else:
                require(not a['passed'] and a.get('reason'), 'Unexplained missing replay')
            checks = r['checks']
            out.update(steps=len(r['history'])-1, scaled=tail['size'], signed=tail['ratio'],
                       fd=max((j['relative'] for q in checks for j in q['fd']),default=0.),
                       jac=max((j['product'] for j in checks),default=0.))
        if 'current' in a:
            out['levels'] = [level(group,h) for h,group in enumerate(
                ({'root':a['current']}, a['first'], a['second']))]
            require(a['passed']==(r['target'] and not sum(v['bad'] for v in out['levels'])), 'Two dates')
            out['reason'] = reasons(out['levels'],out['reason'])
            if 'peak' in a['current'] and all('choice' in z for z in a['first'].values()):
                out.update(fields(m,a['current'],a['first']))
        rows.append(out)
    return rows


def grid():
    return [(k,None,v) for k,v in B['grid']]+[('signs',i,carry_signs.PLAN['ratio']) for i in carry_signs.PLAN['draws']]


def three(m, cases, prior, joint_rows):
    require(set(cases)=={d.name(j,v) for _,j,v in grid()}, 'Three-date cases')
    rows = []
    for stage, draw, ratio in grid():
        name = d.name(draw,ratio)
        r, a = cases[name]
        require(r.get('stage','signs')==stage and r.get('draw')==a.get('draw')==draw and
                r['ratio']==a['ratio']==ratio,'Grid identity')
        trials = r.get('trials',[])
        v = dict(key=name, draw=draw, ratio=ratio, passed=a['passed'], levels=[], target=r['target'],
                 error=a.get('error',r.get('error')), rounds=len(trials))
        if 'nodes' in a:
            nodes = a['nodes']
            levels = [level(group,h) for h,group in enumerate(nodes)]
            require(a['passed']==(r['target'] and not sum(z['bad'] for z in levels)) and
                    [z['bad'] for z in levels]==a['failures'], 'Three dates')
            v.update(levels=levels, scaled=a['scaled'], link=a['link'],
                     steps=sum(len(j['history'])-1 for j in trials),
                     jac=max((w for j in trials for w in j['derivatives']),default=0.))
            v['error'] = reasons(levels,v['error'])
            head = nodes[0]['root']
            if 'peak' in head and all('choice' in z for z in nodes[1].values()):
                v.update(fields(m,head,nodes[1]))
                ref = next(x for x in prior['grid'] if x['draw']==draw and x['ratio']==ratio)
                if ref['passed']:
                    ref = dict(ref, end=0.)
                else:
                    ref = next(x for x in joint_rows if x['draw']==draw and x['ratio']==ratio)
                if 'end' in ref:
                    v['pair_valid'] = a['passed'] and ref['passed']
                    v['difference'] = {k:v[k]-ref[k] for k in ('end','P','Q','F','J','C')}
        rows.append(v)
    return rows


def flat(records):
    for n, cases in zip((2,3), records, strict=True):
        for r in cases:
            keys = ('draw','ratio','target','passed','signed','end','P','F','Q','C','J','D','H','E24','P1',
                    'Q1','min_I1','max_I1','stock','opening','rate','premium','scaled','steps','jac','fd')
            yield dict(dates=n, **{k:r.get(k) for k in keys},
                       failed=sum(v['bad'] for v in r['levels']) if r['levels'] else None,
                       peak=max((v['peak'] for v in r['levels']),default=None),
                       reason=r.get('reason',r.get('error')))


def validate(rec):
    check_hashes(rec,FILES)
    orig = read(old.OUT)['summary']
    require(rec['policy']==orig['policy'] and rec['original']==orig['archives'], 'Main policy')
    require(len(rec['joint'])==14 and len(rec['tree'])==7 and len(rec['signs'])==4 and
            sum(v['gap0']<0 for v in rec['joint'])==12, 'All predeclared cases')
    targets = [(v['draw'],v['ratio']) for v in orig['grid'] if v['E24']<0 or
               (v['draw'] is None and v['ratio'] in A['control'])]
    require(targets==[(r['draw'],r['ratio']) for r in rec['joint']] and
            [(j,v) for _,j,v in grid()]==[(r['draw'],r['ratio']) for r in rec['tree']+rec['signs']], 'Grid membership')
    for n,cases in enumerate((rec['joint'],rec['tree']+rec['signs']),2):
        for r in cases:
            if not r['passed']:
                require(r.get('reason') or r.get('error'), 'Failure classification')
            if r['passed']:
                require(r['target'] and r['scaled']<=A['target'] and r['end']>=0 and
                        (n==3 or (r['end']>0 and not r['full_sale'])) and
                        len(r['levels'])==n+1, 'Accepted controls')
                close(r['opening'],r['ratio']*rec['Q_anchor'],1.e-12)
                require(r.get('link',0.) < B['transition'] and r['jac'] < B['product'] and
                        r.get('fd',0.) < A['fd_tolerance'], 'Transition and derivative checks')
                for h,v in enumerate(r['levels']):
                    require(v['depth']==h and v['settlement']<=A['settlement'] and
                            v['parity_error']<=A['raw'] and 0<=v['active']<=v['n']
                            and (v['active']>0)==(v['gap_error'] is not None) and
                            (v['n']>v['active'])==(v['min_gap'] is not None) and
                            (h!=0 or v['active']==int(r['end']>0)), 'Regime counts')
                    require(v['n']==16**h and v['peak']<=A['raw'] and v['slack']>0 and not v['bad'] and
                            (v['min_gap'] is None or v['min_gap']>0) and (v['gap_error'] or 0)<=A['raw'],
                            'Raw check')
                close(r['Q']+rec['alpha']*r['opening']-r['stock'],r['D'],A['raw'])
                close(r['P1']-r['F'],r['premium'],1.e-12)
                close(r['stock'],r['end']*rec['Q_anchor'],1.e-12)
    return rec


def report(base,root,source,lab,out):
    sig = fingerprints(FILES)
    m, meta = d.header(base,root,source)
    old.validate(read(old.OUT))
    prior = read(old.OUT)['summary']
    require(prior['policy']==meta['policy'], 'Baseline policy')
    a, ai = load(lab/'内生持货', joint.c.FILES, joint.FILES, prior['policy'])
    b, bi = load(lab/'三期复核', tree.t.FILES, tree.FILES, prior['policy'])
    f, fi = load(lab/'方向复核', carry_signs.FILES, carry_signs.FILES, prior['policy'])
    z = two(m,prior,a)
    y = three(m,{**b,**f},prior,z)
    rec = validate(dict(sha256_lf=sig, original=prior['archives'], joint_archives=ai, tree_archives=bi, sign_archives=fi,
                   Q_anchor=m.c0.q, alpha=m.p.inventory_survival, linear=m.p.storage_linear,
                   quadratic=m.p.storage_quadratic, policy=meta['policy'], joint=z, tree=y[:7], signs=y[7:]))
    return finish(private_directory(out),rec,{'regimes.csv':list(flat([z,y]))})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for var in ('base','root','source','lab','out'):
        p.add_argument('--'+var,type=Path)
    p.add_argument('--publish',action='store_true')
    a = vars(p.parse_args())
    public = a.pop('publish')
    if any(a.values()):
        require(all(a.values()),'Full paths')
        v = report(**a)
        if public:
            write_json(OUT,v)
    else:
        require(not public,'Need replay')
        v = validate(read(OUT))
    for kind in ('joint','tree','signs'):
        print(kind, [(r['ratio'],r['passed'],r.get('end')) for r in v[kind]])
