"""Compare frozen orders on unchanged case-26 R7 stress states. No retraining or path continuation."""
import argparse
import ast
from collections import Counter
from decimal import Decimal, localcontext
import json
from pathlib import Path

import numpy as np

from . import reserved_risk as rr
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

FILES = [*rr.FILES, rr.OUT, Path(__file__).resolve()]
OUT = VERIFY / 'lc_evidence_reserved_precision_20261220.json'
RULES = ['T'+str(i) for i in rr.PLAN['orders']] + ['R7']
DIAGNOSTICS = ['half_I_W', 'I_W', 'D_W', 'all']
PLAN = dict(case=26, dates=[0,34,68], months=69, paths=17, failed=59, kernel=16,
            limit=rr.PLAN['limit'], settlement=rr.PLAN['settlement'], replay_tol=1e-12,
            comparison=RULES, diagnostics=DIAGNOSTICS,
            selection='All stress failures plus t=0,34,68 for each path, union by (path,t). '
                      'Overlaps belong to failures. Count visits, not independent states.',
            scope='One-step original equations at frozen R7 states. No other rule generates these histories. '
                  'Wealth changes probe sensitivity only and never replace a failed observation.')
EULER = [f'E35.bond_euler_WID[{i}]' for i in range(3)] + ['E35.bond_euler_F']
PRODUCER = EULER[1]


def reference():
    rec = rr.validate(read(rr.OUT)['support'])
    chosen = next(s for s in read(rr.grid.OUT)['cases'] if s['id']==PLAN['case'])
    r = rec['paths']['stress']
    require(rec['case']==chosen['design'] and rec['stress_paths']==PLAN['paths'] and
            r['failed_rows']==PLAN['failed'] and r['audited']==PLAN['paths']*PLAN['months']
            and not rec['joint_pass'], 'Wrong sensitivity or incomplete stress archive')
    return rec


def sample(folder, ref):
    require(read(folder/'audit.json')==ref,'Wrong archive')
    files = ref['local_sha256']
    tape = {int(t['path']):json.loads(t['tape']) for t in rows(folder/'tapes.csv',files['tapes.csv'])
            if t['group']=='stress'}
    expected = [(k,t) for k in range(PLAN['paths']) for t in range(PLAN['months'])]
    source = [t for t in rows(folder/'observations.csv',files['observations.csv']) if t['tag']=='stress']
    by_id = {(int(r['path']),int(r['t'])):r for r in source}
    require(len(source)==len(expected) and sorted(by_id)==expected,'Missing or duplicate visit')
    selected = []
    for k,t in expected:
        r = by_id[k,t]
        bad = float(r['peak'])>PLAN['limit']
        require(not r['error'] and (r['valid']=='False')==bad and int(r['sign'])==tape[k][t]
                and float(r['floor'])>0 and float(r['settlement'])<=PLAN['settlement'],'Stress status')
        if bad or t in PLAN['dates']:
            selected.append(dict(path=k,t=t,bad=bad,sign=int(r['sign']),state=json.loads(r['state']),
                                 raw=ast.literal_eval(r['raw']),floor=float(r['floor']),
                                 binding=r['binding'],choice=[float(r[j]) for j in rr.FIELDS]))
    require(sum(r['bad'] for r in selected)==PLAN['failed'],'Failed rows missing')
    return selected


def redistribute(x, base, kind):
    """Offset I or D changes with W. In 'all', F is the fourth clearing bond position."""
    require(kind in DIAGNOSTICS,'Unknown sensitivity')
    y = x.copy()
    if kind=='all':
        y[:,11:14] = base[11:14]
    else:
        j = 13 if kind=='D_W' else 12
        change = (base[j]-x[:,j])*(.5 if kind=='half_I_W' else 1.)
        y[:,j] += change
        y[:,11] -= change
        require(abs((y[:,11:14]-x[:,11:14]).sum(1)).max()<1e-14,'Financing')
    return y


def bond_errors(m,z,f):
    """Re-evaluate all four slack Euler conditions in 50 digits on unchanged binary64 inputs."""
    c = z['consumption']
    y = f['consumption'].reshape(len(c),PLAN['kernel'],4)
    require(min(c.min(),y.min())>0 and len(m.prob)==PLAN['kernel'],'Branch consumption')
    require(all(g==int(g) for g in m.p.gamma),'Case-26 integer exponents')
    def num(v):
        return Decimal.from_float(float(v))
    err = np.empty_like(c,dtype=float)
    with localcontext() as context:
        context.prec = 50
        weights = [num(w)*num(m.p.beta) for w in m.prob]
        for i,bond in enumerate(z['bond_price']):
            for j,g in enumerate(m.p.gamma):
                current = num(c[i,j])
                em = sum(w*(current/num(u))**int(g) for w,u in zip(weights,y[i,:,j],strict=True))
                err[i,j] = float(num(bond)-em)
    return err


def evaluate(m,policy,x,points,label):
    z = policy(x)
    future = []
    def save(u):
        f = policy(u)
        future.append(f)
        return f
    checks = list(rr.au.audit(m,x,save,z))
    require(len(future)==1 and len(checks)==len(points)==len(x),'Missing audits')
    f = future[0]
    err = bond_errors(m,z,f)
    cmin = f['consumption'][:,1].reshape(len(x),-1).min(1)
    imin = f['inv'].reshape(len(x),-1).min(1)
    results = []
    for i,(pt,r) in enumerate(zip(points,checks,strict=True)):
        d = r['raw']
        gap = float(np.max(np.abs(err[i]-[d[j] for j in EULER])))
        require(gap<1e-13,'Independent Euler check')
        replay = None
        if label=='R7':
            require(d.keys()==pt['raw'].keys() and pt['binding']==r['binding'],'Replayed equations')
            replay = float(max(abs(r['floor']-pt['floor']), max(abs(d[j]-pt['raw'][j]) for j in d),
                               max(abs(z[j][i]-v) for j,v in zip(rr.FIELDS,pt['choice'],strict=True))))
            require(replay<PLAN['replay_tol'],'Failed common state replay')
        valid = r['floor']>0 and r['settlement']<=PLAN['settlement'] and r['peak']<=PLAN['limit']
        require(label!='R7' or valid!=pt['bad'],'Replayed gate')
        other = max(abs(v) for k,v in d.items() if k!=PRODUCER)
        results.append(dict(rule=label,path=pt['path'],t=pt['t'],bad=pt['bad'],sign=pt['sign'],
                       diagnostic=label in DIAGNOSTICS,valid=valid,state=x[i].tolist(),
                       peak=r['peak'],binding=r['binding'],floor=r['floor'],settlement=r['settlement'],
                       inv_min=float(min(imin[i],z['inv'][i])),I_bond=float(x[i,12]),
                       F_bond=float(-sum(x[i,11:14])),I_c=float(z['consumption'][i,1]),
                       I_min_next=float(cmin[i]),I_error=d[PRODUCER],other=other,
                       I_partial=float(m.p.gamma[1]*(z['bond_price'][i]-err[i,1])/z['consumption'][i,1]),
                       I_gap=float(z['bond_price'][i]-m.p.beta),replay=replay,crosscheck=gap,raw=d))
    return results


def summarize(a):
    top = max(a,key=lambda r:r['peak'])
    over = Counter(k for r in a for k,v in r['raw'].items() if abs(v)>PLAN['limit'])
    main = Counter(r['binding'] for r in a if not r['valid'])
    return dict(n=len(a),failed=sum(not r['valid'] for r in a),binding=dict(main.most_common()),
                exceed=dict(over.most_common()),peak=top['peak'],where=[top['path'],top['t']],
                median=float(np.median([r['peak'] for r in a])),floor=min(r['floor'] for r in a),
                min_free=min(r['inv_min'] for r in a),settlement=max(r['settlement'] for r in a),
                min_I_c=min(r['I_c'] for r in a),min_I_child=min(r['I_min_next'] for r in a),
                producer_peak=max(abs(r['I_error']) for r in a),
                other_failed=sum(r['other']>PLAN['limit'] for r in a),other_peak=max(r['other'] for r in a),
                crosscheck=max(r['crosscheck'] for r in a))


def validate(v):
    check_hashes(v,FILES)
    ref = reference()
    require(v['plan']==PLAN and v['weights']==ref['weights'] and v['source']==ref['local_sha256'],
            'Wrong design or weights')
    orig = ref['paths']['stress']
    fail = PLAN['failed']
    controls = PLAN['paths']*len(PLAN['dates'])-v['overlap']
    require(0<=v['overlap']<=len(orig['failed_paths'])*len(PLAN['dates']) and
            v['states']==fail+controls and 0<=v['replay']<PLAN['replay_tol'],'Common states')
    for group,keys,n in [('failed',RULES,fail),('controls',RULES,controls),('diagnostics',DIAGNOSTICS,fail)]:
        require(list(v[group])==keys,'Missing policy')
        for t in v[group].values():
            require(t['n']==n and 0<=t['failed']<=n and t['failed']==sum(t['binding'].values())
                    and 0<=t['median']<=t['peak'] and 0<=t['other_failed']<=t['failed']
                    and max(t['producer_peak'],t['other_peak'])==t['peak'] and
                    t['crosscheck']<1e-13 and all(0<e<=t['failed'] for e in t['exceed'].values())
                    and bool(t['failed'])==(t['peak']>PLAN['limit'] or t['floor']<=0
                                           or t['settlement']>PLAN['settlement']),'Incomplete summary')
    r = v['failed']['R7']
    require(r['failed']==fail and abs(orig['peak']-r['peak'])<PLAN['replay_tol'] and
            v['controls']['R7']['failed']==0 and not v['original_joint_pass'] and
            r['binding']=={PRODUCER:fail} and r['exceed'][PRODUCER]==fail,'Original failure missing')
    require(list(v['by_path'])==[str(k) for k in orig['failed_paths']] and
            sum(t['n'] for t in v['by_path'].values())==fail,'Missing path')
    require(0<v['distinct']<=v['states'] and len(v['R7_smaller_than_T7'])==2 and
            sum(v['R7_smaller_than_T7'])==fail and min(v['R7_smaller_than_T7'])>=0 and
            all(0<=t['smaller']<=fail for t in v['diagnostics'].values()),'Paired counts')
    worst = v['worst']
    require([worst['path'],worst['t']]==r['where'] and abs(worst['I_error'])==r['peak']
            and worst['I_c']>0 and worst['I_partial']>0 and v['anchor']['I_partial']>0,
            'Worst state inconsistent')
    return v


def run(folder,archive,out):
    target = private_directory(out)
    ref = reference()
    sig = fingerprints(FILES)
    points = sample(archive,ref)
    x = np.array([p['state'] for p in points])
    solver = rr.guard.engine()
    data,failed,controls,diag = [],{},{},{}
    for tag in RULES:
        n = tag[1:]
        path = folder/f'order{n}.npz'
        require(digest(path)==ref['weights'][n],'Policy hash')
        m = solver.load(path)
        require(len(m.real)==int(n),'Wrong order')
        policy = rr.base.rat.Frozen(m,tag=='R7')
        a = evaluate(m,policy,x,points,tag)
        data.extend(a)
        h = [r for r in a if r['bad']]
        failed[tag] = summarize(h)
        controls[tag] = summarize([r for r in a if not r['bad']])
        print(tag,failed[tag]['peak'],failed[tag]['failed'],controls[tag]['failed'],flush=True)
    by_path = {str(k):summarize([r for r in h if r['path']==k]) for k in ref['paths']['stress']['failed_paths']}
    worst = max(h,key=lambda r:r['peak'])
    snap = {k:worst[k] for k in ('path','t','I_bond','I_c','I_min_next','I_error','I_gap','I_partial')}
    anchor = dict(I_bond=float(m.base[12]),I_c=float(m.c0.consumption[1]),
                  I_partial=float(m.p.gamma[1]*m.p.beta/m.c0.consumption[1]))
    t7 = [r for r in data if r['rule']=='T7' and r['bad']]
    smaller = sum(r['peak']<t['peak'] for r,t in zip(h,t7,strict=True))
    bad = [p for p in points if p['bad']]
    xb = np.array([p['state'] for p in bad])
    for kind in DIAGNOSTICS:
        u = redistribute(xb,m.base,kind)
        b = evaluate(m,policy,u,bad,kind)
        data.extend(b)
        t = summarize(b)
        t['smaller'] = sum(y['peak']<r['peak'] for r,y in zip(h,b,strict=True))
        diag[kind] = t
        print(kind,t['peak'],t['failed'],flush=True)
    rec = validate(dict(sha256_lf=sig,plan=PLAN,source=ref['local_sha256'],weights=ref['weights'],
                states=len(points),distinct=len(np.unique(x,axis=0)),overlap=sum(p['t'] in PLAN['dates'] for p in bad),
                worst=snap,anchor=anchor,R7_smaller_than_T7=[smaller,len(h)-smaller],
                replay=max(r['replay'] for r in a),original_joint_pass=ref['joint_pass'],
                failed=failed,controls=controls,by_path=by_path,diagnostics=diag))
    for r in data:
        r['raw'] = json.dumps(r['raw'],separators=(',',':'),allow_nan=False)
    return finish(target,rec,{'common.csv':[r for r in data if not r['diagnostic']],
                              'sensitivity.csv':[r for r in data if r['diagnostic']]})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','archive','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.out or opt.folder or opt.archive:
        require(opt.out and opt.folder and opt.archive,'Supply frozen coefficients, archive and new output')
        result = run(opt.folder,opt.archive,opt.out)
        if opt.publish:
            write_json(OUT,result)
    else:
        require(not opt.publish,'Recompute first')
        print(validate(read(OUT))['failed']['R7'])
