"""#735/736. Keep failed derivatives, distinguish fixed controls and equilibrium."""
from pathlib import Path
import argparse

import numpy as np

from . import (dispatch_local_screen as s, dispatch_local_rank as rank, dispatch_local_resolve as direct,
               dispatch_local_audit as audit, dispatch_forecast_inputs as forecast)
from .record import ROOT, read, write_json, digest, require, fingerprints

FILES=list(dict.fromkeys([*direct.FILES,*audit.FILES,*rank.FILES,*forecast.FILES,
                          Path(forecast.opening.__file__).resolve(),Path(__file__).resolve()]))
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_local_screen_20261229.json'


def signature():
    return s.canonical(fingerprints(FILES))


def signed(lab):
    code=s.signature()
    allrows={}
    for k in range(8):
        path=lab/'local735'/f'lane{k}'
        pilot=read(path/'pilot.json') if not k else None
        hashes=[]
        ok=True
        for day in s.DAYS:
            file=path/(day+'.json')
            r=read(file)
            a=r['opening']
            require(set(r)=={'id','source','opening','result'} and r['id']==735 and r['source']==code
                    and (a['id'],a['rule'],a['arm'],a['day'],a['pair'],a['sign'],a['layer'])==
                    (607,'i1_near','both',day,k,2*k+1,2 if day=='2026-03' else 1),'Signed original')
            result=r['result']
            s.validate(result)
            allrows[day,k]=result
            ok &= result['passed']
            hashes.append(digest(file))
        end=dict(id=735,source=code,lane=k,passed=ok,items=hashes)
        if pilot is not None:
            require(pilot==dict(end,passed=True,items=[hashes[s.DAYS.index(d)] for d in s.PILOT]),
                    'Registered pilot unchanged')
        require(read(path/'index.json')==end and
                read(path/'review.json')==dict(end,edition='B',original=digest(path/'index.json')),
                'All dated private receipts and base-model B checks')
    return allrows


def matrix(rows,step,key):
    def block(items):
        if key=='opening':
            return np.array([a['total'] for a in items[16:]]).T
        return np.array([a[key] for a in items[step:16:2]]).T
    values=np.array([[block(rows[d,k]['items']) for k in range(8)] for d in s.DAYS])
    require(values.shape==(22,8,5,2 if key=='opening' else 8) and np.isfinite(values).all(),
            'Monthly weights independent of address count')
    return values.mean(1)


def columns(rows,offset):
    out={}
    for i,name in enumerate(s.NAMES):
        x=[r['items'][2*i+offset] for r in rows.values()]
        counts={}
        switched=0
        for item in x:
            for side in ('up','down'):
                switched+=int(bool(item[side]))
                for face,count in item[side].items():
                    counts[face]=counts.get(face,0)+count
        out[name]=dict(max_linear=max(a['linear'] for a in x),
                       max_forcing=max(a['eq'] for a in x),
                       max_transition=max(a['transition'] for a in x),
                       max_trial=max(max(a['up_residual'],a['down_residual']) for a in x),
                       max_sided_gap=max(a['one_sided_gap'] for a in x),
                       switch_trials=switched,switch_nodes=counts)
    return out


def checks(study,lab):
    direct.run(study/'交付与存量_20261226',study/'交付与货权_20261227',lab,'summary')
    data=read(lab/'resolve736'/'summary.json')
    require(len(data['cases'])==32 and len(data['pairs'])==16,'Full independent perturbation roster')
    cases=data['cases']
    complete=[c for c in cases if c['numerical'] and c['signed']]
    result=dict(numerical=data['numerical'],signed=data['signed'],accepted=len(complete),
                accepted_pairs=data['accepted_pairs'],observed=max((c['limit'] for c in complete),default=None),
                failures=[dict(parameter=c['parameter'],step=c['step'],failed=c['failed'],error=c['error'],
                               stop=c['stop']) for c in cases if not (c['signed'] and c['numerical'])],
                comparisons=[])
    for r in data['pairs']:
        item={k:r[k] for k in ('parameter','h','accepted')}
        if r['accepted']:
            item.update(absolute=r['max_abs'],relative=r['relative'],
                        switches=[sum(v.values()) for v in r['resolved_faces']],
                        predicted_equal=r['predicted_faces']==r['resolved_faces'])
        result['comparisons'].append(item)
    return result


def project(study,lab,edition):
    code=signature()
    data=forecast.load(study,edition)
    Y=np.column_stack((data['actual'],data['plan']))
    rows=signed(lab)
    failures=[dict(month=d,pair=k,reason=r.get('error','linear')) for (d,k),r in rows.items() if not r['passed']]
    result=dict(id=735,source=code,openings=len(rows),failed=failures,finite=checks(study,lab))
    if not failures:
        small=matrix(rows,1,'total')
        large=matrix(rows,0,'total')
        start=matrix(rows,0,'opening')
        def norm(a):
            return np.linalg.norm(a,axis=(0,1))/np.sqrt(22.)
        steps=norm(large-small)/np.maximum(norm(small),1.e-8)
        partial=matrix(rows,1,'pinned')
        fixed=matrix(rows,1,'fixed_controls')
        result.update(implicit=rank.summary(small,Y,data['dates'],start),
                      diagnostics=[columns(rows,i) for i in range(2)],
                      drift=steps.tolist(),flagged=[s.NAMES[i] for i in np.flatnonzero(steps>.01)],
                      primal={key:norm(a[:,:4]).tolist() for key,a in
                              (('fixed_arrays',partial),('fixed_controls',fixed),('implicit',small))})
    verify(result)
    return result


def verify(body):
    require(all(set(a)=={'month','pair','reason'} and type(a['pair']) is int and
                a['reason'] in ('linear','LinAlgError','FloatingPointError','OverflowError')
                for a in body['failed']), 'Only local-screen failure labels')
    require(body['id']==735 and body['source']==signature() and body['openings']==176
            and len(body['failed'])<=176 and len({(a['month'],a['pair']) for a in body['failed']})==
            len(body['failed']) and all(a['month'] in s.DAYS and a['pair'] in range(8) for a in body['failed']),
            'Dated screen failures and complete calendar')
    f=body['finite']
    require(set(f)=={'numerical','signed','accepted','accepted_pairs','observed','failures','comparisons'}
            and all(type(f[k]) is int for k in ('numerical','signed','accepted','accepted_pairs'))
            and all(set(a)=={'parameter','step','failed','error','stop'} and a['parameter'] in s.NAMES
                    and abs(a['step']) in s.STEPS and all(type(v) is str and v.isidentifier() for v in a['failed'])
                    and all(v is None or (type(v) is str and v.isidentifier()) for v in (a['error'],a['stop']))
                    for a in f['failures']),'Finite-solve aggregate fields only')
    bad={(a['parameter'],a['step']) for a in f['failures']}
    require(len(bad)==len(f['failures']), 'No duplicated failure')
    require(0<=f['accepted']<=min(f['numerical'],f['signed'])<=max(f['numerical'],f['signed'])<=32
            and f['accepted']+len(f['failures'])==32 and (0<=f['observed']<=s.TOL if f['accepted']
            else f['observed'] is None) and sum(p['accepted'] for p in f['comparisons'])==f['accepted_pairs']
            and 2*f['accepted_pairs']<=f['accepted']<=16+f['accepted_pairs'],'Signed finite solves')
    require([(r['parameter'],r['h']) for r in f['comparisons']]==
            [(a,h) for a in s.NAMES for h in s.STEPS], 'Step pairs')
    for r in f['comparisons']:
        extra={'absolute','relative','switches','predicted_equal'} if r['accepted'] else set()
        require(set(r)=={'parameter','h','accepted'}|extra and
                r['accepted'] is all((r['parameter'],slope*r['h']) not in bad for slope in (1,-1)),
                'Same finite-difference comparisons as accepted checks')
        if r['accepted']:
            require(type(r['predicted_equal']) is bool and len(r['switches'])==2
                    and all(type(v) is int and v>=0 for v in r['switches'])
                    and min(r['relative'],r['absolute'])>=0.
                    and np.isfinite([r['relative'],r['absolute']]).all(),'Finite signed comparisons')
    fields={'id','openings','source','failed','finite'}
    extra={'implicit','diagnostics','drift','flagged','primal'}
    require(set(body)==(fields if body['failed'] else fields|extra),'Do not interpret partial panels')
    if not body['failed']:
        rank.check(body['implicit'])
        require(len(body['diagnostics'])==2 and set(body['primal'])=={'fixed_arrays','fixed_controls','implicit'}
                and all(np.isfinite(v).all() and len(v)==8 and min(v)>=0. for v in
                        [body['drift'],*body['primal'].values()]) and body['flagged']==
                [a for a,b in zip(s.NAMES,body['drift'],strict=True) if b>.01], 'Both step magnitudes')
        for p in body['diagnostics']:
            require(tuple(p)==s.NAMES,'Registered order')
            for r in p.values():
                scalar={'max_linear','max_forcing','max_transition','max_trial','max_sided_gap'}
                require(set(r)==scalar|{'switch_nodes','switch_trials'} and
                        all(type(r[k]) in (int,float) and np.isfinite(r[k]) and r[k]>=0. for k in scalar)
                        and type(r['switch_trials']) is int and
                        all(type(k) is str and k.isidentifier() for k in r['switch_nodes']),
                        'Diagnostic fields, scalar ranges and active set labels')
                require(0.<=r['max_linear']<=s.TOL and 0<=r['switch_trials']<=352 and
                        r['switch_trials']<=sum(r['switch_nodes'].values()) and
                        all(type(v) is int and 0<v<=352*(4096 if k.startswith('leaf_') else 585)
                            for k,v in r['switch_nodes'].items()),'All switches by side and node')
    return s.canonical(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=['A','B'])
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and
            (not a.publish or a.edition=='B'),'Either private replay or portable checks')
    if a.lab:
        require(not a.lab.resolve().is_relative_to(ROOT),'Keep private evidence local')
        result=project(a.study,a.lab,a.edition)
        path=a.lab/('screen735'+a.edition+'.json')
        if not path.exists():
            write_json(path,result)
        require(read(path)==result,'Stable replay')
        if a.edition=='B':
            require(read(a.lab/'screen735A.json')==result,'Two independent scoring editions')
            if a.publish and not PUBLIC.exists():
                write_json(PUBLIC,result)
            if PUBLIC.exists():
                require(read(PUBLIC)==result,'Published aggregate unchanged')
        print('Replayed',s.canonical(result))
    else:
        print('Aggregate checked',verify(read(PUBLIC)))
