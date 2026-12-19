"""Read only the fixed stress experiment, including failures and their predecessors."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import suffix_stress_math as sm, carry_summary as cs
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

PLAN=sm.PLAN
ct,rp,au=sm.ct,sm.rp,sm.au
OUT=VERIFY/'lc_evidence_suffix_stress_20261220.json'
FILES=list(dict.fromkeys([*sm.FILES,*cs.FILES,cs.OUT,Path(__file__).resolve()]))
LAG=3
N=ct.PLAN['H']-LAG+1
SCHEMA=('failure','before','zero')


def names():
    """Independent reconstruction of both 68-sign tapes, h=1 through h=68."""
    require(ct.PLAN['H']==68 and N==66,'Window')
    for arm in range(7):
        for sign in range(16):
            tape=np.full((2,68),sign)
            tape[1,34:]=15-sign
            yield arm,sign,f'stress{arm:02d}_0_{sign:04d}',tape


def register(base,root,lab):
    folder=lab/'持货路径'
    tree=lab/'三期复核'
    identity=read(folder/'design.json')
    check_hashes(identity,ct.FILES)
    m,info=rp.policy.load(base,root)
    ref=cs.validate(read(cs.OUT))
    orig=au.validate(read(au.OUT))
    require(ref['tree_archives']==[digest(tree/x/'index.json')for x in ('联立','原式')] and
            info['winner']=='B' and identity['policy']==ref['policy']==info['weights']==orig['policy']
            and digest(root/'统一冻结/freeze.json')==orig['freeze_signature'],'Signatures')
    require(np.array_equal(m.eps[::-1],-m.eps) and m.eps.shape==(16,4) and
            len(np.unique(m.eps,axis=0))==16 and np.all(abs(m.eps)==1) and
            rp.PLAN['raw']==PLAN['raw'] and rp.PLAN['settlement']==PLAN['settlement'],'Kernel')
    rules,cases=ct.design(m,tree)
    require(identity['plan']==ct.PLAN and identity['rules']==rules and identity['cases']==cases
            and len(cases)==7*256 and all(x['eligible']for x in rules),'Three initial decisions')
    expected=set()
    for arm,k,tag,tape in names():
        require(cases[f'{arm}_{k*17}']['pair']==tape[0,:2].tolist() and
                np.all(tape[:,:2]==k),'Prefix shock design')
        expected.add(tag)
    require({p.name for p in folder.glob('stress*')}==expected,'Pressure coverage')
    return m,info,identity


def read_block(m,root,prefix,owner,g,tag,tape):
    loc=root/tag
    a=read(loc/'audit.json')
    spec=dict(tag=tag,kind=f'stress{owner:02d}_0',group=g,seed=0,weights=ct.run.PLAN['weights'],
              code=digest(Path(ct.__file__)))
    require(a['spec']==spec and a['history']==digest(loc/'history.npz') and
            a['bad']==digest(loc/'failures.json') and a['paths']==2 and a['planned']==2*N,
            'Pressure metadata '+tag)
    with np.load(loc/'history.npz',allow_pickle=False) as z:
        rows=z['data']
        worst=z['worst']
        require(tuple(z['fields'])==rp.FIELDS and np.array_equal(z['seq'],tape) and
                z['archive'].size==0 and len(worst)==len(rows)==2*N,'Trace and tape')
    v=au.table(rows)
    require(a['stats']==rp.describe(rows) and a['stats']['domain']==0 and
            np.array_equal(v['accepted']==0,v['raw_max']>PLAN['raw']),'Gate and failures')
    link=au.timeline(m,rows,tape,prefix['state'])
    accounting,premium=au.checks(m,rows)
    require(max(link,accounting)<1e-12 and premium<PLAN['raw'],'Timing and identities')
    failures={}
    for j,f in zip(np.flatnonzero(v['accepted']==0),read(loc/'failures.json'),strict=True):
        i,h=divmod(int(j),N)
        require(f['index']==i and f['h']==h and f['branch']==-1 and f['prefix']==prefix and
            f['sequence']==tape[i,:h+1].tolist() and f['worst']==worst[j]==sm.I_EULER and
            f['settlement']==v['settlement'][j] and len(f['errors'])==431 and not f['domain'] and
            f['errors'][sm.I_EULER]==v['raw_max'][j] and
            all(f['errors'][k]==v[k][j] for k in rp.E35),'Failure provenance')
        failures[i,h]=f
    sha=digest(loc/'audit.json')
    return rows,failures,dict(tag=tag,sha=sha,link=link,algebra=accounting,parity=premium)


def decisions(m,rows):
    """Recall B on each current state and verify every next inherited coordinate, including bonds."""
    tab=au.table(rows)
    states=rows[:,-17:]
    e=0.
    for a in range(0,len(states),24):
        b=min(a+24,len(states))
        x=states[a:b]
        ctrl=m.controls(None,x)
        fields={'q':'Q','spot':'P','j':'J_choice','forward':'F','c':'C','bond_price':'bond_price',
                'output':'output','ds':'flexible'}
        for short,name in fields.items():
            e=max(e,np.max(abs(ctrl[short]-tab[name][a:b])))
        for j,key in enumerate(('H_I','H_D','H_F')):
            e=max(e,np.max(abs(ctrl['h'][:,j]-tab[key][a:b])))
        for k,name in [(1,'cI_rel'),(3,'cF_rel')]:
            e=max(e,np.max(abs(ctrl['consumption'][:,k]/m.c0.consumption[k]-1-tab[name][a:b])))
        active=np.flatnonzero(tab['h'][a:b]<N-1)
        now=active+a
        after=m.successors(x,ctrl)[active,tab['draw'][now+1].astype(int)]
        if len(active):
            e=max(e,np.max(abs(after-states[now+1])))
    require(e<PLAN['scalar_match'],'All-state decisions')
    return float(e)


def workload(failures):
    """Each failure is also the predecessor of the next state when both failed."""
    chosen={}
    for arm,k,i,h in failures:
        require(arm>0 and h>0,'Need a predecessor and zero arm')
        for t in (h-1,h):
            chosen[arm,k,i,t]='failure' if (arm,k,i,t) in failures else 'before'
            chosen[0,k,i,t]='zero'
    return chosen


def archived(m,record,folder):
    lookup={}
    manifest=[]
    bad={}
    paths=[]
    for arm,k,tag,seq in names():
        prefix=record['cases'][f'{arm}_{k*17}']
        a,fail,s=read_block(m,folder,prefix,arm,k,tag,seq[:,2:])
        lookup[arm,k]=a
        manifest.append(s)
        bad.update({(arm,k,i,h):v for (i,h),v in fail.items()})
        for i in range(2):
            z=au.table(a[i*N:(i+1)*N])
            off=np.flatnonzero(z['accepted']==0)
            peak=int(np.argmax(z['raw_max']))
            key=dict(arm=arm,ratio=record['rules'][arm]['ratio'],group=k,index=i)
            paths.append(dict(**key,sign=m.eps[k].astype(int).tolist(),failed=len(off),
                first=int(off[0]+LAG) if len(off) else None,last=int(off[-1]+LAG)if len(off)else None,
                worst=peak+LAG,peak=float(z['raw_max'][peak]),cI_min=float(min(z['cI_rel'])+1),
                cI_peak=float(z['cI_rel'][peak]+1)))
    pop=np.vstack(list(lookup.values()))
    data=au.table(pop)
    total=rp.describe(pop)
    raw=data['raw_max']
    rel=1+data['cI_rel']
    lower=rel[raw>PLAN['raw']].min()
    total.pop('rejected')  # index restarts within each block
    total.pop('first')
    total.update(links=max(x['link']for x in manifest),algebra=max(x['algebra']for x in manifest),
        min_rel=float(min(rel)),min_rel_bad=float(lower),lower_pass=int(np.sum(rel<lower)),
        opposite_peak=max(x['peak']for x in paths if x['index']==1),
        anchor_peak=max(x['peak']for x in paths if x['arm']==0),
        until_first=float(max(raw[data['h']<min(k[-1]for k in bad)])))
    return lookup,bad,paths,total,manifest


def stored_gap(log,trace,err,stats,state):
    require(set(err)==set(log['errors']),'All residual names')
    difference=max(abs(err[k]-log['errors'][k]) for k in err)
    require(max(abs(v)for v in log['errors'].values())==log['errors'][sm.I_EULER],
            'Saved maximum')
    for original,actual in [(log['state'],state.as_dict()),(log['decision'],trace[0][1].as_dict())]:
        require(set(original)==set(actual),'Scalar fields')
        for k,v in original.items():
            difference=max(difference,float(np.max(abs(np.asarray(v)-actual[k]))))
    require({k for k,v in err.items()if abs(v)>PLAN['raw']}==
            {k for k,v in log['errors'].items()if abs(v)>PLAN['raw']},'Raw exceedance identity')
    return difference


def replay(m,lookup,bad):
    samples=[]
    full=[]
    payoff=[]
    parts=[]
    coords=[]
    selected=workload(bad)
    for key,label in sorted(selected.items()):
        arm,k,i,h=key
        j=i*N+h
        a=lookup[arm,k]
        st=m.unpack_state(a[j,-17:])
        row=au.table(a)
        meta=dict(arm=arm,group=k,index=i,h=h+LAG,role=label)
        r,err,children,terms,trace,z=sm.scalar(m,st)
        diff=max(abs(r['raw']-row['raw_max'][j]),abs(r['settlement']-row['settlement'][j]),
                 abs(r['stock_gap']-row['inventory_gap'][j]),
                 *(abs(err[name]-row[name][j])for name in rp.E35))
        if label=='failure':
            diff=max(diff,stored_gap(bad[key],trace,err,r,st))
        if h+1<N:
            child=int(row['draw'][j+1])
            diff=max(diff,float(np.max(abs(trace[1+child][0]-a[j+1,-17:]))))
        require(r['passed']==bool(row['accepted'][j]) and diff<PLAN['scalar_match'],'Scalar agreement')
        coords.append(z)
        extra={name:float(row[name][j])for name in ('P','Q','I','wealth_I','K_e','C')}
        samples.append(dict(**meta,**r,**extra,archive_gap=diff,predecessor=(arm,k,i,h+1)in bad))
        full.append(dict(**meta,**err))
        payoff.extend(dict(**meta,**b) for b in children)
        parts.extend(dict(**meta,**b) for b in terms)
    return samples,full,payoff,parts,np.stack(coords)


def geometry(cache,samples,z):
    measures=[]
    cases=[]
    witnesses=[]
    for key,source in [('fit',cache[:,0]),('union',cache.reshape(-1,len(sm.COORDS)))]:
        result,planes=sm.screen(np.ascontiguousarray(source),z)
        witnesses.extend(dict(basis=key,**v) for v in planes)
        for p,d,positions in zip(samples,result,z,strict=True):
            meta={k:p[k]for k in ('arm','group','h','role')}
            cases.append(dict(**meta,basis=key,**d,current=positions[0].tolist()))
        guard=PLAN['support_guard']
        for role in SCHEMA:
            a=[d for d in cases if d['basis']==key and d['role']==role]
            count=lambda k:sum(bool(v[k] is not None and v[k]>guard)for v in a)
            measures.append(dict(basis=key,nodes=len(source),role=role,points=len(a),
                axis=count('axis_gap'),pair=count('pair_gap'),outer=count('gap'),
                children=sum(v['children']for v in a),planes=len(planes)))
    return measures,cases,witnesses


def account(samples,full,children,decomp):
    some=[s for s in samples if s['role']=='failure']
    zero={(s['group'],s['h']):s for s in samples if s['role']=='zero'}
    match=[(r,zero[r['group'],r['h']]) for r in some]
    count=Counter()
    rest=0.
    outside=Counter()
    clipped=0
    for r in full:
        if r['role']!='failure':
            continue
        count.update(k for k,v in r.items()if k.startswith('E') and abs(v)>PLAN['raw'])
        rest=max(rest,max(abs(v)for k,v in r.items()if k.startswith('E') and k not in (sm.I_EULER,*sm.ENV)))
        active=[k for k in sm.ENV if abs(r[k])>PLAN['raw']]
        clipped+=bool(active)
        outside[len(active)]+=1
    channels=[]
    for key in sm.ENV:
        part=[r for r in decomp if r['role']=='failure' and r['key']==key]
        require(len(part)==len(some) and all(x['total']>0 and x['mass']>0 for x in part),'Signs')
        channels.append(dict(name=key,n=count[key],max=max(x['total']for x in part),
            max_rest=max(abs(x['rest'])for x in part),
            min_ratio=min(x['mass']/x['total']for x in part),
            max_ratio=max(x['mass']/x['total']for x in part)))
    margins=('capacity','delivery','wealth','debt','collateral','min_c','cI','denom_min','denom_prod','J')
    floors={k:min(float(c[k])for c in children if c['role']=='failure')for k in margins}
    moment=max(abs(x['decimal_error'])for x in samples)
    max_raw=max(x['raw']for x in samples)
    min_bad=min(x['decimal']for x in some)
    matched={k:[min(float(r[k]-s[k])for r,s in match),max(float(r[k]-s[k])for r,s in match)]
             for k in ('wealth_I','K_e','cI_rel','e35')}
    highest=max(some,key=lambda d:d['raw'])
    selected={k:highest[k]for k in ('arm','group','h','raw','decimal','cI_rel','abs_euler_slope')}
    return dict(points=len(samples),children=len(children)-len(samples),
                role_counts=dict(Counter(x['role']for x in samples)),
                passed=sum(s['passed']for s in samples),predecessors=sum(s['predecessor']for s in samples),
                worst=selected,max_raw=max_raw,min_decimal=min_bad,decimal_error=moment,
                matching=max(float(s['archive_gap'])for s in samples),
                settlement=max(float(s['settlement'])for s in samples),
                fail_margins=floors,min_gap=min(s['stock_gap']for s in some),
                lower_cI=min(float(s['cI_rel'])for s in some),upper_cI=max(float(s['cI_rel'])for s in some),
                slopes=[min(float(s['abs_euler_slope'])for s in some),max(float(s['abs_euler_slope'])for s in some)],
                paired=matched,case_count=[outside[k]for k in range(6)],cofail=clipped,
                exceeded=dict(count),max_other=rest,envelopes=channels)


def groups(paths):
    out=[]
    for arm in range(7):
        data=[p for p in paths if p['arm']==arm]
        missed=[p for p in data if p['failed']]
        require(len(data)==32 and all(p['index']==0 and p['last']==68 and p['failed']==69-p['first']
                for p in missed),'Failure continuity')
        out.append(dict(arm=arm,ratio=data[0]['ratio'],failed=sum(m['failed']for m in missed),
            affected=len(missed),accepted=len(data)-len(missed),peak=max(p['peak']for p in data),
            dates=[[p['group'],p['first']]for p in missed]))
    return out


def validate(r):
    check_hashes(r,FILES)
    prior=cs.validate(read(cs.OUT))
    require(r['plan']==PLAN and r['policy']==prior['policy'] and r['trees']==prior['tree_archives']
            and r['signs']==[[i,j,k,l]for i in [-1,1]for j in [-1,1]for k in [-1,1]for l in [-1,1]],
            'Model and assumptions')
    a=r['archive']
    require(a['n']==112*2*66 and a['failed']==140 and a['domain']==0 and a['inventory']==0 and
            a['until_first']<=PLAN['raw'] and a['anchor_peak']<=PLAN['raw'] and
            a['opposite_peak']<=PLAN['raw'] and min(a['slack'].values())>0 and a['variance']>0 and
            a['settlement']<=PLAN['settlement'] and a['links']<1.e-12 and a['algebra']<1.e-12 and
            a['decisions']<=PLAN['scalar_match'],'Stress coverage')
    count=0
    for j,(arm,original) in enumerate(zip(r['arms'],prior['tree'],strict=True)):
        require(arm['arm']==j and arm['ratio']==original['ratio'] and
                arm['accepted']+arm['affected']==32 and arm['affected']==len(arm['dates'])
                and [i for i,h in arm['dates']]==([0,1,4,5] if j else [])
                and all(LAG<h<=68 for i,h in arm['dates'])
                and sum(69-h for i,h in arm['dates'])==arm['failed'],'Date correction')
        count+=arm['affected']
    require(count==24 and sum(v['failed']for v in r['arms'])==a['failed'] and
            a['peak']==max(v['peak']for v in r['arms']),'Complete paths')
    b=r['replay']
    require(b['role_counts']['failure']==a['failed']==b['predecessors'] and
            b['role_counts']['before']==count and b['passed']==b['points']-a['failed'] and
            b['points']==sum(b['role_counts'].values()) and b['children']==16*b['points'] and
            b['max_raw']==b['worst']['raw'] and b['min_decimal']>PLAN['raw'] and
            b['decimal_error']<PLAN['decimal_match'] and b['matching']<PLAN['scalar_match'] and
            min(b['fail_margins'].values())>0 and b['min_gap']>0 and
            b['settlement']<=PLAN['settlement'],'All scalar confirmations')
    close(b['max_raw'],a['peak'],PLAN['scalar_match'])
    require(b['exceeded'][sm.I_EULER]==a['failed'] and set(b['exceeded'])=={sm.I_EULER,*sm.ENV}
            and [e['name']for e in b['envelopes']]==list(sm.ENV) and
            all(e['n']==b['exceeded'][e['name']]for e in b['envelopes']) and
            b['max_other']<=PLAN['raw'] and b['cofail']==sum(b['case_count'][1:]) and
            sum(b['case_count'])==a['failed'] and sum(e['n']for e in b['envelopes'])==
            sum(i*x for i,x in enumerate(b['case_count'])),'Envelope accounting')
    for v,(ref,role) in zip(r['geometry'],((x,y)for x in ('fit','union')for y in SCHEMA),strict=True):
        require(v['role']==role and v['basis']==ref and v['nodes']==12840*(9 if ref=='union' else 1) and
                b['role_counts'][role]==v['points'] and 0<=v['axis']<=v['pair']<=v['outer']<=v['points']
                and 0<=v['children']<=16*v['points'],'Finite-support test')
    return r


def run(base,root,lab,out):
    sig=fingerprints(FILES)
    folder=lab/'持货路径'
    identity=digest(folder/'design.json')
    m,info,record=register(base,root,lab)
    lookup,bad,paths,total,manifest=archived(m,record,folder)
    print('verified',len(paths),'paths;',len(bad),'failures',flush=True)
    samples,errors,branches,parts,coords=replay(m,lookup,bad)
    detail=account(samples,errors,branches,parts)
    print('scalar',len(samples),'visits;',detail['cofail'],'joint violations',flush=True)
    data=sm.development(base,root,info)
    hull,support,witness=geometry(data,samples,coords)
    print('geometric separation',[g['outer']for g in hull],flush=True)
    total['decisions']=decisions(m,np.vstack(list(lookup.values())))
    require(identity==digest(folder/'design.json') and all(digest(folder/r['tag']/'audit.json')==r['sha']
            for r in manifest) and digest(root/'统一冻结/weights.npy')==info['weights'],'Input drift')
    result=validate(dict(sha256_lf=sig,plan=PLAN,policy=info['weights'],signs=m.eps.astype(int).tolist(),
        trees=read(cs.OUT)['tree_archives'],design=identity,archive=total,arms=groups(paths),
        replay=detail,geometry=hull))
    trace=[dict(arm=s['arm'],group=s['group'],h=s['h'],child=j-1,coordinates=v.tolist())
           for s,z in zip(samples,coords,strict=True) for j,v in enumerate(z)]
    return finish(private_directory(out),result,{'blocks.csv':manifest,'paths.csv':paths,'scalar.csv':samples,
        'residuals.csv':errors,'children.csv':branches,'envelopes.csv':parts,'geometry.csv':support,
        'coordinates.csv':trace,'witnesses.csv':witness})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','lab','out'):
        p.add_argument('--'+arg,type=Path)
    p.add_argument('--publish',action='store_true')
    args=vars(p.parse_args())
    publish=args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Full local paths')
        rec=run(**args)
        if publish:
            write_json(OUT,rec)
        elif OUT.exists():
            require(read(OUT)==rec,'Report mismatch; preserve both for review')
    else:
        require(not publish,'Full input required')
        rec=validate(read(OUT))
    print(rec['archive']['n'],rec['archive']['failed'],rec['replay']['exceeded'])
