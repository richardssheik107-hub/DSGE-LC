"""Independently verify the two archived paired experiments, identities and block provenance."""
import argparse
from pathlib import Path

import numpy as np

from . import region_effects as e
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,rows,close)

rp=e.rp
OUT=VERIFY/'lc_evidence_region_comparison_20261219.json'
FILES=[*e.FILES,e.OUT,e.HOUT,Path(__file__).resolve()]


def auxiliary(root):
    t=root/'并行区块时刻'
    if not t.exists():
        return dict(groups={},workers=0),[]
    d=read(t/'index.json')
    require(d['policy']==read(e.OUT)['summary']['weights'],'Auxiliary policy')
    completed={}
    for name,sig in d['completed'].items():
        require(digest(t/name)==sig,'Worker timing record')
        if name.endswith('_start.json'):
            continue
        x=read(t/name)
        directory=root/(rp.FB if x['pool']=='paired' else e.st.DEST)
        for key,sha in x['outputs'].items():
            require(key not in completed and digest(directory/key/'audit.json')==sha,
                    'Reused block differs')
            record=read(directory/key/'audit.json')
            completed[key]=dict(stage=x['pool'],tag=key,earliest=x['first'],latest=x['end'],
                                count=record['stats']['n'],sha256=sha)
    active={}
    for k in ['paired','history']:
        blocks=[x for x in completed.values() if x['stage']==k]
        if blocks:
            active[k]=dict(t0=min(x['earliest'] for x in blocks),t1=max(x['latest'] for x in blocks),
                 blocks=len(blocks),n=sum(x['count'] for x in blocks))
    return dict(groups=active,workers=d['workers'],sha256=digest(t/'index.json'),
                source=d['source']),list(completed.values())


def grab(folder,receipt,key):
    v=read(receipt)
    require(v==read(folder/'audit.json'),'Full output version')
    return rows(folder/key,v['local_sha256'][key])


def load(root):
    main=read(e.OUT)
    history=read(e.HOUT)
    u=e.validate(main)
    v=e.validate(history,True)
    require(u['index']==digest(root/rp.FB/'index.json') and
            v['index']==digest(root/e.st.DEST/'index.json'),'Archived index')
    original=root/'主效应全期'
    extra=root/'历史差异全期'
    def readset(folder,receipt,keys):
        return {key:grab(folder,receipt,key+'.csv') for key in keys}
    a=readset(original,e.OUT,['response','batches','combination','expectations','factorial'])
    b=readset(extra,e.HOUT,['response','differences'])
    return u,v,a,b


def keyed(rows,label='origin'):
    z={(r[label],r['shock'],r['variable'],int(r['h'])):r for r in rows}
    require(len(z)==len(rows),'Duplicate row')
    return z


def number(x):
    return float(x['response'])


def check_mean(data):
    for r in data:
        avg,x,minus,plus,se=[float(r[k]) for k in ('base','response','minus','plus','se')]
        close((plus+minus)/2,avg,2.e-14)
        close((plus-minus)/2,x,2.e-14)
        close(x-1.96*se,float(r['lo_mc']),2.e-14)
        close(x+1.96*se,float(r['hi_mc']),2.e-14)


def identities(a,b):
    check_mean(a['response'])
    check_mean(b['response'])
    x=keyed(a['response'])
    y=keyed(b['response'])
    z=keyed(b['differences'],'comparison')
    for table,groups,T in [(x,1,rp.T),(y,5,e.H['H']),(z,7,e.H['H'])]:
        require(len(table)==groups*len(e.LABELS)*T*len(e.FIELDS),'Grid size')
        require({k[3] for k in table}==set(range(T)),'Month coverage')
    history=[]
    premium=[]
    for s in e.LABELS:
        for h in range(rp.T):
            def value(k):
                return number(x['anchor',s,k,h])
            close(value('Q'),value('flexible')+value('committed'),2.e-13)
            close(value('H_I')+value('H_D')+value('H_F'),0.,2.e-13)
            close(value('F')+value('premium'),value('expected_spot'),2.e-13)
            close(value('F')-value('P'),value('basis'),2.e-13)
            close(value('committed'),number(x['anchor',s,'C',h-1]) if h else 0.,2.e-13)
            if h<3:
                close(value('K_e'),0.,2.e-13)
            if h==3:
                close(value('K_e'),.45*number(x['anchor',s,'J_choice',0]),2.e-13)
            premium.append(dict(shock=s,h=h,direct=value('premium'),covariance_form=value('premium_cov'),
                                difference=value('premium')-value('premium_cov'),
                                mc_se=float(x['anchor',s,'premium',h]['se'])))
            if h>=e.H['H']:
                continue
            for k in e.FIELDS:
                ref=number(y['anchor',s,k,h])
                arms=[number(y['state'+str(i),s,k,h]) for i in range(4)]
                for j,arm in enumerate(arms):
                    close(float(z[f'state{j}',s,k,h]['value']),arm-ref,2.e-13)
                for name,coef in [('prior_demand',[-.5,-.5,.5,.5]),('prior_cost',[-.5,.5,-.5,.5]),
                                  ('prior_interaction',[1,-1,-1,1])]:
                    close(float(z[name,s,k,h]['value']),float(np.dot(coef,arms)),2.e-13)
                if k in ('P','Q','C','J_choice','K_e','premium') and h in (0,1,3,5,11):
                    history.append(dict(shock=s,h=h,variable=k,matched_anchor=ref,
                         minimum=min(arms),maximum=max(arms),span=max(arms)-min(arms),
                         prior_demand=float(z['prior_demand',s,k,h]['value']),
                         prior_cost=float(z['prior_cost',s,k,h]['value']),
                         d_se=float(z['prior_demand',s,k,h]['se']),m_se=float(z['prior_cost',s,k,h]['se'])))
    for k in e.FIELDS:
        for s in e.LABELS:
            close(number(x['anchor',s,k,0]),number(y['anchor',s,k,0]),1e-13)
    return premium,history


def combined(a):
    x=keyed(a['response'])
    joint={(r['shock'],int(r['h']),r['variable']):float(r['value']) for r in a['combination']}
    factors={(r['term'],int(r['h']),r['variable']):r for r in a['factorial']}
    require(len(factors)==15*rp.T*len(e.FIELDS),'Factorial coverage')
    lines=[]
    for t in range(rp.T):
        for k in e.FIELDS:
            q,m=[number(x['anchor',s,k,t]) for s in e.LABELS[:2]]
            mix=float(factors['z_omega+z_m',t,k]['coefficient'])
            same=joint['omega+m',t,k]
            opposite=joint['omega-m',t,k]
            close(same,q+m+mix,1e-13)
            close(opposite,q-m-mix,1e-13)
            rows_here=[factors[key,t,k] for key in e.NAMES[1:]]
            total=float(rows_here[0]['initial_variance'])
            shares=[float(r['share']) if r['share'] else 0. for r in rows_here]
            close(sum(shares),float(total>0.),1.e-12)
            for j,s in enumerate(e.LABELS):
                close(float(rows_here[j]['coefficient']),number(x['anchor',s,k,t]),1.e-13)
            lines.append(dict(h=t,variable=k,demand=q,cost=m,both=same,opposite=opposite,
                interaction=mix,demand_fraction=shares[0],cost_fraction=shares[1],
                start_cost_fraction=shares[2],collateral_fraction=shares[3],
                higher=sum(shares[4:]),initial_variance=total))
    return lines


def run(root,out):
    hashes=fingerprints(FILES)
    main,history,a,b=load(root)
    extra,archive=auxiliary(root)
    prem,states=identities(a,b)
    common=combined(a)
    tail=[]
    for shock in e.LABELS:
        group=[v for v in prem if v['shock']==shock]
        tail.append(dict(shock=shock,max_direct=max(abs(v['direct']) for v in group),
            max_gap=max(abs(v['difference']) for v in group),initial=group[0]['direct'],
            initial_alt=group[0]['covariance_form']))
    monitoring={}
    for n in e.M['groups'][:-1]:
        d=[r['relative'] for y in main['changes'] if y['shock']!='z_kappa'
           for r in y['progress'] if r['n']==n and r['relative'] is not None]
        monitoring[str(n)]=max(d)
    report=dict(auxiliary=extra,passed=main['passed'] and history['passed'] and main['prior'],
        premium=tail,peak_relative=monitoring,
        examples=[r for r in common if r['h'] in (0,1,3,5) and r['variable'] in ('P','Q','K_e','J_choice')],
        matched=[r for r in states if r['h']==0 and r['variable'] in ('P','Q','J_choice','C')])
    receipt=dict(sha256_lf=hashes,summary=report)
    validate(receipt)
    tables={'premium.csv':prem,'history.csv':states,'joint.csv':common}
    if archive:
        tables['auxiliary.csv']=archive
    return finish(private_directory(out),receipt,tables)


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    prior=e.validate(read(e.OUT))
    history=e.validate(read(e.HOUT),True)
    require(z['passed']==(prior['passed'] and history['passed'] and prior['prior']) and
            len(z['examples'])==16 and len(z['matched'])==16 and len(z['premium'])==4,'Record')
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    x=p.parse_args()
    require(bool(x.root)==bool(x.out),'Specify both directories')
    r=run(x.root,x.out) if x.root else read(OUT)
    print(validate(r)['peak_relative'])
