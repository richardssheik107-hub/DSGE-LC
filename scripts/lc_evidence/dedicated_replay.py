"""Restore G6's strict continuation domain for the event and opening-stock studies.

No fitting or root solving. Rebuild every continuation state from each frozen
decision and check the original separate lines, stocks, budgets and hard floors.
"""
import argparse
from pathlib import Path

import numpy as np

from . import stock_ladder as sl
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

cr, exp, fa = sl.old, sl.exp, sl.ca.fa
OUT = VERIFY/'lc_evidence_dedicated_replay_20261223.json'
FILES = list(dict.fromkeys([*sl.FILES,cr.OUT,sl.OUT,Path(__file__).resolve()]))
KEYS = [t+'_'+k for t in ('own','toll') for k in fa.ROUTES]+['rush']
LIMIT,CASH = sl.PLAN['limits']
PLAN = dict(roles=sl.PLAN['roles'], labels=cr.PLAN['labels'], levels={'child':16,'leaf':256},
            axes=KEYS, limits=sl.PLAN['limits'], link=1.e-12,
            rule='Retain prior failures. Enforce G6 dedicated cell capacities and strict positive rush '
                 'on every continuation state. Check original G6 static ledgers and slack. '
                 'Inherit prior dynamic audits. No new dynamic condition at leaves.')


def prior():
    return cr.validate(read(cr.OUT))['results'],sl.validate(read(sl.OUT))['roles']


def groups(source):
    if source=='event':
        return {k:len(exp.signs(k)) for k in PLAN['labels']}
    return {'s%d_f%d'%(i,h):len(sl.PLAN['additions'])
            for i in sl.PLAN['signs'] for h in sl.PLAN['funding']}


def controls(work,role,m,ref,aug):
    original=work/'分支验证B'/role
    solved=work/('求解A_'+role)
    parent,values=cr.read_frozen(solved,role)
    require(read(original/'audit.json')==ref and digest(solved/'solve.json')==ref['solve']
            and parent['event_policy']==ref['policy'] and
            all(digest(original/k)==h for k,h in ref['raw'].items()),'Frozen event chain')
    table=rows(original/'outcomes.csv',ref['local_sha256']['outcomes.csv'])
    states=read(original/'state.json')
    order=[(k,i) for k in PLAN['labels'] for i in exp.signs(k)]
    require([(r['case'],int(r['sign'])) for r in table]==order and
            len(states)*2==len(order),'All event draws')
    for j,item in enumerate(states):
        tag=item['case']
        indices=item['initial']
        require([(tag,i) for i in indices]==order[2*j:2*j+2] and
                np.array_equal(item['controls'],values[tag][exp.signs(tag).index(indices[0])//2]),'Event samples')
        pair=[exp.setup(m,tag,i) for i in indices]
        x=np.stack([p[0] for p in pair])
        require(np.array_equal(item['current'],x),'Initial levels')
        v=np.tile(item['controls'],(len(x),1))
        z=sl.c.recover(m,x,*sl.c.control(m,v),*pair[0][1:])
        old=[]
        for idx,r in zip(indices,table[2*j:2*j+2],strict=True):
            passed=cr.accepted({k:float(r[k]) for k in ('current','following','slack','settlement')})
            require(str(passed)==r['valid'] and passed==(idx not in ref['cases'][tag]['failures']),
                    'Event sign status')
            old.append(passed)
        yield 'event',tag,indices,old,x,z,item

    original=work/'增库复核A'/role
    solved=work/'增库求解A'/role/'frozen.json'
    require(read(original/'audit.json')==aug and digest(original/'nodes.json')==aug['nodes']
            and digest(solved)==aug['frozen'] and
            digest(original/'check.csv')==aug['local_sha256']['check.csv'],'Frozen ladder chain')
    archive=read(solved)
    check_hashes(archive,sl.FILES)
    require(archive['source']==ref['policy'] and archive['plan']==sl.PLAN and
            archive['role']==role,'Same base controls')
    for r,item,row in zip(archive['samples'],read(original/'nodes.json'),aug['results'],strict=True):
        i,h,t=identity=[r[k] for k in ('sign','financed','amount')]
        require(item['key']==identity==[row[k] for k in ('sign','financed','amount')],'Ladder points')
        x=exp.setup(m,'base',i)[0][None]
        x[0,18]+=t*m.c0.q
        cash=t*m.c0.q*m.c0.spot*h
        x[0,12]-=cash
        x[0,13]+=cash
        require(np.array_equal(x[0],r['state']),'Opening state')
        z=sl.c.recover(m,x,*sl.c.control(m,np.array(r['controls'])[None]),np.zeros(3),0.)
        yield 'ladder','s%d_f%d'%(i,h),[sl.PLAN['additions'].index(t)],[row['valid']],x,z,item


def margins(m,x,z):
    """Use actual separate throughput; reserve shares are not dynamically fungible."""
    a=np.column_stack([z['a_'+k] for k in fa.ROUTES])
    q=np.column_stack([z['q_'+k] for k in fa.ROUTES])
    toll=np.column_stack([z['toll_'+k] for k in fa.ROUTES])
    p=m.p
    dedicated=m.mix*m.tau*m.c0.commitment*(1.-m.e+m.e/p.inventory_survival)/m.c0.q
    own=m.usable*a*(m.shares-dedicated)-(q-toll)
    client=m.usable*a*dedicated-toll
    # Current flexible deliveries and fresh contractual production, without next month's pre-made stock.
    rush=m.share*(z['ds']+(1.-m.e)*x[:,19])-p.inventory_survival*x[:,18]
    return np.column_stack([own,client,rush])


def level(m,f,state,idx):
    x=state.reshape(-1,m.ns)
    z=cr.repeat_controls(m,f,x,np.tile(idx,len(x)//len(idx)))
    detail=fa.detail(m,x,z)
    caps=margins(m,x,z)
    matrix=np.column_stack([caps,detail['floor'],detail['peak'],abs(z['settlement_error'])])
    require(np.isfinite(matrix).all() and
            np.all(detail['floor']<=caps.min(1)+1.e-12),'Dedicated physical account')
    return z,matrix


def replay(m,f,x,z,item):
    # These are the original event decisions. Only children and leaves face G6 restrictions.
    y=m.successors(x,z)
    one,a=level(m,f,y,np.arange(16)//2)
    last=m.successors(y.reshape(-1,m.ns),one)
    idx=((np.arange(16)//2)[:,None]*8+np.arange(16)[None,:]//2).ravel()
    _,b=level(m,f,last,idx)
    err=float(abs(y-np.asarray(item['after'])).max())
    if 'children' in item:
        err=max(err,float(abs(last-np.asarray(item['children'])).max()))
    require(err<=PLAN['link'],'Transition drift')
    return err,dict(child=a.reshape(len(x),16,-1),leaf=b.reshape(len(x),256,-1))


def summary(a):
    bad=a[:,:7]<=0.
    other=(a[:,7]<=0.)|(a[:,8]>LIMIT)|(a[:,9]>CASH)
    return dict(n=len(a),minimum=a[:,:7].min(0).tolist(),nonpositive=bad.sum(0).tolist(),
                any_line=int(bad[:,:6].any(1).sum()),invalid=int((bad.any(1)|other).sum()),
                floor=float(a[:,7].min()),peak=float(a[:,8].max()),cash=float(a[:,9].max()))


def status(old,stats):
    return bool(old and all(g['invalid']==0 for g in stats.values()))


def run(base,out,role):
    private_directory(out)
    r,t=prior()
    m,f=sl.c.load(base/'夜间推进_20261223',PLAN['roles'][role])
    fa.check_model(m)
    require(np.array_equal(m.eps[::2,:3],m.eps[1::2,:3]) and
            np.all(m.eps[::2,3]!=m.eps[1::2,3]),'Paired collateral only')
    results={'event':{},'ladder':{}}
    log,checks=[],[]
    high=0.
    for source,tag,ids,prev,x,z,item in controls(base/'库存产线_20261223',role,m,r[role],t[role]):
        err,values=replay(m,f,x,z,item)
        high=max(err,high)
        if tag not in results[source]:
            print(role,source,tag,flush=True)
            results[source][tag]=[]
        for j,(index,old) in enumerate(zip(ids,prev,strict=True)):
            coord=dict(source=source,tag=tag,index=index)
            stats={}
            for k,v in values.items():
                stats[k]=summary(v[j])
                for h,a in enumerate(v[j]):
                    log.append(dict(**coord,level=k,branch=h,**dict(zip(KEYS+['floor','peak','cash'],a,strict=True))))
            check=dict(**coord,old=old,now=status(old,stats),link=err)
            checks.append(check)
            results[source][tag].append((check,{k:v[j] for k,v in values.items()}))
    for series in results.values():
        for tag,items in series.items():
            fail=lambda name:[r['index'] for r,_ in items if not r[name]]
            info=dict(n=len(items),old_fail=fail('old'),new_fail=fail('now'))
            for k in PLAN['levels']:
                info[k]=summary(np.vstack([a[k] for _,a in items]))
                info[k]['failed']=[r['index'] for r,a in items if summary(a[k])['invalid']]
            series[tag]=info
    return finish(out,dict(role=role,plan=PLAN,sha256_lf=fingerprints(FILES),data=results,link=high),
                  {'states.csv':log,'starts.csv':checks})


def validate(v):
    check_hashes(v,FILES)
    r,t=prior()
    require(v['plan']==PLAN and list(v['roles'])==list(PLAN['roles']),'Roles')
    for role,record in v['roles'].items():
        require(0<=record['link']<=PLAN['link'] and list(record['data'])==['event','ladder']
                and set(record['local_sha256'])=={'starts.csv','states.csv'},'Sources')
        for name,series in record['data'].items():
            sizes=groups(name)
            require(list(series)==list(sizes),'All groups')
            for tag,a in series.items():
                ids=exp.signs(tag) if name=='event' else list(range(sizes[tag]))
                if name=='event':
                    old=r[role]['cases'][tag]['failures']
                else:
                    xs=[b for b in t[role]['results'] if 's%d_f%d'%(b['sign'],b['financed'])==tag]
                    old=[i for i,b in enumerate(xs) if not b['valid']]
                require(a['n']==sizes[tag] and old==a['old_fail'],'All original failures retained')
                bad=set(old)
                for k,num in PLAN['levels'].items():
                    b=a[k]
                    n=sizes[tag]*num
                    margins=np.array(b['minimum'])
                    counts=np.array(b['nonpositive'])
                    require(b['n']==n and margins.shape==counts.shape==(7,) and
                            np.isfinite([*margins,b['floor'],b['peak'],b['cash']]).all() and
                            np.array_equal(margins<=0,counts>0) and min(counts)>=0 and
                            max(counts[:6])<=b['any_line']<=sum(counts[:6]) and
                            max(b['any_line'],counts[6])<=b['invalid']<=n and
                            b['floor']<=min(margins)+1.e-12 and
                            (b['invalid']==0)==(b['floor']>0 and b['peak']<=LIMIT and
                                               b['cash']<=CASH and min(margins)>0),'G6 ledger')
                    require(len(b['failed'])<=b['invalid']<=num*len(b['failed']) and
                            sorted(set(b['failed']))==b['failed'] and set(b['failed'])<=set(ids),
                            'Failed origins')
                    bad.update(b['failed'])
                require(sorted(bad)==a['new_fail'],'No reinstatement')
    return v


def collect(folder):
    rec=dict(plan=PLAN,sha256_lf=fingerprints(FILES),roles={})
    for role in PLAN['roles']:
        p=folder/role
        v=read(p/'audit.json')
        require(v['plan']==PLAN and v['role']==role and v['sha256_lf']==rec['sha256_lf'] and
                all(digest(p/k)==h for k,h in v['local_sha256'].items()),'Local archive')
        rec['roles'][role]={k:v[k] for k in ('link','data','local_sha256')}
    return validate(rec)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--role',choices=PLAN['roles'])
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    cfg=cli.parse_args()
    if cfg.role:
        require(cfg.base is not None and not cfg.publish,'Separate run and publication')
        run(cfg.base,cfg.out/cfg.role,cfg.role)
    else:
        v=collect(cfg.out)
        if cfg.publish:
            write_json(OUT,v)
        print('Verified roles',list(v['roles']))
