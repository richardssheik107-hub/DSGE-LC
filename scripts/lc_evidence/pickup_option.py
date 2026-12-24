"""230. A one-month storage option on mature prepaid lots, evaluated at zero extra storage."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_extension as ext
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, rows, write_json)

st = ext.st
OUT = VERIFY/'lc_evidence_pickup_option_20261224.json'
FILES = list(dict.fromkeys([*ext.FILES,st.OUT,ext.OUT,Path(__file__).resolve()]))
PLAN = dict(factors=list(st.fit.FACTORS),order=6,paths=16,months=120,branches=16,
            seed=ext.PLAN['seed'],beta=.99,gamma=2.,a=.99,e=.25,late=.25,
            alpha_c=.1,alpha_s=.15,fees=[0.,.02],tolerance=ext.rep.PLAN['limit'],
            position='After innovation, before use. Only mature prepaid lots; pickup next month mandatory.',
            scope='One-sided KKT at zero carry on all archived 226 paths. No positive-carry solution.')
FIELDS = ('q spot ds due due_next c pb yb charge point_price advance_price shadow_due '
          'physical inv client earmarked bond_price toll').split()


def reference(s):
    d = ext.validate(read(ext.OUT))
    old = st.validate(read(st.OUT))
    require(d['selection']==digest(st.OUT,True),'222 source')
    i = PLAN['factors'].index(s)
    h,r = old['cases'][i]['high'],d['cases'][i]
    require(r['passed'] and r['policy']==h['policy'] and r['correction']==h['projection'],
            'Policy identity')
    return h,r


def history(folder,s):
    h,ref = reference(s)
    report,z,flags,fail = ext.check_panel(folder,s,h)
    require(not fail and flags.all() and all(ref[k]==v for k,v in report.items()),
            'Same archived equilibrium checks')
    raw = rows(folder/'paths.csv',read(folder/'audit.json')['local_sha256']['paths.csv'])
    x = np.array([json.loads(r['state']) for r in raw]).reshape(120,16,27)
    return x,z,ref


def values(z):
    v = {k:z[k] for k in FIELDS}
    v['consumption'] = z['consumption'][:,2]
    v['v'] = PLAN['alpha_c']*z['pb']*z['yb']/z['due']
    return v


def capture(m,f,x):
    z = f(x)
    y = m.successors(x,z)
    child = f(y.reshape(256,m.ns))
    now = values(z)
    nxt = {k:r.reshape(16,16) for k,r in values(child).items()}
    weights = m.p.beta*m.prob*(nxt['consumption']/now['consumption'][:,None])**-m.p.gamma[2]
    d = {**{'now_'+k:v for k,v in now.items()},**{'next_'+k:v for k,v in nxt.items()},
         'weight':weights,'x':x,'y':y}
    return d,st.a.attach(m,z)


def gaps(d):
    """Cost of giving up current use less discounted gain after one month of survival."""
    resale = (d['weight']*d['next_v']).sum(-1)
    zero = d['now_v']-PLAN['a']*resale
    return np.stack([zero+h for h in PLAN['fees']])


def identities(d):
    a,e = PLAN['a'],PLAN['e']
    w = d['weight']
    lead = d['now_due_next']
    released = e*d['now_due']
    full = d['now_physical']
    # Extra custody starts now. No change in paid production or processing.
    checks = dict(
        book=lead-(.75*d['now_c']+.25*d['x'][:,:,5]),
        carried=d['next_due']-lead[:,:,None],
        paid=a*(d['now_client']+d['now_earmarked'])-e*lead,
        mass=d['now_q']+a*d['x'][:,:,18]+released-d['now_ds']-d['now_due']-full,
        purchase=d['now_shadow_due']+e/a*d['now_advance_price']-
                (w*(d['next_v']-(1-e)*d['next_point_price'])).sum(-1),
        sdf=w.sum(-1)-d['now_bond_price'],
        order=.15*(d['now_c']-d['x'][:,:,5])-.75*d['now_shadow_due']-
              (w*(.25*d['next_shadow_due']+.15*(d['next_c']-d['now_c'][:,:,None]))).sum(-1))
    for tag in ('now_','next_'):
        z = {k:d[tag+k] for k in FIELDS}
        checks[tag+'point'] = z['point_price']-z['spot']-.5*z['charge']
        checks[tag+'toll'] = z['toll']-.5*((1-e)*z['due']+e*z['due_next']/a)
        checks[tag+'marginal'] = d[tag+'v']*z['due']-PLAN['alpha_c']/PLAN['alpha_s']*z['spot']*z['ds']
    return {k:float(np.max(abs(x))) for k,x in checks.items()}


def scenario(d,g,h):
    t,i = map(int,np.unravel_index(g.argmin(),g.shape))
    short = g < -PLAN['tolerance']
    first = np.argwhere(short)
    return dict(fee=h,minimum=float(g[t,i]),maximum=float(g.max()),median=float(np.median(g)),
                minimum_at=[t,i],sign=int(d['tape'][i,t]),current_value=float(d['now_v'][t,i]),
                delayed_value=float(PLAN['a']*(d['weight'][t,i]@d['next_v'][t,i])),
                eligible=float(PLAN['e']*d['now_due'][t,i]),
                near_zero=int(np.sum(abs(g)<=PLAN['tolerance'])),
                negative=int((g<0.).sum()),failures=int(short.sum()),failed_paths=int(short.any(0).sum()),
                first=first[0].tolist() if len(first) else None,
                by_period=[float(np.min(x)) for x in np.split(g,2)],
                finite_pass=bool(not short.any()))


def summarize(d):
    require(d['weight'].shape==(120,16,16) and d['x'].shape==(120,16,27) and
            np.isfinite(d['weight']).all() and np.min(d['weight'])>0. and
            np.array_equal(d['tape'],ext.tape()),'Conditional dates')
    checks = identities(d)
    require(max(checks.values())<=PLAN['tolerance'],'Boundary equations')
    g = gaps(d)
    require(np.isfinite(g).all() and min(d['now_due'].min(),d['next_due'].min(),
            d['now_v'].min(),d['next_v'].min())>0.,'Positive utility and capacity')
    return dict(points=g[0].size,children=d['weight'].size,maxima=checks,
                minimum_capacity=float(PLAN['e']*d['now_due'].min()),
                terms=[scenario(d,r,h) for r,h in zip(g,PLAN['fees'],strict=True)])


def worker(base,root,work,out,s):
    private_directory(out)
    x,archive,ref = history(work/str(s),s)
    tape = ext.tape()
    blocks = []
    err = 0.
    with st.fit.design(s):
        m,f,meta = st.proj.load(base,root,s,6)
        p = m.p
        require((p.beta,p.gamma[2],p.inventory_survival,m.e,m.late,p.alpha_c,p.alpha_s,
                 m.charge_store,m.tau,p.adjustment_c)==(.99,2.,.99,.25,.25,.1,.15,.02,.5,.15)
                and meta['policy']==ref['policy'] and meta['correction']==ref['correction'],
                'G6 accounts and frozen rules')
        opening = np.tile(m.base,(16,1))
        opening[:,:4] += m.eps[tape[:,0]]*p.shock_scales
        np.testing.assert_allclose(opening,x[0],atol=1.e-13,rtol=0.)
        for t,xx in enumerate(x):
            result,z = capture(m,f,xx)
            blocks.append(result)
            err = max(err,max(float(abs(z[k]-archive[k][:,t]).max()) for k in ext.rep.FIELDS))
            if t+1 < len(x):
                np.testing.assert_allclose(result['y'][np.arange(16),tape[:,t+1]],
                                           x[t+1],atol=1.e-12,rtol=0.)
            if (t+1)%30==0:
                print(s,t+1,err,flush=True)
    require(err<1.e-12,'Recorded policy')
    data = {k:np.stack([b[k] for b in blocks]) for k in blocks[0]}
    data.update(tape=tape,eps=m.eps)
    data['slack'] = gaps(data)
    data['failures'] = np.argwhere(data['slack'] < -PLAN['tolerance'])
    path = out/'branches.npz'
    with path.open('xb') as file:
        np.savez_compressed(file,**data)
    record = dict(factor=s,policy=ref['policy'],correction=ref['correction'],archive=ref['source'],
                  file=digest(path),replay_error=err,**summarize(data))
    print(s,record['terms'],flush=True)
    write_json(out/'audit.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,record=record))


def validate(r):
    check_hashes(r,FILES)
    require(r['plan']==PLAN and not r['resolved'] and not r['estimated'] and
            len(r['cases'])==3,'Scope')
    for s,c in zip(PLAN['factors'],r['cases'],strict=True):
        _,prior = reference(s)
        require(c['factor']==s and c['archive']==prior['source'] and c['policy']==prior['policy']
                and c['correction']==prior['correction'] and len(c['file'])==64 and
                c['points']==1920 and c['children']==30720 and c['minimum_capacity']>0. and
                max(c['maxima'].values())<=PLAN['tolerance'] and c['replay_error']<1.e-12,
                'Coverage and original equations')
        first = c['terms'][0]
        for h,o in zip(PLAN['fees'],c['terms'],strict=True):
            t,i = o['minimum_at']
            require(o['fee']==h and 0<=t<120 and 0<=i<16 and o['sign']==ext.tape()[i,t]
                    and o['minimum_at']==first['minimum_at'] and o['minimum']==min(o['by_period'])
                    and o['minimum']<=o['median']<=o['maximum'] and o['eligible']>=c['minimum_capacity']
                    and 0<=o['failed_paths']<=o['failures']<=o['negative']<=1920 and
                    o['finite_pass']==(o['failures']==0)==(o['first'] is None)==
                    (o['minimum']>=-PLAN['tolerance']),'KKT signs')
            require(abs(o['minimum']-o['current_value']+o['delayed_value']-h)<1.e-12 and
                    all(abs(o[k]-first[k]-h)<1.e-12 for k in ('minimum','median','maximum')),
                    'One fee paid today')
    return r


def collect(out,publish):
    data = dict(sha256_lf=fingerprints(FILES),plan=PLAN,resolved=False,estimated=False,cases=[])
    for s in PLAN['factors']:
        folder = out/str(s)
        control = read(folder/'audit.json')
        check_hashes(control,FILES)
        summary = control['record']
        require(control['plan']==PLAN and summary['file']==digest(folder/'branches.npz'),
                'Archive version')
        with np.load(folder/'branches.npz') as bank:
            d = dict(bank)
        require(all(summary[k]==v for k,v in summarize(d).items()) and
                np.array_equal(d['slack'],gaps(d)) and
                np.array_equal(d['failures'],np.argwhere(d['slack'] < -PLAN['tolerance'])),
                'Rebuilt conditions')
        data['cases'].append(summary)
    write_json(out/'audit.json',validate(data))
    if publish:
        write_json(OUT,data)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--factor',type=int,choices=PLAN['factors'])
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    prior = args.base/'库存与交货核验_20261224'
    if args.factor is None:
        collect(args.out,args.publish)
    else:
        require(not args.publish,'Publish only after checking all three rules')
        worker(args.base,prior/'G6A',prior/'延长对照A',args.out/str(args.factor),args.factor)
