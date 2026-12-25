"""Section 296. Reconstruct the finite experiment from archived controls and nodes.

--local SOURCE REPLAY checks every saved t=0,1,2 node without solving or calling
the policy. At t=3 only the parent reports (child checks and forecast) survive.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_entry_read as report
from scripts.lc_evidence.record import VERIFY, digest, fingerprints, read, require, rows


SIGNS = list(range(0,16,2))
EPS = np.array(list(product((-1.,1.),repeat=4)))*[.0025,.01,.01,.01]
ZERO,OPEN,LIMIT,BOTH = [0,None],[.01,None],[0,.995],[.01,.995]
CAL = dict(base=[ZERO,ZERO],slots=[OPEN,OPEN],cap=[LIMIT,LIMIT],joint=[BOTH,BOTH],
           later=[ZERO,OPEN],later_cap=[ZERO,LIMIT],later_joint=[ZERO,BOTH],pulse=[OPEN,ZERO])
PAIRS = ('slots-base cap-base joint-base joint-cap joint-slots later-base later_cap-base '
         'later_joint-base later_joint-later_cap later_joint-later pulse-base').split()
DIFF = 'basis premium reserve before dual use arrivals raw_cost'.split()
FIELDS = ('spot forward q inv planned q_sc toll_sc q_mica q_salt a_sc physical earmarked '
          'client ds j c capacity raw_cost arrivals use before reserve own_sc dual premium '
          'forecast basis').split()
COL_SHA = {554:'4dabb6abdb41c559e31e4c979ee9e293be99e7b5a9604261027727495bd847eb',
           558:'431af7c43fa637cb001266c60c5ff0a91904ea74ed15a02052ab5aafb27ced00'}
# Separate adjustment rule, before shocks. The inventory coordinate uses the
# original pre-reservation output reference rather than stationary production.
Q,P = read(VERIFY/'lc_evidence_notice_read_20261223.json')['groups']['reference_0']['anchor']
C,J,I,A = .08502341357078223,.020640047715405608,.008836190324682858,.28508822530051714
HEDGE = [-.5318667751146057,.5389935524325311]
ANCHOR = [Q,C,.6473406965141713,J,J,J,.97*J,-.05,-.1,-.05,*HEDGE,P,Q,I,C,A,A,A,0.,0.,0.,0.]
MIX = np.array([.6,.2,.2])
SHARES = np.array([.4,.35,.25])-.5*C*(.75+.25/.99)*MIX/Q


def near(x,y,tol=2.e-13):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.,equal_nan=False)


def public(v):
    report.validate(v)
    p = v['plan']['event']
    require(p['controls']==SIGNS and p['horizon']==2 and p['calendars']==CAL and
            p['iterations']==[8,5] and p['targets']['raw']==1.e-8 and
            p['targets']['settlement']==1.e-12 and v['plan']['level']==DIFF and
            list(v['changes'])==PAIRS and list(v['audit'])==list(CAL),'Predeclared comparison')
    original = read(VERIFY/'lc_evidence_wealth_stock_20261225.json')
    r = next(i for i in original['cases'] if i['label']=='separate')
    require(v['tail']==dict(policy=r['policy'],sample=r['prior'],correction=r['file']),
            'Section 285 continuation and section 283 precursor')
    require(len(v['hashes'])==8 and set(v['local_sha256'])=={'levels.csv'} and
            all(len(bytes.fromhex(h))==32 for h in [*v['hashes'],v['local_sha256']['levels.csv']]),
            'All archive fingerprints')
    for label,series in v['audit'].items():
        for t,d in enumerate(series):
            peak,slack,err = d['peak'],d['floor'],d['cash']
            cap = (CAL[label]+[ZERO])[t][1]
            require(d['n']==16**(1+t) and d['hits']==(d['n'] if cap else 0)
                    and d['failed']==0 and 0<=err<=min(1.e-12,peak) and peak<=1.e-8
                    and np.isfinite(slack) and slack>0 and d['binding'],'Archived gates and cap hits')
    # These are regression checks of the published directions, not selection criteria.
    for name,sign in [('slots-base',[1,1,-1]),('cap-base',[-1,-1,-1]),
                      ('joint-base',[-1,-1,-1]),('joint-cap',[1,1,-1]),
                      ('later-base',[-1,1,-1]),('pulse-base',[1,-1,-1])]:
        for d,s in zip(v['changes'][name],sign,strict=True):
            require(s*d['spot'][0]<0 and s*d['q'][0]>0 and s*d['own_sc'][0]>0,'Direction')
    for series in v['changes'].values():
        for d in series:
            require(set(d)==set(FIELDS) and np.isfinite(list(d.values())).all(),'All variables')
    # Combining two conditional changes must reproduce the corresponding total.
    for direct,first,second in [('joint-base','joint-cap','cap-base'),
                                ('joint-base','joint-slots','slots-base'),
                                ('later_joint-base','later_joint-later','later-base'),
                                ('later_joint-base','later_joint-later_cap','later_cap-base')]:
        for total,x,y in zip(*(v['changes'][k] for k in (direct,first,second)),strict=True):
            for k in FIELDS:
                a,b = x[k][0],y[k][0]
                expected = a+b if k in DIFF else a+b+a*b/100.
                require(abs(total[k][0]-expected)<1.e-12,'Conditional contrast composition')
    return v


def scores(raw,margin,cash):
    return (np.max(np.abs(raw),axis=1)>1.e-8)|(margin<=0.)|(cash>1.e-12)


def node(z,t,cap):
    n = 2*16**t
    names = z['names'].tolist()
    count = 558 if cap else 554
    raw = z['raw']
    require(raw.shape==(n,count) and len(set(names))==count and
            sha256('\n'.join(names).encode()).hexdigest()==COL_SHA[count] and
            z['state'].shape==(n,27) and all(z[k].shape==(n,) for k in FIELDS)
            and all(np.isfinite(x).all() for k,x in z.items() if k!='names'),'Complete node ledger')
    floor,cash = z['floor'],z['settlement']
    np.testing.assert_array_equal(raw[:,names.index('settlement')],cash)
    flags = scores(raw,floor,cash)
    np.testing.assert_array_equal(flags,z['flags'])
    index = np.abs(raw).argmax()
    return dict(n=n,failed=int(flags.sum()),peak=float(abs(raw.flat[index])),binding=names[index%count],
                floor=float(floor.min()),cash=float(cash.max()),hits=int((z['dual']>1.e-12).sum()),
                mean={k:float(sum(map(float,z[k]))/n) for k in FIELDS})


def physical(z):
    x = z['state']
    due = .75*z['c']+.25*x[:,5]
    early = .25*due/.99
    toll = .5*(.75*x[:,19]+early)
    near(z['q'],z['q_sc']+z['q_mica']+z['q_salt'])
    near(z['q']+.99*x[:,18],z['ds']+.75*x[:,19]+z['physical'])
    near(z['physical'],z['inv']+early)
    near(z['earmarked'],.5*early)
    near(z['client'],.5*early)
    near(z['toll_sc'],.6*toll)
    near(z['own_sc'],z['q_sc']-.6*toll)
    near(z['use']*SHARES[0]*Q,z['own_sc'])
    near(z['before'],x[:,25])
    near(z['reserve'],x[:,25]+z['arrivals']-z['use'])
    near(z['capacity'],x[:,6]+.45*x[:,9]+.80*x[:,10])
    near(z['basis'],z['forward']-z['spot'])
    near(z['premium'],z['forecast']-z['forward'])
    require((z['dual']>=0.).all() and (z['reserve']>-1.).all(),'Physical reserve and scarcity')
    return toll


def decision(z,nxt,v,event,toll):
    """Decode saved controls. Derive ore use, price gaps and funding from quantities."""
    gain,cap = event
    x = z['state']
    n = len(x)
    y = nxt['state'].reshape(n,16,27)
    impulse = x[:,0]-x[:,23]
    known = .8*x[:,0]+2.*impulse+x[:,24]
    prediction = np.column_stack((known,x[:,1:4]*[.75,.70,.8]))
    near(y[:,:,:4],prediction[:,None,:]+EPS)
    np.testing.assert_array_equal(y[:,:,4:],np.repeat(y[:,:1,4:],16,axis=1))
    near(z['forecast'],nxt['spot'].reshape(n,16).mean(1))
    for k,i,level in [('q',0,Q),('j',1,J),('c',2,C),('spot',4,P),('forward',5,P),
                      ('planned',16,Q),('a_sc',19,A)]:
        near(z[k],level*(1.+v[:,i]))
    near(z['inv'],I+(I+.218207186911)*v[:,17])
    hours = (1.+v[:,19:22])*A
    capacity = hours*SHARES*[1.+gain,1.,1.]
    own = np.column_stack([z['q_'+k] for k in ('sc','mica','salt')])-toll[:,None]*MIX
    rates = own/capacity
    pressure = P*np.log1p(v[:,22:24])
    # Equal adjusted marginal costs. Common material shocks drop out.
    near(pressure,6.4*(Q/A)**7*(rates[:,2:]-rates[:,:2]))
    require((rates>0.).all() and (rates<.875).all(),'Own throughput bounds')
    buy = 1.+pressure/P
    if cap:
        buy[:,0] = np.minimum(cap,buy[:,0])
        near((cap-z['arrivals'])*z['dual'],np.zeros(n))
    near(z['arrivals'],buy[:,0])
    near(z['dual'],pressure[:,0]-P*(buy[:,0]-1.))
    end = x[:,25:]+buy-own[:,:2]/(Q*SHARES[:2])
    near(z['raw_cost'],.5*P*Q*(((buy-1.)**2+end**2)@SHARES[:2]))
    near(y[:,0,25:],end)
    inherited = np.column_stack((z['q'],z['c'],.97*(x[:,6]+x[:,10]),x[:,8],z['j'],x[:,7],
                                 .97*x[:,9],v[:,24:]+HEDGE,z['forward'],z['planned'],z['inv'],
                                 .75*z['c']+.25*x[:,5],hours,known,impulse))
    near(y[:,0,[*range(4,11),*range(14,25)]],inherited)
    return pressure,end


def check_tree(data,now,late,sign,name):
    start = data[0]['state']
    near(start[:,:4],EPS[sign:sign+2])
    near(start[:,4:],np.tile(ANCHOR,(2,1)))
    require(now.shape==(1,26) and late.shape==(8,26),'One vector per noncollateral state')
    controls = [np.tile(now,(2,1)),np.tile(np.repeat(late,2,axis=0),(2,1))]
    ore = []
    for t,z in enumerate(data):
        toll = physical(z)
        if t<2:
            ore.append(decision(z,data[t+1],controls[t],CAL[name][t],toll))
    # The two solved layers supply all controls needed to rebuild t=0 FOCs.
    a,b = controls
    w = .99*((1.+a[:,8,None])/(1.+b[:,8].reshape(2,16)))**2
    r,child = data[:2]
    near(w.mean(1),.99*(1.+a[:,6]))
    near((w*(child['spot'].reshape(2,16)-r['forward'][:,None])).mean(1),np.zeros(2))
    def residual(k):
        return r['raw'][:,r['names'].tolist().index(k)]
    near(residual('plan_foc'),(w*(r['planned'][:,None]-child['q'].reshape(2,16))).mean(1))
    today = ore[0][0]+P*ore[0][1]
    future = (w[:,:,None]*ore[1][0].reshape(2,16,2)).mean(1)
    near(today-future,np.column_stack([residual('reserve_euler_'+k) for k in ('sc','mica')]))


def local(source,root):
    v = public(read(report.OUT))
    solve_sha = fingerprints(report.se.FILES)
    replay_sha = fingerprints(report.replay.FILES)
    levels,stats = {},{(k,t):[] for k in CAL for t in range(3)}
    for sign,sha in zip(SIGNS,v['hashes'],strict=True):
        src,folder = source/str(sign),root/str(sign)
        sr,ar = read(src/'solve.json'),read(folder/'audit.json')
        meta = sr['meta']
        require(sha==digest(folder/'audit.json') and ar['meta']['solution']==digest(src/'solve.json')
                and meta==ar['meta']['input'] and sign==meta['sign'] and meta['plan']==v['plan']['event']
                and all(meta[k]==u for k,u in v['tail'].items())
                and meta['sha256_lf']==solve_sha and ar['meta']['sha256_lf']==replay_sha
                and list(ar['cases'])==list(sr['records'])==list(CAL),'Pair provenance')
        for name,entry in ar['cases'].items():
            file,path = (d/(name+'.npz') for d in (src,folder))
            tag = read(file.with_suffix('.json'))
            require(digest(file.with_suffix('.json'))==sr['records'][name] and tag['tag']==name
                    and tag['meta']==meta and tag['sha']==digest(file) and entry['sha']==digest(path)
                    and read(path.with_suffix('.json'))==dict(meta=ar['meta'],case=name,**entry)
                    and len(entry['result'])==3,'Frozen controls and audit files')
            with np.load(file,allow_pickle=False) as controls,np.load(path,allow_pickle=False) as z:
                data = [{k[3:]:z[k] for k in z.files if k.startswith(f't{t}_')} for t in range(3)]
                check_tree(data,controls['now'],controls['next_month'],sign,name)
            for t,(d,s) in enumerate(zip(data,entry['result'],strict=True)):
                obs = node(d,t,(CAL[name]+[ZERO])[t][1])
                require(set(s['mean'])==set(FIELDS) and all(obs[k]==s[k] for k in obs if k!='mean'),
                        'Peak, binding, hits and failures')
                near([obs['mean'][k] for k in FIELDS],[s['mean'][k] for k in FIELDS],1.e-14)
                stats[name,t].append(obs)
                levels[name,t,sign] = obs['mean']
    for (name,t),block in stats.items():
        worst = max(block,key=lambda x:x['peak'])
        summary = {k:sum(s[k] for s in block) for k in ('n','failed','hits')}
        summary.update(peak=worst['peak'],binding=worst['binding'],floor=min(s['floor'] for s in block),
                       cash=max(s['cash'] for s in block))
        require(v['audit'][name][t]==summary,'All pair groups, no filtered nodes')
    for name,series in v['changes'].items():
        for t,d in enumerate(series):
            x,y = [np.array([[levels[k,t,i][f] for f in FIELDS] for i in SIGNS])
                   for k in name.split('-')]
            delta = x-y
            idx = [i for i,k in enumerate(FIELDS) if k not in DIFF]
            require((y[:,idx]>0.).all(),'Positive percentage denominators')
            pooled = delta.mean(axis=0)
            pooled[idx] *= 100./y[:,idx].mean(axis=0)
            delta[:,idx] *= 100./y[:,idx]
            near(np.column_stack([pooled,delta.min(0),delta.max(0)]),[d[k] for k in FIELDS],1.e-10)
    # The two required inputs suffice. Check the published table too when present.
    table = root.parent/'投运汇总A'/'levels.csv'
    if table.is_file():
        seen = set()
        for r in rows(table,v['local_sha256']['levels.csv']):
            key = r['case'],int(r['month']),int(r['sign'])
            require(key not in seen and key in levels,'Unique case/date/pair')
            seen.add(key)
            s = stats[key[:2]][SIGNS.index(key[2])]
            require(all(int(r[k])==s[k] for k in ('failed','hits')),'CSV flags')
            near([float(r[k]) for k in FIELDS],[levels[key][k] for k in FIELDS],1.e-14)
        require(seen==set(levels),'Full CSV')
    print('Verified',len(levels),'case/date/pair means,',sum(s['n'] for b in stats.values() for s in b),
          'nodes,',len(PAIRS)*3*len(FIELDS),'contrasts. CSV checked:',table.is_file())


class EntryRead(unittest.TestCase):
    def test_portable(self):
        public(read(report.OUT))

    def test_mixed_directions(self):
        v = read(report.OUT)
        m,lo,hi = v['changes']['joint-base'][1]['own_sc']
        self.assertTrue(lo<m<0.<hi)

    def test_reject_inconsistent_record(self):
        original = read(report.OUT)
        for key in ('hits','mean','signature','bounds'):
            x = deepcopy(original)
            if key=='hits':
                x['audit']['later_cap'][1]['hits'] -= 1
            elif key=='mean':
                x['changes']['joint-base'][1]['own_sc'][0] += 1.e-6
            elif key=='signature':
                x['tail']['correction'] = x['tail']['sample']
            else:
                x['changes']['pulse-base'][0]['q'][2] = -10.
            with self.assertRaises(ValueError):
                public(x)

    def test_flags_and_pooled_denominators(self):
        peak = np.array([1.e-8,1.01e-8,0.,0.])
        margin = np.array([1.,1.,0.,1.])
        cash = np.array([1.e-12,0.,0.,1.01e-12])
        np.testing.assert_array_equal(report.replay.approved(peak,margin,cash),
                                      ~scores(peak[:,None],margin,cash))
        x,y = np.array([2.,4.]),np.array([1.,4.])
        near(report.contrast(x,y,'q'),[20.,0.,100.])
        near(report.contrast(x,y,'basis'),[.5,0.,1.])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
