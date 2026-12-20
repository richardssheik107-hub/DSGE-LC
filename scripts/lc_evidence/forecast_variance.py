"""Check forecast and error dispersion on common calendars and in finite samples."""
import argparse
from pathlib import Path

import numpy as np

from . import information_blocks as ib, announcement_gap as gap
from .record import (VERIFY,require,read,rows,fingerprints,check_hashes,digest,close,
                     write_json,finish,private_directory)

pr,sc = ib.pr,ib.sc
FILES = list(dict.fromkeys([*ib.FILES,ib.OUT,*gap.FILES,gap.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_forecast_variance_20261220.json'
PLAN = dict(variants=['book','headline','physical'],alternatives=['all','omit','issued'],
            simulate=['book_all','headline_all','physical_all','book_omit','physical_omit','book_issued'],
            paths=32768,seed=pr.prev.PLAN['seed'],
            note='Same sign tapes. Retain all common dates. No remapping of shock dates across omitted rows. '
                 'Reported intervals include printed widths only and exclude sampling error.')


def rule(y,f):
    y,f = gap.center(y),gap.center(f)
    require(y@y>0,'Variation')
    return float(2*(f@(f-y))/(y@y))


def bound(y,f,yl,yh,fl,fh):
    """Uniform lower bound. Minimizing the numerator over plans involves a common offset."""
    require(np.all(yl<=y) and np.all(y<=yh) and np.all(fl<=f) and np.all(f<=fh),'Widths')
    v = f.copy()
    for _ in range(200):
        a = np.clip(.5*y+(v-.5*y).mean(),fl,fh)
        if np.max(abs(a-v))<1.e-14:
            break
        v = a
    cy,cv = gap.center(y),gap.center(v)
    den = cy@cy
    d = np.linalg.norm(np.maximum(abs(y-yl),abs(y-yh)))
    # Quadratic remainder for dy,df is 2||C(df-dy/2)||^2 - ||Cdy||^2/2.
    def worst(grad,lo,hi):
        return np.minimum(grad*lo,grad*hi).sum()
    low = 2*(cv@(cv-cy))+worst(4*cv-2*cy,fl-v,fh-v)+worst(-2*cv,yl-y,yh-y)-.5*d*d
    require(den**.5>d,'Nondegenerate range')
    lower = float(low/(den**.5+(d if low>0 else -d))**2)
    witness = rule(y,v)
    require(lower<=min(witness,rule(y,f))+1.e-10,'Interval')
    return lower,witness


def markets(base,panel):
    table = dict(gap.source(base,panel))
    first = table['book']
    actual = gap.unit.pi.empirical
    p = base/'合同与生产_20261220/排产分解/正式核验/monthly.csv'
    history = rows(p,read(actual.OUT)['local_sha256'][p.name])[:28]
    issue = {r['month'] for r in history if r['issue'][:7]==r['month']}
    index = {r[0]:i for i,r in enumerate(first)}
    out = {}
    for version in PLAN['variants']:
        for label in PLAN['alternatives']:
            values = [r for r in table[version] if not (
                label=='omit' and r[0] in gap.PLAN['skip']['both'] or label=='issued' and r[0] not in issue)]
            use = np.array([index[r[0]] for r in values])
            l,y,f,yl,yh,fl,fh = np.array([r[1:] for r in values]).T
            low,high = bound(y,f,yl,yh,fl,fh)
            p,q,F = map(gap.center,[l,y,f])
            leave = [rule(np.delete(y,i),np.delete(f,i)) for i in range(len(y))]
            z = dict(n=len(y),point=rule(y,f),lower=low,upper_min=high,leave=[min(leave),max(leave)],
                     D=float(p@(q-F)/(q@q)),sd_ratio=float(np.linalg.norm(F)/np.linalg.norm(q)),
                     miss_ratio=float(np.linalg.norm(q-F)/np.linalg.norm(q)))
            close(z['point'],z['sd_ratio']**2+z['miss_ratio']**2-1)
            out[version+'_'+label] = use,z
    return out


def frequency(seq,eps,meta):
    keys = [(k,*meta[k]) for k in PLAN['simulate']]
    records = {k:np.zeros(4,dtype=int) for k in PLAN['simulate']}
    h = np.stack([seq[1],seq[2],seq[4]]).reshape(84,-1)
    for block in np.split(eps,len(eps)//2048):
        values = (block@h.T).reshape(-1,3,28)
        for key,use,z in keys:
            v = np.take(values,use,axis=2)
            v -= v.mean(axis=2,keepdims=True)
            data = v@v.transpose(0,2,1)
            b = data[:,1,1]
            require(min(b)>0,'Degenerate simulation')
            score = 2*(data[:,2,2]-data[:,2,1])/b
            price = (data[:,0,1]-data[:,0,2])/b
            hit = score>=z['point']
            near = score>=z['lower']
            high = price>=z['D']
            records[key] += [hit.sum(),near.sum(),high.sum(),(hit&high).sum()]
    return records


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['tape']==read(pr.OUT)['tape'] and
            v['n']==1152 and len(v['data'])==9 and v['paths']==PLAN['paths'],'Scope')
    for key,r in v['data'].items():
        z = r['observed']
        require(z['lower']<=z['upper_min']+1.e-10 and z['upper_min']<=z['point']+1.e-10,'Intervals')
        close(z['point'],z['sd_ratio']**2+z['miss_ratio']**2-1)
        if key in PLAN['simulate']:
            require(len(r['blocks'])==4,'All planning costs')
            for b in r['blocks']:
                for j in ['peak','middle','minimum']:
                    a,c,d,h = b[j]
                    require(0<=h<=min(a,d) and a<=c<=PLAN['paths'] and d<=PLAN['paths'],'Hits')
    close(v['data']['book_all']['observed']['point'],read(ib.OUT)['windows']['all']['target'])
    return v


def run(base,e,out):
    old = sc.sr.validate(read(sc.sr.OUT))['cases']
    newer = sc.validate(read(e/'排产准备/audit.json'))['cases']
    beta = sc.sr.Starts(old[0]['case']).p.beta
    meta = markets(base,e/'预告量核对/核验')
    private_directory(out)
    ref = pr.validate(read(pr.OUT))
    src = e/'样本窗口B/tape.npy'
    require(digest(src)==ref['tape'] and np.array_equal(pr.prev.tape(),np.load(src,allow_pickle=False)),
            'Same signs')
    signs = sc.sr.Starts(old[0]['case']).eps[pr.prev.tape()[:,:63],:3].reshape(PLAN['paths'],-1)
    storage = []
    peak = {k:[-np.inf,0] for k in meta}
    for i,r in enumerate(old+newer):
        f = e/'建设安排'/f'load{i:03}.npy' if i<288 else e/'排产准备'/f'group{i-288:03}.npy'
        require(digest(f)==r['pulse'],'Hash')
        seq = pr.extract(np.load(f,allow_pickle=False),r,beta)
        tests = frequency(seq,signs,meta)
        for key,(use,_) in meta.items():
            B,H,D,B0,D0 = ib.basis(seq,use,dict(p=1.,l=1.,cq=0.,cl=0.,cf=0.,clf=0.,vf=0.,vm=0.))
            sel = ib.mask(r['case']['known'],'separated')
            W = pr.joint.whiten(B*sel)
            bound_ = float(np.linalg.eigvalsh(W@(D*sel)@W)[-1])
            if bound_>peak[key][0]:
                peak[key] = [bound_,i]
            if key in tests:
                a,b,c,d = tests[key]
                storage.append(dict(id=i,key=key,point=a,lo=b,D=c,joint=d))
        if i%48==47:
            print(i+1,flush=True)
    summary = {}
    for key,(_,z) in meta.items():
        a = dict(observed=z,maximum=peak[key][0],index=peak[key][1])
        if key in PLAN['simulate']:
            counts = np.array([[t[j] for j in ['point','lo','D','joint']] for t in storage if t['key']==key])
            require(counts.shape==(1152,4),'Design rows')
            a['blocks'] = [dict(peak=b.max(0).tolist(),middle=np.median(b,0).tolist(),
                                  minimum=b.min(0).tolist()) for b in np.split(counts,4)]
        summary[key] = a
    v = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,n=1152,paths=len(signs),
                      data=summary,tape=digest(src)))
    return finish(out,v,{'events.csv':storage})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.e,a.out)
    if a.publish:
        write_json(OUT,v)
