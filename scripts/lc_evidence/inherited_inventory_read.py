"""Reconstruct endowment experiments from archived 16 by 16 decisions; keep path flags."""
import argparse
from pathlib import Path

import numpy as np

from . import inherited_inventory as ii
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

br,pb = ii.br,ii.pb
OUT = VERIFY/'lc_evidence_inherited_inventory_read_20261225.json'
FILES = [*ii.FILES,Path(__file__).resolve()]
EPS = ii.TOL['classification']
COLS = ii.FIELDS+['release','pass_through']


def slopes(y,q,h):
    # Slope = (high-low)/(2*h*anchor output) for each sign. No log or contemporaneous rescaling.
    x = (y[1]-y[0])/(2.*h*q)
    source = .99-x[...,ii.FIELDS.index('physical')]
    dest = x[...,ii.FIELDS.index('ds')]-x[...,ii.FIELDS.index('q')]
    np.testing.assert_allclose(source,dest,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(x[...,ii.FIELDS.index('basis')],x[...,1]-x[...,0],atol=1.e-10,rtol=0.)
    return np.concatenate([x,source[...,None],dest[...,None]],axis=-1)


def rhs(a):
    ix = np.array([ii.FIELDS.index(k) for k in ('q','planned','expectation')])
    return a[...,ix]


def summarize(d,flags):
    flat = d.reshape(-1,len(COLS))
    parents = d.mean(1)
    require(np.isfinite(flat).all() and flags.shape==d.shape[:2],'Finite pairs')
    down,up = flat< -EPS,flat>EPS
    return dict(n=len(flat),flags=int(flags.sum()),average=flat.mean(0).tolist(),
                minimum=flat.min(0).tolist(),maximum=flat.max(0).tolist(),
                parent_min=parents.min(0).tolist(),parent_max=parents.max(0).tolist(),
                decreases=down.sum(0).tolist(),increases=up.sum(0).tolist(),
                triple_down=int((rhs(flat)< -EPS).all(1).sum()))


def compare(a,b):
    u,v = [t.reshape(-1,len(COLS)) for t in (a,b)]
    sign = lambda x:(x>EPS).astype(int)-(x< -EPS).astype(int)
    return dict(max_abs=np.max(abs(u-v),axis=0).tolist(),delta=(v-u).mean(0).tolist(),
                unequal=(sign(u)!=sign(v)).sum(0).tolist())


def group(source,folder,r):
    s,l = r['s'],r['label']
    here = pb.folder(folder,s,l)
    rec = read(here/'audit.json')
    check_hashes(rec,ii.FILES)
    require((rec['s'],rec['label'])==(s,l) and rec['plan']==ii.PLAN and
            rec['fields']==ii.FIELDS and rec['arms']==[list(a) for a in ii.ARMS] and
            list(rec['dates'])==list(map(str,pb.dates())),'Experimental design')
    q,p = rec['q'],rec['p']
    results,marks,failures = [],[],[]
    numerics = []
    for t in pb.dates():
        saved = rec['dates'][str(t)]
        origin = pb.folder(source,s,l)/f't{t}.npz'
        path = here/f't{t}.npz'
        require(digest(origin)==r['audit']['dates'][str(t)]['file'] and digest(path)==saved['file'],
                'Archive changed')
        with np.load(origin,allow_pickle=False) as prev,np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['columns'],prev['columns'])
            states = np.stack([ii.move(prev['state'],q,p,*arm) for arm in ii.ARMS])
            np.testing.assert_array_equal(z['state'],states)
            peak,slack,cash = z['peak'],z['floor'],z['settlement']
            raw_block = z['raw']
            np.testing.assert_array_equal(abs(raw_block).max(-1),peak)
            flags = ii.flags(z)
            numerics.append(np.stack([flags,peak,slack,cash],axis=-1))
            require(peak.shape==(8,16,16) and saved['peak']==peak.max() and
                    saved['floor']==slack.min() and saved['cash']==cash.max() and
                    saved['bad']==flags.sum(),'Numerical log')
            for a,i,j in np.argwhere(flags):
                raw = raw_block[a,i,j]
                failures.append(dict(s=s,label=l,t=t,arm=int(a),path=int(i),branch=int(j),
                                     peak=float(peak[a,i,j]),floor=float(slack[a,i,j]),
                                     cash=float(cash[a,i,j]),binding=str(z['columns'][abs(raw).argmax()])))
            values = np.stack([z[k] for k in ii.FIELDS],axis=-1)
            marks.append(flags|ii.flags(prev)[None])
            results.append(values)
    data = np.concatenate(results,axis=1)
    bad = np.concatenate(marks,axis=1)
    curves,summary,rows = [],[],[]
    for j,(h,funded,sign) in enumerate(ii.ARMS[::2]):
        require(sign==-1,'Order')
        d = slopes(data[2*j:2*j+2],q,h)
        flag = bad[2*j:2*j+2].any(0)
        summary.append(dict(size=h,funded=funded,stats=summarize(d,flag)))
        curves.append(d)
        for i,block in enumerate(d):
            k,path = divmod(i,16)
            for b,x in enumerate(block):
                rows.append(dict(s=s,label=l,size=h,funded=funded,t=pb.dates()[k],path=path,
                                 branch=b,flagged=bool(flag[i,b]),**dict(zip(COLS,x.tolist(),strict=True))))
    sensitivity = dict(size=[compare(curves[i],curves[i+2]) for i in (0,1)],
                       finance=[compare(curves[i],curves[i+1]) for i in (0,2)])
    check = np.concatenate(numerics,axis=1).reshape(8,-1,4)
    by_arm = dict(failed=check[:,:,0].sum(1).astype(int).tolist(),
                  peak=check[:,:,1].max(1).tolist(),floor=check[:,:,2].min(1).tolist(),
                  cash=check[:,:,3].max(1).tolist())
    report = dict(s=s,label=l,audit=rec,by_arm=by_arm,baseline_flags=r['failures'],failed=len(failures),
                  summaries=summary,sensitivity=sensitivity)
    return report,rows,failures


def validate(v):
    check_hashes(v,FILES)
    ref = br.validate(read(br.OUT))
    require(v['plan']==ii.PLAN and v['columns']==COLS and len(v['cases'])==6,'Coverage')
    for a,b in zip(v['cases'],ref['groups'],strict=True):
        u = a['audit']
        check_hashes(u,ii.FILES)
        require((a['s'],a['label'],a['baseline_flags'])==(b['s'],b['label'],b['failures']) and
                a['failed']==sum(x['bad'] for x in u['dates'].values()) and
                list(u['dates'])==list(map(str,pb.dates())),'Matched case')
        det = a['by_arm']
        require(sum(det['failed'])==a['failed'] and len(det['failed'])==8,'Every arm')
        for j,n in enumerate(det['failed']):
            ok = det['peak'][j]<=1.e-8 and det['cash'][j]<=1.e-12 and det['floor'][j]>0.
            require(0<=n<=2560 and (n==0)==ok,'Arm errors')
        for r,(h,f,_) in zip(a['summaries'],ii.ARMS[::2],strict=True):
            x = r['stats']
            require((r['size'],r['funded'],x['n'])==(h,f,2560) and 0<=x['flags']<=2560 and
                    len(x['average'])==len(COLS),'Matched arm')
            for d,e,l,m,n in zip(x['decreases'],x['increases'],x['minimum'],x['average'],
                                 x['maximum'],strict=True):
                require(0<=d<=2560-e<=2560 and l-1.e-10<=m<=n+1.e-10,'Response ranges')
    return v


def run(source,folder,out):
    private_directory(out)
    base = br.validate(read(br.OUT))
    cases,rows,issues = [],[],[]
    for r in base['groups']:
        z,table,bad = group(source,folder,r)
        cases.append(z)
        rows += table
        issues += bad
        print(z['s'],z['label'],z['failed'],rhs(np.array(z['summaries'][0]['stats']['average'])))
    data = {'slopes.csv':rows}
    if issues:
        data['issues.csv'] = issues
    v = validate(dict(plan=ii.PLAN,sha256_lf=fingerprints(FILES),cases=cases,columns=COLS))
    return finish(out,v,data)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('source','folder','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    a = parser.parse_args()
    v = run(a.source,a.folder,a.out)
    if a.publish:
        write_json(OUT,v)
