"""Leave the same price changes out of each empirical calendar and simulated history."""
from pathlib import Path
import argparse

import numpy as np

from . import main_candidate as m
from .record import (VERIFY, check_hashes, fingerprints, finish, months, private_directory, read,
                     require, write_json)

OUT = VERIFY/'lc_evidence_candidate_omission_20261223.json'
FILES = [*m.FILES,m.OUT,Path(__file__).resolve()]
PLAN = dict(start='2024-06',slots=10,cases=m.pc.RULES,paths=m.pc.N,
            fields=['pq','pr','pq_pr','reverse','carry_common','carry_alt','bf','all3','other3'],
            tolerance=m.pc.PLAN['tolerance'],
            scope='Omit matched changes, never re-fit or redifference across gaps. '
                  'Selection sensitivity, not independent forecasts.')


def correlation(a,b):
    u = a-a.mean(-1,keepdims=True)
    v = b-b.mean(-1,keepdims=True)
    return (u*v).sum(-1)/np.linalg.norm(u,axis=-1)/np.linalg.norm(v,axis=-1)


def run(base, out):
    private_directory(out)
    study = m.validate(read(m.OUT))
    br = m.pc.qa.bridge
    p,b,phys = br.load(base,base/'排产时点_20261220/库存口径/正式',br.tp.validate(read(br.tp.OUT)))
    p = np.diff(p[5:22],axis=0).T
    data = []
    directory=base/'夜间推进_20261223/双窗实物B'
    for k in m.pc.RULES:
        info,z=m.pc.wr.repack(directory/k,k,m.fw.inputs()[k][0])
        require(info['valid'] and info['rows']==read(m.pc.wr.OUT)['cases'][k]['rows'],'Panel')
        def levels(key):
            return np.log(z[:,52:69,m.pc.wr.fo.pc.KEYS.index(key)])
        spot = levels('spot')
        data.append([np.diff(spot),np.diff(levels('q')),np.diff(levels('q_mica')-levels('q_sc')),
                     (levels('forward')-spot)[:,1:]])
    def metrics(p,q,r,b,keep):
        return np.stack([correlation(p[:,keep],q[...,keep]),correlation(p[:,keep],r[...,keep]),
                         correlation(p[:,keep+1],b[:,keep])],axis=-1)
    summary = {}
    detailed = []
    for label,n in [('short',11),('extended',15)]:
        dates = months(PLAN['start'],'2025-04' if n==11 else '2025-08')
        summary[label]={}
        eps = PLAN['tolerance']
        for count in (0,1,2):
            scores = []
            for j in range(n-count+1 if count else 1):
                ix = np.delete(np.arange(n),np.arange(j,j+count))
                ref = metrics(p,phys[0],phys[1],b[5:20].T,ix)
                a,x,c,y = [abs(metrics(*panel,ix)[:,None,:]-ref) for panel in data]
                pq,pr,fp=(x-y < -eps).transpose(2,0,1)
                q2,r2,f2=(y-x < -eps).transpose(2,0,1)
                report = np.stack([v.sum(0) for v in [pq,pr,pq&pr,q2&r2,x[:,:,2]-a[:,:,2]<-eps,
                                    y[:,:,2]-c[:,:,2]<-eps,fp,pq&pr&fp,q2&r2&f2]],axis=-1)
                if not count:
                    init=study['calendar'][label]
                    np.testing.assert_array_equal(report[:,2],init['better_pq_and_pr'])
                    np.testing.assert_array_equal(report[:,3],init['worse_pq_and_pr'])
                    np.testing.assert_array_equal(report[:,4],init['common_carry'][1])
                    np.testing.assert_array_equal(report[:,5],init['separate_carry'][1])
                for slot,row in enumerate(report):
                    detailed.append(dict(window=label,count=count,start=j,slot=slot+1,
                        **dict(zip(PLAN['fields'],row.tolist(),strict=True))))
                scores.append(report)
            s=np.vstack(scores)
            ans=dict(n=len(s),minimum=s.min(0).tolist(),median=np.median(s,axis=0).tolist(),maximum=s.max(0).tolist(),
                     majority=(s>128).sum(0).tolist(),joint_vs_reverse=int((s[:,2]>s[:,3]).sum()))
            if count:
                ans['exceptions']={dates[i]:int((g[:,2]<=128).sum()) for i,g in enumerate(scores)
                                   if np.min(g[:,2])<=128}
                ans['last_removed']=[scores[-1].min(0).tolist(),scores[-1].max(0).tolist()]
            summary[label][str(count)]=ans
            print(label,count,ans,flush=True)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),report=summary,rows=len(detailed))
    return finish(out,validate(v),{'windows.csv':detailed})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['rows']==520,'Grid')
    prior = read(m.OUT)
    check_hashes(prior,m.FILES)
    for w,n in [('short',11),('extended',15)]:
        for count in range(3):
            a = v['report'][w][str(count)]
            size = (n-count+1 if count else 1)*10
            lo,mid,hi,majority = (np.array(a[k]) for k in ('minimum','median','maximum','majority'))
            require(a['n']==size and lo.shape==mid.shape==hi.shape==majority.shape==(9,) and
                    np.all((lo>=0)&(lo<=mid)&(mid<=hi)&(hi<=256)&(majority>=0)&(majority<=size))
                    and 0<=a['joint_vs_reverse']<=size,'Ranges')
            for j in (0,1,2,6):
                require(majority[7]<=majority[j],'Three conditions')
            require(majority[2]<=min(majority[0],majority[1]),'Joint')
            if count:
                ex = a['exceptions']
                allowed = months(PLAN['start'],'2025-04' if n==11 else '2025-08')[:n+1-count]
                small,big = np.array(a['last_removed'])
                require(set(ex)<=set(allowed) and all(0<x<=10 for x in ex.values())
                        and sum(ex.values())==size-majority[2] and
                        np.all((lo<=small)&(small<=big)&(big<=hi)),'Omission summary')
            else:
                keep = prior['calendar'][w]['better_pq_and_pr']
                require(min(keep)==lo[2] and max(keep)==hi[2] and
                        int(sum(k>128 for k in keep))==majority[2],'Intact sample')
    return v


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('--base',type=Path,required=True)
    cmd.add_argument('--out',type=Path,required=True)
    cmd.add_argument('--publish',action='store_true')
    a=cmd.parse_args()
    result=run(a.base,a.out)
    if a.publish:
        write_json(OUT,result)
