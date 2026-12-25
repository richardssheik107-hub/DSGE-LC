"""#432. Cross-announcement and within-announcement price/quantity variation."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_joint_news_report as upstream
from .record import (ROOT, VERIFY, require, read, check_hashes, fingerprints,
                     private_directory, finish, write_json)

DOC = ROOT/'references/lc_evidence_live_factor_mix_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
a = upstream.a
FILES = [*upstream.FILES,a.OUT,DOC,Path(__file__).resolve()]
FACTORS = [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
ORDER = np.array(list(product([-1.,1.],repeat=4)))
PAIRS = [(a.fields.index(u),a.fields.index(v)) for u,v in P['pairs']]


def close(u,v):
    np.testing.assert_allclose(u,v,rtol=1.e-10,atol=2.e-12)


def support(study,k,version):
    t,v,*_ = a.src.build(study,k,version)
    states,_ = a.children(t,v)
    np.testing.assert_array_equal(t.m.eps,ORDER)
    close(t.m.prob,np.full(16,1/16))
    sizes = np.r_[t.m.primitive[0]*t.m.now,t.m.p.shock_scales[1:3]]
    require(sizes.shape==(3,) and np.all(sizes>0.),'Three physical innovations')
    close(states[:,:3]-states[:,:3].mean(0),sizes*ORDER[:,:3])
    return t.origin


def transform(z):
    """Replicate all conditional changes by orthogonal two-point contrasts."""
    require(z.ndim==3 and z.shape[1:]==(8,4) and np.isfinite(z).all(),'Full cells only')
    signs = ORDER[1::2,:3]
    u = np.column_stack([np.prod(signs[:,f],axis=1) for f in FACTORS])
    close(u.T@u,8.*np.eye(7))
    means = z.mean(1)
    effect = np.einsum('tsj,sr->trj',z,u)/8.
    close(means[:,None,:]+np.einsum('trj,sr->tsj',effect,u),z)
    for k in range(3):
        close(2.*effect[:,k],z[:,signs[:,k]>0].mean(1)-z[:,signs[:,k]<0].mean(1))
    return means,effect


def center(z):
    return z-z.mean(0)


def moments(y,z,g):
    require(y.shape==(len(g),4) and len(z)==len(y) and len(y)>=4,'Aligned dates')
    mu,e = transform(z)
    obs,avg,flat = center(y),center(mu),center(z.reshape(-1,4))
    x = center(g).reshape(-1)
    norm = np.mean(x**2)
    scale_o,scale_m = [u.std(0) for u in [obs,flat]]
    require(norm>0. and min(scale_o.min(),scale_m.min())>0.,'Nonconstant scales')
    co = obs.T@obs/len(y)
    cm = flat.T@flat/len(flat)
    between = avg.T@avg/len(y)
    within = np.einsum('tri,trj->rij',e,e)/len(y)
    close(cm,between+within.sum(0))
    close(np.diag(co),scale_o**2)
    close(np.diag(cm),scale_m**2)

    def project(sample,driver,cov):
        slope = driver@sample/(driver@driver)
        residual = sample-driver[:,None]*slope
        aligned = np.outer(slope,slope)*norm
        err = residual.T@residual/len(sample)
        close(aligned+err,cov)
        close(driver@residual/len(sample),np.zeros(4))
        parts = np.array([driver@sample[:,0],(sample[:,1]-driver)@sample[:,0]])/len(sample)
        close(parts.sum(),cov[0,1])
        return aligned,err,parts

    o,r,p = project(obs,x,co)
    m,s,b = project(flat,np.repeat(x,8),cm)
    out = []
    for i,j in PAIRS:
        so,sm = scale_o[i]*scale_o[j],scale_m[i]*scale_m[j]
        detail = np.r_[between[i,j],within[:,i,j]]
        record = dict(actual=float(co[i,j]/so),model=float(cm[i,j]/sm),
                model_scaled=float(cm[i,j]/so),actual_projection=[float(o[i,j]/so),float(r[i,j]/so)],
                model_projection=[float(m[i,j]/so),float(s[i,j]/so)],
                contribution=(detail/sm).tolist(),scaled=(detail/so).tolist())
        if (i,j)==(0,1):
            record.update(actual_split=(p/so).tolist(),model_split=(b/so).tolist())
        out.append(record)
    return dict(sd_ratio=(scale_m/scale_o).tolist(),pairs=out)


def fit(y,z,g):
    if not np.isfinite(z).all():
        return None
    result = moments(y,z,g)
    sample = []
    for i in range(len(y)):
        take = np.arange(len(y))!=i
        sample.append(moments(y[take],z[take],g[take]))
    for j,pair in enumerate(result['pairs']):
        series = [r['pairs'][j] for r in sample]
        pair['deletion'] = {field:[min(t[field] for t in series),max(t[field] for t in series)]
                            for field in ['actual','model','model_scaled']}
        for name in ['scaled','actual_projection','model_projection','actual_split','model_split']:
            if name in pair:
                w = np.asarray([t[name] for t in series])
                pair['deletion'][name] = [w.min(0).tolist(),w.max(0).tolist()]
    return result

def run(study,version):
    original = upstream.validate(read(a.OUT))
    g,market,windows,_,adapt,_ = a.h.inputs(study,version)
    folder = study/'实据校核_20261225'/('排产需求复核'+version)
    dates = np.asarray(upstream.DATES)
    groups,table = [],[]
    for k in P['cases']:
        source = support(study,k,version)
        for arm in P['arms']:
            c = next(q for q in original['cases'] if (q['index'],q['arm'])==(k,arm))
            z,r = upstream.load_panel(folder,k,arm,g,adapt)
            require(source==r['origin'] and r['stats']==c['stats'],'Same anchor and cells')
            group = dict(index=k,arm=arm,panels={})
            for label in P['windows']:
                use = windows[label]
                section = c['panels'][label]
                missing = ~np.isfinite(z[use]).all((1,2))
                ok = int(missing.sum())==0
                require(int(missing.sum())==section['failure'] and
                        int(use.sum())==section['n'],'Upstream calendar')
                for date,failed in zip(dates[use],missing,strict=True):
                    table.append(dict(index=k,arm=arm,window=label,month=date,failed=int(failed),
                                      admitted=int(ok),input_digest=r['local_sha256']['siblings.csv']))
                values = []
                for q,quote in enumerate(upstream.QUOTES):
                    y = market[quote][use]
                    data = fit(y,z[use],g[use])
                    require((data is not None)==ok,'No window censoring')
                    if ok:
                        mu,e = transform(z[use])
                        close(2.*e[:,0].mean(0),section['scores'][q]['signs']['mean'])
                        close(np.linalg.norm(y-mu,axis=0)/np.linalg.norm(y,axis=0),
                              section['scores'][q]['estimates']['equal']['relative'])
                        values.append(data)
                group['panels'][label] = values
            groups.append(group)
    return dict(sha256_lf=fingerprints(FILES),sources=['dates',*P['terms']],cases=groups),table


def validate(r):
    check_hashes(r,FILES)
    s = upstream.validate(read(a.OUT))
    require(r['sources']==['dates',*P['terms']] and P['windows']==upstream.WINDOWS
            and len(P['terms'])==7,'Decomposition')
    for c,u in zip(r['cases'],s['cases'],strict=True):
        require((c['index'],c['arm'])==(u['index'],u['arm']) and list(c['panels'])==P['windows'],
                'Same choices')
        for name,panels in c['panels'].items():
            require(len(panels)==len(u['panels'][name]['scores']),'Same failures')
            for data in panels:
                require(len(data['sd_ratio'])==4 and min(data['sd_ratio'])>0.,'Relative scales')
                for (i,j),v in zip(PAIRS,data['pairs'],strict=True):
                    scale = data['sd_ratio'][i]*data['sd_ratio'][j]
                    require(max(abs(v['actual']),abs(v['model']))<=1+1e-10 and
                            len(v['scaled'])==8,'Identities')
                    close(sum(v['actual_projection']),v['actual'])
                    close(sum(v['model_projection']),v['model_scaled'])
                    close(sum(v['contribution']),v['model'])
                    close(np.array(v['contribution'])*scale,v['scaled'])
                    close(sum(v['scaled']),v['model_scaled'])
                    if (i,j)==(0,1):
                        close(sum(v['actual_split']),v['actual'])
                        close(sum(v['model_split']),v['model_scaled'])
                    for a0,b0 in v['deletion'].values():
                        require((np.asarray(a0)<=np.asarray(b0)).all(),'Delete-one ranges')
    return r


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private date ledger')
    result,ledger = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,{'admission.csv':ledger})
    if args.public:
        write_json(OUT,result)
