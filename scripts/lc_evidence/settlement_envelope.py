"""Drop stock-level matching, constant coverage and maximum settlement horizon assumptions separately."""
import argparse
from pathlib import Path

import numpy as np

from . import settlement_bridge as sb
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,
                     require,write_json)

FILES = [*sb.FILES,sb.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_settlement_envelope_20261223.json'
PLAN = dict(horizon=69,dates=[53,69],modes=['survival','arbitrary','stale'],
            keys=['min_p','min_q','d_last','d_nearest','d_month'],
            note='Free nonnegative weights in log-linear space. A constant balance is allowed. '
                 'survival uses prefixes of any length, arbitrary all delivery cohorts, '
                 'stale additionally allows prior-month inventory reporting. '
                 'Monthly changing weights, selection and feedback are outside this envelope.')


def exposures(m,x):
    q,c,i = m.c0.q,m.c0.commitment,m.c0.inventory
    e = m.e*c/m.loss
    s = (i+e)/q
    tau = m.tau*c/q
    total = 1.-(1.-m.loss)*s
    def lag(x):
        return np.vstack([np.zeros_like(x[0]),x[:-1]])
    free = x[:,5]
    pre = (1-m.late)*x[:,6]+m.late*lag(x[:,6])
    delivered = x[:,1]+s*(m.loss*lag(x[:,2])-x[:,2])
    toll = x[:,8]
    merchant = (delivered-tau*toll)/(total-tau)
    close(abs(s*x[:,2]-i/q*free-e/q*pre).max(),0.,1.e-12)
    close(abs(toll-lag(pre)).max(),0.,1.e-12)
    return np.stack([free,pre,toll,merchant],axis=1)


def project(m,x):
    # A date-t kernel is zero before the initial state. Compute projections by
    # cross-correlation of the impulse sequences, independently of the first six columns.
    z = exposures(m,x)
    mass,V,p,q = sb.values(m,x)
    p,q = p/np.linalg.norm(p)/np.linalg.norm(q),q/np.dot(q,q)
    G = np.stack([p,q]).reshape(2,16,69,4)/np.sqrt(15)
    G -= G.mean(axis=1,keepdims=True)
    # For level responses Z, the projection at lag l is the inner product
    # with Z[t-j-l] - Z[t-j-l-1]. Compress the (t,j) array to its diagonals.
    panel = np.zeros((69,2,4))
    for k,t in enumerate(range(53,69)):
        panel[:t+1] += G[:,k,t::-1].transpose(1,0,2)
    dz = np.diff(z,axis=0,prepend=np.zeros_like(z[:1]))
    result = np.array([np.einsum('tij,tkj->ki',panel[l:],dz[:69-l]) for l in range(69)])
    old = np.vstack([result[0,:2],result[:6,2],result[:6,3]])
    close(abs(old-V@np.column_stack([p,q])/mass[:,None]).max(),0.,1.e-10)
    return result


def hulls(v):
    # Beyond 68 the new rows are zero. A longer prefix lies between zero and the last prefix.
    zero = np.zeros((1,2))
    avg = np.cumsum(v,axis=0)/(np.arange(69)+1)[:,None,None]
    return dict(survival=np.vstack([zero,v[0,:2],avg[:,2:].reshape(-1,2)]),
                arbitrary=np.vstack([zero,v[0,:2],v[:,2:].reshape(-1,2)]),
                stale=np.vstack([zero,v[:2,:2].reshape(-1,2),v[:,2:].reshape(-1,2)]))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['targets']==sb.targets() and
            list(v['cases'])==sb.mn.PLAN['names'],'Inputs')
    for name,data in v['cases'].items():
        require(len(data)==len(sb.mt.PLAN['spec']),'Count')
        for rec in data:
            prev = None
            for key in PLAN['modes']:
                a = np.array(rec[key])
                require(a.shape==(5,) and np.isfinite(a).all() and min(a[2:])>=0 and
                        max(a[:2])<=0 and (prev is None or max(a-prev)<1.e-9),'Nested')
                prev = a
    return v


def run(root,out):
    private_directory(out)
    original = sb.validate(read(sb.OUT))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),targets=sb.targets(),cases={})
    log = []
    for name in sb.mn.PLAN['names']:
        model,x = sb.mw.load(root/'消息批次A'/name)
        m = sb.mn.mr.Margins(sb.mn.mr.design(name))
        data = v['cases'][name] = []
        for i,a in enumerate(x):
            record = {}
            for key,z in hulls(project(m,a)).items():
                gaps = [sb.distance(z,np.array(t['target'])) for t in v['targets'].values()]
                if key=='survival':
                    for j,s in enumerate(sb.PLAN['markets']):
                        require(gaps[j]<=original['cases'][name][i][s]['all6'][5]+1.e-9,'Enclosure')
                record[key] = [float(min(z[:,0])),float(min(z[:,1])),*gaps]
                log.append(dict(tech=name,case=i,mode=key,**dict(zip(PLAN['keys'],record[key]))))
            data.append(record)
        print(name,flush=True)
    return finish(out,validate(v),{'relaxed.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.root,args.out)
    if args.publish:
        write_json(OUT,v)
