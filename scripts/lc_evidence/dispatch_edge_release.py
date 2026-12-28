"""#692. Same inherited states and local guesses as #670, before reoptimization."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_renew_prepare as init, dispatch_edge_finance as edge
from .record import ROOT, require, read, fingerprints, write_json
from .dispatch_renew_release import canonical

REG=edge.REG
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_edge_finance_20261228.json'
FILES=list(dict.fromkeys([*init.FILES,*edge.FILES,Path(__file__).with_name('dispatch_renew_release.py'),
                         Path(__file__).resolve()]))


def signature():
    return canonical(fingerprints(FILES))


def project(base,root):
    stamp=signature()
    t,x,v,parent=init.src.prepare(base,root,'B')
    rows=[]
    with init.six.d5.model.installed(t,'both'),init.tp.terminal(t):
        for k in range(8):
            state,seed,token=init.src.child(x,v,k)
            t.s=state.copy()
            registered=dict(parent=parent,child=token,sha256_lf=fingerprints(init.FILES))
            b,h=init.initial(t,seed,registered,init.folder(root,k))
            states,controls=t.init(6,b)
            require(h['report']['converged'] and len(controls)==7,'Previous local termination')
            row=edge.diagnose(t,states,controls)
            rows.append(dict(child=k,initial=h['first']['limit'],**row))
            print('Reconstructed',k,flush=True)
            del b,states,controls
    result=dict(id=692,source=stamp,children=rows)
    verify(result)
    return result


def verify(body):
    require(body['id']==read(REG)['id']==692 and body['source']==signature() and
            [x['child'] for x in body['children']]==list(range(8)),'Preserve eight openings')
    for r in body['children']:
        n=r['nodes']
        p=r['peaks']
        require(n==32768 and set(p)==set(edge.OWNERS) and min(p.values())>=0. and
                np.isfinite([*p.values(),r['f_ratio'],*r['checks'].values()]).all() and
                r['leader']==[k for k in 'WIF' if p[k]==max(p[j] for j in 'WIF')] and
                abs(p['F']-abs(r['f_peak_signed']))<1.e-12 and r['f_ratio']>0. and
                r['f_direction']==int(np.sign(r['f_peak_signed'])),'Four dated SDF rows')
        for k in ('f_positive','f_negative','f_over','old_bound','w_nonpositive','f_nonpositive_w',
                  'f_bound','overlap','d_nonpositive','d_below','d_bound'):
            require(type(r[k]) is int and 0<=r[k]<=n,'Complete support denominators')
        require(r['f_over']==r['f_positive']+r['f_negative'] and
                r['overlap']<=min(r['w_nonpositive'],r['old_bound']) and
                r['f_bound']<=min(r['f_over'],r['old_bound']) and
                r['f_nonpositive_w']<=min(r['w_nonpositive'],r['f_over']) and
                all(0<v<=n for v in r['strict_sources'].values()),'Overlap bounds')
    return canonical(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
