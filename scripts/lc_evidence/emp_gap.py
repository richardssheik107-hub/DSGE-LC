"""Calendar-specific terminal gaps versus shock support and archived nonlinear transitions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import emp_gap_rule as gr,contract_target as ct
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,rows,write_json)

DOC = ROOT/'references/lc_evidence_emp_gap_endpoints_20261225.json'
OUT = VERIFY/gr.DOC.name
FILES = list(dict.fromkeys([*gr.FILES,ct.OUT,*ct.FILES,DOC,Path(__file__).resolve()]))
PLAN = dict(main=gr.PLAN,extra=read(DOC))
S = gr.paired.scr


def local(folder):
    records = []
    for i in range(37):
        r,z = S.sp.load(folder,i)
        M,W,T = z['M'],z['W'],z['T']
        residual = float(abs(M[5]@T-M[6]).max())
        # The future conditional mean uses the same state vector and the same policy.
        load = M[5]@W
        atom = z['signs']@load
        bound = float(abs(load).sum())
        require(abs(atom.min()+bound)+abs(atom.max()-bound)<1.e-12
                and residual<gr.PLAN['tests']['local_identity'],'Local fair value')
        records.append(dict(i=i,case=r['case'],residual=residual,l1=bound,
                            deviation=float(np.linalg.norm(load)),atoms=len(atom)))
    return records


def nonlinear(out):
    rec = []
    for label in gr.CASES:
        r,z = gr.load(out,label)
        g = np.log(z['prices']/z['forward'][:,:,None])
        prem = np.log(z['forecast']/z['forward'])
        news = np.log(z['prices']/z['forecast'][:,:,None])
        require(np.max(abs(g-news-prem[:,:,None]))<1.e-13,'Exact logarithmic split')
        v = z['prices'].var(2)
        require(v.min()>0.,'Non-degenerate risk')
        rec.append(dict(case=label,archive=r['archive'],policy=r['policy'],correction=r['correction'],
                        artifact=r['artifact'],error=max(r['checks'].values()),branches=int(g.size),
                        failures=r['failures'],minimum=float(g.min()),maximum=float(g.max()),
                        peak=float(abs(g).max()),variance=[float(v.min()),float(v.max())],
                        max_log_premium=float(abs(prem).max()),max_log_news=float(abs(news).max())))
    return rec


def affine(y,t):
    x = np.column_stack([np.ones(len(t)),t])
    A = np.vstack((x,-x))
    r = linprog([0.,0.,1.],np.c_[A,-np.ones(len(A))],np.r_[y,-y],
                bounds=[(None,None),(None,None),(0.,None)],method='highs')
    require(r.success and abs(max(abs(y-x@r.x[:2]))-r.fun)<1.e-8,'Trend fit')
    return float(r.fun)


def width(y,t):
    constant = float(np.ptp(y)/2)
    drift = affine(y,t)
    require(drift<=constant+1.e-9,'Nested fit')
    return dict(absolute=float(max(abs(y))),constant=constant,drift=drift)


def stats(y,cap,branch,extra):
    t = np.flatnonzero(np.isfinite(y))
    missing = np.flatnonzero(~np.isfinite(y)).tolist()
    y = y[t]
    n = len(y)
    base = width(y,t)
    if extra:
        check = [width(y[t!=i],t[t!=i]) for i in t]
        lower = {k:min(r[k] for r in check) for k in base}
    else:
        lower = {}
    return dict(n=n,missing=missing,sd=float(np.std(y,ddof=1)),outside=int((abs(y)>cap).sum()),
        outside_branch=int((abs(y)>branch).sum()) if branch is not None else None,
        widths=base,leave_one=lower)


def histories(root):
    settings = PLAN['main']
    raw = S.cal.source(root,'clocks')
    for key,n in gr.paired.VIEWS.items():
        end = [v for v in raw if int(v['rank'])==10][:n]
        for j in range(1,(14 if key=='prior' else 10)+1):
            before = [v for v in raw if int(v['rank'])==j][:n-1]
            require(len(before)==n-1 and all(v['contract']=='LC'+w['month'][2:].replace('-','')
                    and v['day']<w['day'] for v,w in zip(before,end[1:],strict=True)),'Contract pairing')
            inflation = np.log([float(w['cpi'])/float(v['cpi']) for v,w in zip(before,end[1:],strict=True)])
            for quote in settings['quote']:
                y = np.log([float(w['spot'])/float(v[quote]) for v,w in zip(before,end[1:],strict=True)])
                if j==10:
                    tag = 'basis' if quote=='close' else 'basis_settle'
                    np.testing.assert_allclose(y-inflation,[float(w['dp'])-float(v[tag])
                      for v,w in zip(before,end[1:],strict=True)],rtol=0.,atol=1.e-11)
                for scale,amount in [('real',y-inflation),('nominal',y)]:
                    yield dict(origin=key,terminal='expiry_spot',rank=j,quote=quote,
                               unit=scale,flag7=j==7),amount
    rec = ct.validate(read(ct.OUT))
    tab = rows(root.parent/'夜间推进_20261223/合约终值_B/contracts.csv',
               rec['local_sha256']['contracts.csv'])
    require(len(tab)==20,'All terminals')
    inflation = np.log([float(v['end_cpi'])/float(v['before_cpi']) for v in tab])
    for k in PLAN['extra']['terminals']:
        for quote in PLAN['extra']['quote']:
            y = np.log([float(v[k])/float(v[quote]) if v[k] else np.nan for v in tab])
            for scale,amount in [('real',y-inflation),('nominal',y)]:
                yield dict(origin='116',terminal=k,rank=10,quote=quote,unit=scale,flag7=False),amount


def compare(root,cap,branch):
    table,details = [],[]
    for tag,y in histories(root):
        table.append(dict(tag,**stats(y,cap,branch,tag['rank']==10)))
        details.extend(dict(tag,j=j,gap=gap if np.isfinite(gap) else '') for j,gap in enumerate(y))
    return table,details


def run(root,folder,prices,out):
    loc = local(folder)
    nonlinear_cases = nonlinear(prices)
    peak = max(r['l1'] for r in loc)
    branch = max(r['peak'] for r in nonlinear_cases)
    metrics,detail = compare(root,peak,branch)
    report = dict(sha256_lf=fingerprints(FILES),plan=PLAN,linear=loc,policies=nonlinear_cases,
                  peak=peak,branch=branch,profiles=metrics,formal_estimation=False)
    return finish(private_directory(out),report,{'pairs.csv':detail})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['linear'])==37 and len(v['policies'])==3 and
            len(v['profiles'])==120 and not v['formal_estimation'],'Scope')
    require(max(r['l1'] for r in v['linear'])==v['peak'] and
            max(r['peak'] for r in v['policies'])==v['branch'] and
            sum(r['branches'] for r in v['policies'])==92160,'Ranges')
    for r in v['profiles']:
        require(0<=r['outside']<=r['n'] and 0<=r['outside_branch']<=r['n']
                and r['n']+len(r['missing'])=={'prior':21,'extended':25,'116':20}[r['origin']]
                and r['missing']==([0,7,15] if r['terminal'] in ('last_close','last_day_vwap') else [])
                and bool(r['leave_one'])==(r['rank']==10),'Observations')
        for t in [r['widths']]+([r['leave_one']] if r['leave_one'] else []):
            require(0<=t['drift']<=t['constant']+1.e-9 and t['constant']<=t['absolute']+1.e-9,
                    'Minimax widths')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','prices','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(run(args.root,args.folder,args.prices,args.out))
    if args.publish:
        write_json(OUT,result)
    else:
        require(read(OUT)==result,'Replay')
