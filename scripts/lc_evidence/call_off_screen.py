"""Prespecified flexibility ladder: local RE dynamics and paired short-window diagnostics."""
import argparse
from pathlib import Path

import numpy as np

from . import call_off_audit as au, stock_extension as ext
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

c,st = au.c,ext.st
FILES = list(dict.fromkeys([*au.FILES,*ext.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_call_off_screen_20261224.json'
PLAN = dict(levels=list(c.FLEX),factors=list(c.sr.FACTORS),seed=202612241719,
            primary=ext.PLAN['seed'],months=120,starts=[20,36,60,76,92],
            paths=[16,64],metrics=st.mj.METRICS,limit=1.e-8,share=.5,
            market=st.mj.DATES[1:16],observations=st.mj.LABELS,
            scope='First-order changes from each steady state. Repeated schedule rights. No estimation.')
NAMES = ['spot','q','stock','forward','planned','move_share','first_left','last_left','inv','hurry','unmade']


def tapes():
    rng = np.random.default_rng(PLAN['seed'])
    return [ext.tape(),np.column_stack((np.tile(np.arange(16),4),rng.integers(16,size=(64,119))))]


def levels(m,sol,v):
    z = c.cl.decision(m,sol,m.center+v*m.scale)
    return np.column_stack([np.log(z['spot']),np.log(z['q']),np.log((z['inv']+z['physical'])/2),
                            np.log(z['forward']),np.log(z['planned']),z['reschedule']/m.C,
                            *[z[k] for k in NAMES[6:]]])


def slopes(m,sol):
    eye = np.eye(28)
    d = levels(m,sol,1.e-20j*eye).imag/1.e-20
    direct = (levels(m,sol,1.e-4*eye)-levels(m,sol,-1.e-4*eye))/2.e-4
    return levels(m,sol,eye[:1]*0)[0],d,float(abs(d-direct).max())


def impulses(m,sol,j):
    v = np.zeros((4,28))
    v[:,:4] = np.diag(m.p.shock_scales/m.scale[:4])
    out = []
    for _ in range(PLAN['months']):
        out.append(v@j)
        v = v@sol['transition'].T
    return np.stack(out)


def sample(m,sol,start,j,tape):
    x = np.zeros((len(tape),28))
    seq = []
    for sign in tape.T:
        x = x@sol['transition'].T
        x[:,:4] += m.eps[sign]*m.p.shock_scales/m.scale[:4]
        seq.append(start+x@j)
    return np.stack(seq,axis=1)


def diagnostics(level,obs):
    windows = np.vstack([level[:,t:t+16] for t in PLAN['starts']])
    p,q,i,f,plan = (windows[:,:,j] for j in range(5))
    profile = st.profiles(np.stack([np.diff(p),np.diff(q),np.diff(i),(f-p)[:,1:]],axis=2))
    x,dy = np.diff(i)[:,:-1],np.diff(q)[:,1:]
    error = q[:,2:]-plan[:,1:-1]
    centered = lambda a:a-a.mean(1,keepdims=True)
    den = np.linalg.norm(centered(x),axis=1)*np.linalg.norm(centered(dy),axis=1)
    score = lambda a:(centered(x)*a).sum(1)/den
    parts = np.stack([score(dy-error),score(error)],axis=1)
    np.testing.assert_allclose(parts.sum(1),profile['lag'][:,3],rtol=0,atol=2.e-12)
    summary = st.summarize(profile['full'],obs['full'])
    both = np.column_stack([ext.between(profile['full'],obs['full'])[:,:7],
                            ext.between(profile['lag'],obs['lag'])[:,3]])
    shift = level[:,:,5]
    return dict(**summary,n=len(windows),joint=int(both.all(1).sum()),
                lag_qi=float(np.median(profile['lag'][:,3])),lag_parts_mean=parts.mean(0).tolist(),
                move_range=[float(shift.min()),float(shift.max())],sd_move=float(shift.std()),
                floor=level[:,:,6:].min((0,1)).tolist(),
                nonpositive=int((level[:,:,6:]<=0.).any(2).sum())),np.column_stack(
                    [profile['full'],profile['lag'][:,3],parts])


def run_case(s,k,obs,out):
    m,sol,r = c.solve(s,k)
    start,j,fd = slopes(m,sol)
    h = impulses(m,sol,j)
    envelope = start-np.cumsum(abs(h).sum(1),axis=0)
    # A predetermined statistic cannot predict the one-month plan error at first order.
    expect = float(abs(sol['transition'].T@j[:,1]-j[:,4]).max())
    if not k:
        ref = c.cl.re.select_portfolio(m.old)['solution']
        nesting = max(abs(sol['policy'][:24,:27]-ref['policy']).max(),
                      abs(sol['transition'][:27,:27]-ref['transition']).max(),
                      abs(sol['holdings']-ref['holdings']).max())
        require(nesting<1.e-8,'Zero right fails to nest G6')
        r['nested'] = float(nesting)
    x = np.tile(m.center,(16,1))
    x[:,:4] += m.eps*m.p.shock_scales
    z = c.cl.decision(m,sol,x)
    y = m.successors(x,z)
    f = c.cl.decision(m,sol,y.reshape(-1,28))
    raw,labels,slack = au.evaluate(m,x,z,y,f)
    peaks = abs(raw).max(1)
    r.update(gradient_check=fd,forecast_identity=expect,bounds=envelope[-1,6:].tolist(),
             shock_sd=np.sqrt((h[0,:,1]**2).sum()).item(),
             raw_peak=float(max(peaks)),first_failures=int(sum((peaks>PLAN['limit'])|(slack<=0))),
             first_peaks=peaks.tolist(),first_slacks=slack.tolist(),
             first_min=float(min(slack)),binding=labels[abs(raw).max(0).argmax()])
    arrays = dict(state=x,next_state=y,raw=raw,labels=labels,slack=slack,slope=j,
                  transition=sol['transition'],policy=sol['policy'],irf=h,base=start)
    r['samples']=[]
    for index,tape in enumerate(tapes()):
        level = sample(m,sol,start,j,tape)
        result,windows = diagnostics(level,obs)
        r['samples'].append(result)
        arrays.update({f'values{index}':level,f'windows{index}':windows,f'tape{index}':tape})
    file = out/f's{s}k{int(k*10)}.npz'
    with file.open('xb') as stream:
        np.savez(stream,**arrays)
    r.update(file=file.name,sha256=digest(file))
    return r


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [(u['s'],u['kappa']) for u in v['cases']]==
            [(s,k) for s in c.sr.FACTORS for k in c.FLEX],'Design')
    for u in v['cases']:
        require(u['gradient_check']<1.e-7 and u['forecast_identity']<1.e-8 and
                max(u[k] for k in ('anchor','recursion','linear'))<1.e-9 and
                u['portfolio']<1.e-7 and u['neutral']==3 and u['radius']<1.00002 and
                u['hedge_ok'] and len(u['first_peaks'])==len(u['first_slacks'])==16 and
                u['first_min']==min(u['first_slacks']) and u['raw_peak']==max(u['first_peaks']) and
                u['first_failures']==sum(a>PLAN['limit'] or b<=0 for a,b in
                                        zip(u['first_peaks'],u['first_slacks'],strict=True)) and
                len(u['bounds'])==5 and
                len(u['sha256'])==64 and (u['kappa'] or u['nested']<1.e-8),'Local checks')
        require([q['n'] for q in u['samples']]==[80,320],'No missing window')
        for q in u['samples']:
            require(0<=q['joint']<=q['all_corr']<=q['n'] and len(q['median'])==11 and
                    len(q['floor'])==5 and len(q['lag_parts_mean'])==2 and
                    min(np.asarray(q['floor'])-u['bounds'])>=-1.e-11 and
                    (min(q['floor'])>0)==(q['nonpositive']==0),'Window summary')
    return v


def run(base,out,publish=False):
    private_directory(out)
    real = st.mj.observations(base,base/'夜间推进_20261223')[0][:,:15]
    require(real.shape==(48,15,4),'Matched market support')
    obs = st.profiles(real)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=[],
             range={k:[a.min(0).tolist(),a.max(0).tolist()] for k,a in obs.items()})
    for s in c.sr.FACTORS:
        for k in c.FLEX:
            row = run_case(s,k,obs,out)
            v['cases'].append(row)
            a = row['samples'][1]
            print(s,k,row['forecast_identity'],a['joint'],a['lag_qi'],a['median'][:2],flush=True)
    write_json(out/'audit.json',v)
    validate(v)
    if publish:
        write_json(OUT,v)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    run(args.base,args.out,args.publish)
