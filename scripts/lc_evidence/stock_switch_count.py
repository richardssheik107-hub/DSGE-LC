"""Forced and optional urgency regimes conditional on the two factory-stock calendars."""
import argparse
from pathlib import Path

import numpy as np

from . import stock_branch as sb
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory, read,
                     require, rows, write_json)

OUT = VERIFY/'lc_evidence_stock_switch_count_20261223.json'
CANDIDATES=VERIFY/'lc_evidence_main_candidate_20261223.json'
FILES = [*sb.FILES,sb.OUT,CANDIDATES,Path(__file__).resolve()]
PLAN = dict(windows=sb.WINDOWS, roles=read(CANDIDATES)['plan']['roles'], labels=sb.PLAN['shifts'], routes=True,
            books=['partial','seller','wide','wide_panel','single'],
            no_wait='single: Y only. Also partial without waiting in late window only.',
            variable=['urgent','early'], fraction_steps=14, tolerance=1.e-7,
            note='Stock and throughput feasibility only. Each optional sign can vary alone. '
                 'Extrema are attained jointly only when checked by a simultaneous witness. '
                 'No initial regime or forced clearing at the end.')
A, E, H, T, L = sb.A, sb.E, sb.H, sb.T, sb.L


def fixed(z, mode, limit):
    book = {'wide_panel':'wide', 'partial_closed':'partial'}.get(mode, mode)
    span = int(mode not in ('single','partial_closed'))
    branch = 'switch_panel' if mode=='wide_panel' else 'switch'
    return sb.program(z,branch,book,span,limit,True)


def gap_lp(problem, signs):
    """Maximise a common signed margin. t = 2 + margin keeps a nonnegative LP variable."""
    t,m,b,c,d=problem
    require(np.ndim(signs)==2 and signs.shape[1]==len(t) and not np.any(signs[:,-1]), 'Directions')
    # Drop the original epigraph, leaving the physical inequalities intact.
    rows=m[:,-1]==0.
    require(np.array_equal(t,np.eye(1,len(t),len(t)-1)[0]) and np.all(m[~rows,-1]==-1.)
            and not np.any(c[:,-1]), 'Separate epigraph')
    return -t,np.vstack([m[rows],t-signs]),np.r_[b[rows],np.full(len(signs),2.)],c,d


def margin(problem, signs):
    x,value,gap=sb.audit_lp(*gap_lp(problem,signs))
    require(x[-1]>0. and gap<=PLAN['tolerance'], 'Margin LP')
    close(np.min(signs@x),-value-2.,1.e-7)
    return x,-value-2.,gap


def outcomes(z, mode, limit):
    p,r=fixed(z,mode,limit)
    cost,m,b,c,d=p
    u=r['rush_index']
    high,low,gaps=[],[],[]
    for j in u:
        _,lo,g1=sb.audit_lp(j,m,b,c,d)
        _,neg,g2=sb.audit_lp(-j,m,b,c,d)
        high.append(-neg)
        low.append(lo)
        gaps.extend([g1,g2])
    hi,lo = np.array(high), np.array(low)
    eps=PLAN['tolerance']
    require(np.min(np.abs([hi,lo]))>eps, 'Ambiguous sign')
    forced=hi<0
    required=lo>0
    signs=np.where(forced,-1.,1.)
    reverse=np.where(required,1.,-1.)
    # The same assignments hold with a strictly positive signed margin.
    high_x,plus,g1=margin(p,signs[:,None]*u)
    low_x,minus,g2=margin(p,reverse[:,None]*u)
    require(min(plus,minus)>eps,'Signs cannot be combined')
    gaps.extend([g1,g2])
    def peak(sig):
        x,v,g=sb.audit_lp(cost,np.vstack([m,-sig[:,None]*u]),np.r_[b,np.zeros(len(u))],c,d)
        gaps.append(g)
        return x,v
    best,v=peak(signs)
    _,w=peak(reverse)
    _,free,g=sb.audit_lp(*p)
    gaps.append(g)
    dates=z['months'][1:]
    report=dict(steps=len(u),forced=[s for s,h in zip(dates,forced,strict=True) if h],
                positive=[s for s,h in zip(dates,required,strict=True) if h],
                min_off=int(sum(forced)),max_off=int(sum(~required)),
                changes_min_off=int(sum(np.diff(signs)!=0)), changes_max_off=int(sum(np.diff(reverse)!=0)),
                forced_shortfall=float(max(0.,-min(hi))),joint_margin=[plus,minus],
                min_peak=free,peak_min_off=v,peak_max_off=w,max_gap=max(gaps))
    return report, [dict(date=t,low=a,high=b) for t,a,b in zip(dates,low,high,strict=True)], [
        ('min_off',high_x), ('max_off',low_x), ('peak_floor',best)]


def flexible(z, mode, knob, v):
    """Reconstruct the closed quantity system. v bounds one channel at a time.

    With higher h <= 1-tau the nonurgent share still covers all new toll work.
    Variable early shares are choices in a range, not fixed across months.
    """
    require(mode in ('partial','seller') and knob in PLAN['variable'],'Policy experiments')
    h = v if knob=='urgent' else H
    cap = v if knob=='early' else E
    require(H<=h<=1.-T and E<=cap<=1.,'Monotone parameter range')
    (t,_,_,_,_),r = fixed(z,mode,None)
    y,q,i,f,b,c0,c = [r[k] for k in ['reported','output','free','early','custody','prior','new']]
    Lnext=(1.-L)*c+L*np.vstack([c0,c[:-1]])
    release=Lnext[:-1]
    x=q[1:]+A*(i+f)[:-1]-(i+f)[1:]
    fresh=release-A*f[:-1]
    first=(1.-cap)*(1.-L)*c0
    batch=f+np.vstack([first,fresh])
    available=x-A*f[:-1]
    urgent=h*available-A*i[:-1]
    n=len(y)
    mat=[np.pad(z['B'], ((0,0),(0,len(t)-z['B'].shape[1])))]
    bound=[z['rhs']]
    def le(mat0, ceiling=0.):
        mat.append(mat0)
        bound.append(np.broadcast_to(ceiling,(len(mat0),)))
    le(release-x)
    le(batch-q)
    le(E*Lnext-A*f)
    le(A*f-cap*Lnext)
    le(T*fresh-(1.-h)*available)
    for j,mix in enumerate(sb.PLAN['weights']):
        le(mix*T*batch,z['cap'][:,j])
    le(b[1:]-x)
    lower=i+((1.-T)*f if mode=='seller' else 0.)
    upper=lower if mode=='seller' else i+f
    le(lower,z['N'][:,1])
    le(-upper,-z['N'][:,0])
    le(b-t)
    return (t,np.vstack(mat),np.concatenate(bound),y-i-f-b,np.zeros(n)),urgent


def threshold(z, mode, knob):
    lo=H if knob=='urgent' else E
    hi=1.-T if knob=='urgent' else 1.
    runs=[]
    def check(v):
        x,scale,dual=margin(*flexible(z,mode,knob,v))
        runs.append(dict(parameter=v,margin=scale,gap=dual))
        return x,scale
    a,low=check(lo)
    b,high=check(hi)
    require(low < -PLAN['tolerance'], 'Baseline already feasible')
    if high>0.:
        for _ in range(PLAN['fraction_steps']):
            mid=(lo+hi)/2
            x,w=check(mid)
            if w>0.:
                b,hi,high=x,mid,w
            else:
                a,lo,low=x,mid,w
        # Widen by one grid interval to separate endpoints from LP tolerance.
        step=hi-lo
        lo,hi=lo-step,hi+step
        a,low=check(lo)
        b,high=check(hi)
        require(low < -PLAN['tolerance'] < PLAN['tolerance'] < high,'Bracket ambiguity')
    else:
        require(high < -PLAN['tolerance'],'Boundary not separated')
    return dict(low=lo,high=hi,left_gap=low,right_gap=high,exists=bool(high>0.),
                calls=len(runs),max_gap=max(r['gap'] for r in runs)),runs,[('left',a),('right',b)]


def envelope(base):
    out={}
    rec=read(sb.PANEL)
    for k,group in rec['cases'].items():
        folder=base/'夜间推进_20261223'/'双窗实物B'/k
        require(group['valid'] and digest(folder/'audit.json')==group['archive'],'Policy replay')
        data=rows(folder/'rows.csv',group['rows'])
        require(len(data)==256*69==group['total'],'Full panel')
        inv,phys,qty=np.array([[float(x[col]) for col in ('inv','physical','q')] for x in data]).T
        require(np.all(phys>inv) and np.all(inv>0.) and np.all(qty>0.),'Interior account')
        vals=[]
        for v in [inv/qty,(phys-inv)/qty]:
            vals.extend([float(v.min()),float(v.max())])
        out[k]=vals
    return out


def tighter(z, ratios):
    p,r=fixed(z,'wide_panel',ratios[1])
    t,m,b,c,d=p
    q,i,f=r['output'],r['free'],r['early']
    new=np.vstack([ratios[0]*q-i,ratios[2]*q-f,f-ratios[3]*q])
    return (t,np.vstack([m,new]),np.r_[b,np.zeros(len(new))],c,d),r


def stock_requirement(z,mode,limit):
    p,r=tighter(z,limit) if mode in PLAN['roles'] else fixed(z,mode,limit)
    t,M,b,c,d=p
    needed=z["N"][:,0]
    nr=len(needed)
    keep=M[:,-1]==0.
    zeros=np.zeros(nr-1)
    def test(v):
        add=np.vstack([r['rush_index'],r['free']+r['early']+v*r['custody']])
        rhs=np.r_[zeros,needed]
        x,a,g=sb.audit_lp(-t,np.vstack([M[keep],t-add]),np.r_[b[keep],2.-rhs],c,d)
        close(np.min(add@x-rhs),-a-2.)
        return x,-a-2.,g
    xs,res,gaps=[],[],[]
    def record(value):
        x,u,g=test(value)
        xs.append(x)
        res.append(dict(parameter=value,margin=u,gap=g))
        gaps.append(g)
        return u
    lo,hi=0.,1.
    require(record(lo)<0 and record(hi)>0,'Coverage bracket')
    for _ in range(PLAN['fraction_steps']):
        v=(lo+hi)/2.
        if record(v)>0.:
            hi=v
        else:
            lo=v
    step=hi-lo
    lo,hi=lo-step,hi+step
    left,right=record(lo),record(hi)
    if mode in PLAN['roles']:
        q,mat,rhs,c,d=p
        x,min_peak,g=sb.audit_lp(q,np.vstack([mat,-r['rush_index']]),np.r_[rhs,zeros],c,d)
        gaps.append(g)
        extra=dict(min_peak=min_peak)
    else:
        extra={}
    require(left < -PLAN['tolerance'] < PLAN['tolerance'] < right,'Coverage not separated')
    return dict(low=lo,high=hi,left_gap=left,right_gap=right,exists=True,
                calls=len(res),max_gap=max(gaps),**extra),res,[('left',xs[-2]),('right',xs[-1])]



def calendar_limits(z,ratios):
    u,errs=[],[]
    for y in z['Y']:
        _,v,e=sb.audit_lp(-y,z['B'],z['rhs'])
        u.append(-v)
        errs.append(e)
    upper=np.array(u)
    out={}
    for tag,k in PLAN['roles'].items():
        top=(ratios[k][1]+ratios[k][3])*z['q'][:,1]
        require(np.all(upper>top),'Inventory denominator')
        test=np.maximum(0.,(z['N'][:,0]-top)/(upper-top))
        out[tag]=dict(positive=int(sum(test>0.)),half=int(sum(test>.5)),bound=float(max(test)),
                      month=z['months'][int(np.argmax(test))],max_gap=max(errs))
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['by'])==list(sb.WINDOWS),'Design')
    close(max(x[1] for x in v['bands'].values()),read(sb.OUT)['panel_peak'])
    for spec,(start,stop) in sb.WINDOWS.items():
        back=sb.pb.months(start,stop)[1:]
        require(list(v['by'][spec])==[str(x) for x in PLAN['labels']],'Calendar choices')
        for r in v['by'][spec].values():
            sets=PLAN['books']+(['partial_closed'] if spec=='late' else [])
            require(list(r['signs'])==sets,'Books')
            for row in r['signs'].values():
                a,b=row['forced'],row['positive']
                require(len(back)==row['steps'] and not set(a)&set(b) and set(a+b)<=set(back)
                        and len(a)==row['min_off']<=row['max_off']==len(back)-len(b)
                        and min(row['joint_margin'])>PLAN['tolerance'] and row['max_gap']<=PLAN['tolerance']
                        and min(row['peak_min_off'],row['peak_max_off'])+1.e-7>=row['min_peak']>=-1.e-7,
                        'Extremal counts')
                for code,days in [('min_off',a),('max_off',b)]:
                    count=sum((x in days)!=(y in days) for x,y in zip(back[:-1],back[1:],strict=True))
                    require(count==row['changes_'+code],'Switch dates')
            require(set(r['shares'])=={'wide','wide_panel',*PLAN['roles']},'Custody settings')
            for name in PLAN['roles']:
                g=r['shares'][name]
                f=r['bounds'][name]
                require(0<=f['half']<=f['positive']<=len(back)+1 and
                        f['bound']<=g['high']+1.e-7 and f['max_gap']<=PLAN['tolerance'] and
                        g['low']>=r['shares']['wide_panel']['low']-1.e-6,'Panel bound')
            require(set(r['thresholds'])=={b+'/'+k for b in ['seller','partial'] for k in PLAN['variable']},
                    'Alternatives')
            for h in [*r['shares'].values(),*r['thresholds'].values()]:
                require(0<=h['low']<h['high']<=1 and h['left_gap']<-1.e-7 and
                        h['max_gap']<=PLAN['tolerance'] and
                        (h['right_gap']>1.e-7 and h['high']-h['low']<.0002 if h['exists']
                         else h['right_gap']<-1.e-7),'Threshold')
    return v


def run(base,out):
    import json
    private_directory(out)
    prior=sb.validate(read(sb.OUT))
    limit=prior['panel_peak']
    v=dict(plan=PLAN,sha256_lf=fingerprints(FILES),bands=envelope(base),by={})
    logs,cert,traces=[],[],[]
    for spec,span in sb.WINDOWS.items():
        store=v['by'][spec]={}
        for label in PLAN['labels']:
            z=sb.data(base,label,*span)
            key=dict(window=spec,offset=label)
            r=store[str(label)]=dict(signs={},thresholds={},shares={},bounds=calendar_limits(z,v['bands']))

            def log(group,model,rr,xs):
                part=dict(**key,group=group,model=model)
                if group=='signs':
                    logs.extend(dict(**part,**a) for a in rr)
                else:
                    traces.extend(dict(**part,**a) for a in rr)
                cert.extend(dict(**part,case=k,vector=json.dumps(x.tolist(),allow_nan=False))
                            for k,x in xs)

            for mode in PLAN['books']+(['partial_closed'] if spec=='late' else []):
                r['signs'][mode],series,vec=outcomes(z,mode,limit)
                log('signs',mode,series,vec)
            for mode in ['partial','seller']:
                for knob in PLAN['variable']:
                    name=mode+'/'+knob
                    r['thresholds'][name],records,vec=threshold(z,mode,knob)
                    log('thresholds',name,records,vec)
            for mode in ['wide','wide_panel',*PLAN['roles']]:
                k=v['bands'][PLAN['roles'][mode]] if mode in PLAN['roles'] else limit
                r['shares'][mode],records,vec=stock_requirement(z,mode,k)
                log('shares',mode,records,vec)
            print(spec,label,'groups done',flush=True)
    return finish(out,validate(v),{'monthly.csv':logs,'primal.csv':cert,'bounds.csv':traces})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    cfg=parser.parse_args()
    report=run(cfg.base,cfg.out)
    if cfg.publish:
        write_json(OUT,report)
