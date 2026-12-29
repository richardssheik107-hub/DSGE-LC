"""#757. Same plan, realized output, shipments and inventory on one physical tree."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_plan_support as plan, dispatch_absorption_release as stock
from .dispatch_renew_release import canonical
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_flow_support_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*plan.FILES,plan.PUBLIC,*stock.FILES,stock.PUBLIC,REG,Path(__file__).resolve()]))
CAP=('active','installed')
FLOW=('unchanged','protected','current')
EPS=1.e-11


def signature():
    require(read(REG)['id']==757 and stock.A==.99 and stock.B==.01,'Same physical rules')
    return canonical(fingerprints(FILES))


def get_panel(lab,edition):
    stock.verify(read(lab/'absorption726/summary.json'))
    with np.load(lab/f'plan755/{edition}.npz',allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    require(plan.summarize(a)==read(plan.PUBLIC),'Same plans and masks')
    plan.verify(read(plan.PUBLIC))
    rows=[]
    for d,raw,arms in stock.src.load(lab/'absorption726'):
        data=stock.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        mask=a['day']==d
        x={k:v[::8,0].reshape(-1,8) for k,v in data.items()}
        plan.close(x['q'],a['q_base'][mask])
        plan.close(x['plan'],a['h_base'][mask,None]*np.ones_like(x['q']),1.e-8)
        plan.close(a['observed'][mask][:,[0,3,2,5]],np.tile(raw[:4],(len(x['q']),1)))
        floor=x['q']-a['low'][mask]
        require((a['low'][mask]>np.maximum(x['batch'],x['toll'])+EPS).all()
                and np.min(floor)>=-1.e-10 and np.max(floor-x['free'])<=1.e-10,
                'Later free stock is the unique binding production floor')
        plan.close(x['physical']-x['prev_physical'],
                   x['q']-x['picked']-x['flex']-.01*x['prev_physical'])
        rows.append({k:x[k] for k in ('free','batch','flex')} |
                    dict(ds=x['physical']-x['prev_physical'],floor=floor,
                         stocks=np.tile(raw[4:],(len(x['q']),1))))
    a.update({k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    return a


def intersect(left,right,lower,upper):
    """A common unit conversion u must make each lower affine form <= every upper."""
    ok=np.ones_like(lower[0][0],dtype=bool)
    for a,b in lower:
        for c,d in upper:
            slope=a-c
            offset=d-b
            limit=offset/np.where(slope==0.,1.,slope)
            ok=ok & ((slope!=0.)|(offset>=-EPS))
            left=np.maximum(left,np.where(slope<0.,limit,-np.inf))
            right=np.minimum(right,np.where(slope>0.,limit,np.inf))
    return ok & (left<=right+EPS)


def feasible(a,slots,protect,cut,rise):
    """For each possible realization s, all eight siblings face one cap.
    Variables after elimination are q_s (output in model prior units) and
    u=printed prior output divided by latent prior output. None is unbounded.
    """
    p,h,q,dp,dh,dq=a['observed'].T[:,:,None]
    r,dr,s,ds=a['stocks'].T[:,:,None]
    ql,qh=(q-dq)/p,(q+dq)/p
    hl,hh=(h-dh)/p,(h+dh)/p
    rl,rh=(s-r-ds-dr)/p,(s-r+ds+dr)/p
    w,Y,flow=a['w'],a['q_base'],a['flex']
    U=a['high'][:,slots]
    buffer=a['floor' if protect else 'free']
    L=Y-buffer
    down=flow if cut is None else np.minimum(flow,cut)
    if np.ndim(cut)==2:
        # Axis 1 is the realized branch, axis 2 enumerates all its siblings.
        lows=np.maximum(a['batch'][:,None,:],L[:,None,:]-np.minimum(flow[:,None,:],cut[:,:,None]))
        total_low=(lows*w[:,None,:]).sum(2)
    else:
        total_low=(np.maximum(a['batch'],L-down)*w).sum(1,keepdims=True)
    low=np.maximum(a['batch'],L-down)
    rest_l=total_low-w*low
    rest_u=(U*w).sum(1,keepdims=True)-w*U
    # For given q_s and adjustment delta, stock change is q_s+g-delta.
    # It must also exceed the most restrictive inherited free-stock floor.
    g=a['ds']-Y
    lower=[(ql,0.),(0.,low),(hl/w,-rest_u/w),
           (-rh/.01,(a['ds']-buffer)/.01),(rl/1.01,(-g-down)/1.01)]
    upper=[(qh,0.),(0.,U),(hh/w,-rest_l/w)]
    if rise is not None:
        upper.append((rh/.99,(rise-g)/.99))
    return intersect(p/(p+dp),p/(p-dp),lower,upper)


def required(a,slots,unchanged,allowed):
    """Minimum uniform departure cap across siblings, no candidate grid."""
    low=np.zeros_like(a['w'])
    hi=np.full_like(low,2.+float(a['high'][:,slots].max()+a['flex'].max()+a['free'].max()))
    require(np.array_equal(feasible(a,slots,True,hi,hi),allowed),'Finite bracketing cap')
    for _ in range(46):
        m=(low+hi)/2
        yes=feasible(a,slots,True,m,m)
        hi=np.where(yes,m,hi)
        low=np.where(yes,low,m)
    require(np.max(hi-low)<=1.e-10 and np.array_equal(feasible(a,slots,True,hi,hi),allowed)
            and np.array_equal(feasible(a,slots,True,low,low),unchanged),'Feasible upper and excluded lower')
    return np.where(allowed,np.where(unchanged,0.,hi),-1.)


def cases(a):
    masks=[]
    limits=[]
    for k in (0,1):
        fixed=feasible(a,k,True,0.,0.)
        guarded=feasible(a,k,True,None,None)
        now=feasible(a,k,False,None,None)
        down=feasible(a,k,True,None,0.)
        up=feasible(a,k,True,0.,None)
        require((fixed<=a['pass_joint'][:,k]).all() and (fixed<=down).all()
                and (fixed<=up).all() and (down<=guarded).all()
                and (up<=guarded).all() and (guarded<=now).all(),
                'Nested inputs and no inventory relief on the fixed-flow baseline')
        masks.append(np.stack((fixed,guarded,now,down,up)))
        limits.append(required(a,k,fixed,guarded))
    require((masks[0]<=masks[1]).all() and
            ((limits[1]<=limits[0]+EPS)|(limits[0]<0.)).all(),'Additional installed slots')
    return np.array(masks),np.array(limits)


LABELS=(*FLOW,'no_increase','no_decrease')


def summarize(a,z,v):
    out={}
    for group,n in plan.GROUPS.items():
        days=tuple(dict.fromkeys(a['day'] if group=='all' else a['day'][a[group]]))
        require(len(days)==n,'Fixed visibility group')
        cells={}
        for k,slot in enumerate(CAP):
            part={}
            for j,name in enumerate(LABELS):
                q=[z[k,j,a['day']==d] for d in days]
                part[name]=dict(months=sum(int(b.any()) for b in q),
                                paths=sum(int(b.sum()) for b in q),
                                weight=float(np.mean([b.mean() for b in q])))
            cells[slot]=part
        out[group]=cells
    # Only the installed ceiling has a chance to cover all months.
    focus={}
    for d in plan.DAYS:
        w=z[:,:,a['day']==d].sum((2,3))
        vv=v[1,a['day']==d].ravel()
        good=vv[vv>=0.]
        focus[d]=dict(total=int(vv.size),counts=w.tolist(),
                      minimum=float(good.min()) if len(good) else None)
    return dict(groups=out,by_window=focus)


def verify(body):
    require(set(body)=={'id','source','private_sha','groups','by_window'} and body['id']==757
            and body['source']==signature() and set(body['groups'])==set(plan.GROUPS)
            and set(body['by_window'])==set(plan.DAYS) and len(body['private_sha'])==64
            and set(body['private_sha'])<=set('0123456789abcdef'),'Aggregate source')
    def ordered(x):
        f,g,t,d,u=x.T
        return ((f<=d)&(d<=g)&(f<=u)&(u<=g)&(g<=t)).all() and (x[0]<=x[1]).all()
    w=[]
    totals=[]
    for d in plan.DAYS:
        r=body['by_window'][d]
        x=np.array(r['counts'])
        n=512 if d=='2026-03' else 64
        require(set(r)=={'total','counts','minimum'} and r['total']==n and
                x.shape==(2,len(LABELS)) and x.dtype.kind=='i' and x.min()>=0 and x.max()<=n
                and ordered(x) and ((r['minimum'] is None)==(x[1,1]==0)),
                'All target decisions')
        if r['minimum'] is not None:
            require(0<=r['minimum']<np.inf and (r['minimum']==0.)==bool(x[1,0]),'Minimum over support')
        totals.append(x)
        w.append(x/n)
    for name,n in plan.GROUPS.items():
        record=body['groups'][name]
        require(set(record)==set(CAP) and all(set(x)==set(LABELS) for x in record.values()),
                'All comparisons')
        for field,mx,exact in [('months',n,(np.array(w)>0).sum(0)),
                               ('paths',1856,np.sum(totals,axis=0)),('weight',1.,np.mean(w,axis=0))]:
            x=np.array([[record[k][j][field] for j in LABELS] for k in CAP])
            require(x.min()>=0 and x.max()<=mx and ordered(x) and
                    (name!='all' or np.allclose(x,exact,atol=EPS,rtol=0.)),'Group counts')
    return canonical(body)


def run(lab,edition,publish):
    code=signature()
    folder=lab/'joint757'
    require(folder.resolve()==lab.resolve()/'joint757' and not folder.resolve().is_relative_to(ROOT),
            'Private output')
    folder.mkdir(exist_ok=True)
    a=get_panel(lab,edition)
    z,v=cases(a)
    receipts=dict(masks=z.tolist(),limits=v.tolist())
    body=dict(id=757,source=code,private_sha=canonical(receipts),**summarize(a,z,v))
    seal=verify(body)
    for name,item in [('details',receipts),('summary',body)]:
        file=folder/f'{name}{edition}.json'
        if not file.exists():
            write_json(file,item)
        require(read(file)==item,'Private record')
        if edition=='B':
            require(item==read(folder/f'{name}A.json'),'Same physical audit from both panels')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Public summaries unchanged')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.lab)==bool(a.edition) and (not a.publish or a.edition=='B'),'Complete private input')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
