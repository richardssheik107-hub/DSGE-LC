"""Verify preparation-cost policies on the original nationwide survey dates and signs."""
import argparse
from pathlib import Path

import numpy as np

from . import scheduled_commitment as sc, operating_sample as prev
from .record import (VERIFY,check_hashes,fingerprints,digest,read,rows,require,
                     private_directory,write_json,close,finish)

joint = prev.joint
FILES = list(dict.fromkeys([*sc.FILES,*prev.FILES,prev.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_planning_review_20261220.json'
N = 288
PLAN = dict(levels=[0.,*sc.PLAN['strengths']],windows=joint.PLAN['windows'],
            cost_basis='k nominal',designs_per_block=N,repetitions=prev.PLAN['paths'],
            labels=['price_quantity','add_early_plan','add_late_plan','add_variances','all'],
            keys=['now','lag','price','plan','D','joint','joint_four','joint_five'],
            note='Same 28 calendar dates and 32768 histories as 54. Counts are paired diagnostics. '
                 'PSD bounds for same-date covariance only. Use 3 production innovations.')


def extract(load,row,beta):
    """Build single-month information sets directly from level impulse histories."""
    require(load.shape==(69,21,4) and np.isfinite(load).all() and
            abs(load[:,[0,1,4],3]).max()<1.e-10,'Impulse')
    t = np.arange(35,63)
    index = t[:,None]-np.arange(63)
    def delay(i,k):
        h = index-k
        return np.where((h>=0)[...,None],load[h,i,:3],0.)
    p,l = delay(0,0)-delay(0,1),delay(0,1)-delay(0,2)
    base = delay(1,1)
    y,S = delay(1,0)-base,delay(4,1)-base
    G = np.where((index>0)[...,None],y,0.)
    u = y-G
    c = row['case']
    mu = 1/(1+c['ratio']) if c['known'] else 0.
    theta = beta/(beta+c.get('organize',0.)/(1-mu))
    delta = (1-mu)*theta+mu
    flag = np.isin(np.arange(3),c['known'])
    R = S+mu*(G-S+u*flag)
    require(np.max(abs(S-theta*G))<1.e-10,'First schedule')
    require(np.max(abs(R-delta*G-mu*u*flag))<1.e-10,'Revised schedule')
    if 'organize' in c:
        close(theta,row['target'])
        close(delta,row['announced'])
    else:
        close(float(np.max(abs((R-S)[index==0]-np.array(row['update'][:3])))),0.)
    require((l*u==0).all(),'Future news')
    return p,l,y,S,R,G,u


def measured(seq,mask,target):
    p,l,y,S,R,G,u = [x[mask] for x in seq]
    def matrix(x,z):
        a,b = (v-v.mean(0) for v in (x,z))
        m = a.reshape(-1,3).T@b.reshape(-1,3)
        return (m+m.T)*.5
    q = matrix(y,y)
    W = joint.whiten(q)
    def moment(a,b):
        return float(matrix(a,b).trace()/q.trace())
    ap = np.sqrt(moment(p,p))
    al = np.sqrt(moment(l,l))
    d = dict(now=moment(p,y)/ap,lag=moment(l,y)/al,price=ap,plan=moment(p,R)/ap,
             D=moment(l,y-R),D_expected=moment(l,np.where(u==0,G-R,0.)),
             plan_scale=np.sqrt(moment(R,R)),miss=np.sqrt(moment(y-R,y-R)),
             prior=moment(p,S)/ap,revised=moment(p,R-S)/ap,
             quantity=moment(p,y),previous=moment(l,y),announcement=moment(p,R))
    A = []
    for a,b,k,scale in [(p,y,'cq','p'),(l,y,'cl','l'),(p,R,'cf','p'),(l,R,'clf','l'),
                        (R,R,'vf',None),(y-R,y-R,'vm',None),(p,p,'p','p'),(l,l,'l','l')]:
        norm = 1. if scale is None else target[scale]
        value = target[k]
        if a is b and scale:
            value,norm = value**2,norm**2
        A.append(W@(matrix(a,b)-q*value)@W/norm)
    return d,np.stack(A)


def simulate(seq,signs,windows):
    p,l,y,_,R,_,_ = seq
    filters = np.stack([p,l,y,y-R]).reshape(112,-1)
    counts = {k:np.zeros(8,dtype=int) for k in windows}
    for b in np.split(signs,len(signs)//prev.PLAN['block']):
        values = (b@filters.T).reshape(-1,4,28)
        for name,(mask,t) in windows.items():
            flags,_ = prev.scores(values,mask,t)
            indices = (0,1,2,3,4,5,7,8)
            counts[name] += np.array([flags[i].sum() for i in indices])
    return counts


def cuts(A):
    out = {}
    for label,h in zip(PLAN['labels'],(2,3,4,6,8),strict=True):
        B = A[:,:h]
        r = joint.cuts(B,h)
        joint.verify(r,B,h)
        out[label] = r
    return out


def summarize(rows,t):
    a = lambda k: np.array([r[k] for r in rows])
    yes = (a('now')>0)&(a('lag')>0)
    need = a('D')>=t['lag_miss']
    strength = (a('now')>=t['cq']/t['p'])&(a('lag')>=t['cl']/t['l'])
    announced = a('plan')>=t['cf']/t['p']
    cost = a('price')>=t['p']
    def span(key,mask):
        x = a(key)[mask]
        return [float(x.min()),float(np.median(x)),float(x.max())] if len(x) else []
    return dict(same=int(yes.sum()),both=int(strength.sum()),D=int(need.sum()),
                same_D=int((yes&need).sum()),same_D_plan=int((yes&need&announced).sum()),
                all=int((strength&cost&announced&need).sum()),
                span={k:span(k,slice(None)) for k in ['now','lag','D','D_expected','price',
                                                       'plan','plan_scale','miss']},
                if_D={k:span(k,need) for k in ['now','lag','price','plan','plan_scale','miss']},
                maximum={k:int(max(a('n_'+k))) for k in PLAN['keys']},
                any_joint=int(sum(a('n_joint_five')>0)),sum_joint=int(a('n_joint_five').sum()))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['tape']==read(prev.OUT)['tape'] and
            v['cases']==N*4 and v['errors']==0,'All designs')
    require(v['safety']['peak_derivative']<1.e-8 and v['safety']['failed']<=864*16 and
            v['safety']['min_domain']>0,'Coverage')
    require(list(v['windows'])==list(PLAN['windows']),'Dates')
    for name,b in v['windows'].items():
        require(len(b['blocks'])==4 and list(b['bounds'])==PLAN['labels'],'Blocks')
        for r in b['blocks']:
            require(0<=r['all']<=r['same_D_plan']<=r['same_D']<=min(r['D'],r['same'])<=N,
                    'Joint signs')
            require(0<=r['any_joint']<=min(N,r['sum_joint']) and
                    0<=r['maximum']['joint_five']<=r['maximum']['joint_four']<=
                    r['maximum']['joint']<=PLAN['repetitions'],'Counts')
        last = 0.
        for rec in b['bounds'].values():
            require(last-joint.PLAN['tolerance']<=rec['lower'] and
                    -1.e-9<=rec['upper']-rec['lower']<=joint.PLAN['tolerance'],'Distance')
            last = rec['lower']
    return v


def run(base,e,out):
    old = sc.sr.validate(read(sc.sr.OUT))['cases']
    src = e/'排产准备'
    v = sc.validate(read(src/'audit.json'))
    new = v['cases']
    require(len(old)==N and len(new)==N*3 and not any('error' in r for r in old+new),
            'Cannot omit unavailable cases')
    private_directory(out)
    baseline = prev.validate(read(prev.OUT))
    archive = e/'样本窗口B'
    require(digest(archive/'tape.npy')==baseline['tape'],'Seed')
    m = sc.sr.Starts(old[0]['case'])
    codes = np.load(archive/'tape.npy',allow_pickle=False)
    require(np.array_equal(codes,prev.tape()),'Sampling')
    eps = np.ascontiguousarray(m.eps[codes,:3].reshape(len(codes),-1,3)[:,:63]).reshape(len(codes),-1)
    before = {(int(r['id']),r['window']):r for r in rows(
        archive/'counts.csv',baseline['local_sha256']['counts.csv'])}
    windows = {n:joint.observations(base,d) for n,d in PLAN['windows'].items()}
    values,matrices = [],{n:[] for n in windows}
    for i,row in enumerate(old+new):
        j,k = divmod(i,N)
        file = (e/'建设安排'/f'load{k:03}.npy') if not j else (src/f'group{i-N:03}.npy')
        require(digest(file)==row['pulse'] and
                row['case']==(dict(old[k]['case'],organize=PLAN['levels'][j]) if j else old[k]['case']),
                'Pairing')
        seq = extract(np.load(file,allow_pickle=False),row,m.p.beta)
        freq = simulate(seq,eps,windows) if j else None
        for name,(mask,t) in windows.items():
            d,A = measured(seq,mask,t)
            matrices[name].append(A)
            if name=='all':
                close(d['now'],row['now']['total'])
                close(d['lag'],row['lag']['total'])
                close(d['plan'],row['now']['updated'])
                close(d['prior'],row['now']['prior' if j else 'initial'])
                if j:
                    close(d['D'],row['lag_miss'])
            if not j:
                results = np.array([int(before[k,name][a]) for a in prev.LABELS[:6]+['four','five']])
                if k in (0,114,116,287):
                    if freq is None:
                        freq = simulate(seq,eps,windows)
                    require(np.array_equal(results,freq[name]),'Old sample')
            else:
                results = freq[name]
            counts = {'n_'+a:int(b) for a,b in zip(PLAN['keys'],results,strict=True)}
            values.append(dict(id=i,match=k,level=j,window=name,**d,**counts,raw=row['raw']['peak']))
        if i%48==47:
            print(i+1,flush=True)
    windows_out = {}
    for name,(mask,t) in windows.items():
        blocks = [summarize([r for r in values if r['level']==i and r['window']==name],t)
                  for i in range(4)]
        windows_out[name] = dict(blocks=blocks,bounds=cuts(np.array(matrices[name])))
    checks = dict(peak_derivative=max(r['raw']['derivative'] for r in new),
                  min_domain=min(r['minimum'] for r in new),failed=sum(r['raw']['failed'] for r in new),
                  full_scale=[min(r['raw']['peak'] for r in new),max(r['raw']['peak'] for r in new)],
                  hedge=max(r['test']['hedge'] for r in new),optimizer=sum(r['test']['optimizer'] for r in new))
    z = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),tape=baseline['tape'],errors=0,
                      cases=len(old)+len(new),original=digest(src/'audit.json'),safety=checks,windows=windows_out))
    return finish(out,z,{'paired.csv':values})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    z = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,z)
