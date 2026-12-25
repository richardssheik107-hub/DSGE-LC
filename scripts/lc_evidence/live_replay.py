"""Historical reweighting of solved, discrete histories with real input proxies. No path re-solve."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from . import live_replay_data as data, live_timed_report as timed, live_news as news
from .record import (ROOT,VERIFY,read,require,fingerprints,private_directory,write_json,
                     check_hashes,finish,digest)

DOC = ROOT/'references/lc_evidence_live_replay_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
tree = timed.src
gate = tree.gate
FILES = list(dict.fromkeys([*data.FILES,data.OUT,*timed.FILES,timed.OUT,*news.FILES,news.OUT,
              gate.report(375),gate.report(380),DOC,Path(__file__).resolve()]))
KEYS = ['return','growth','upstream','basis']
N = 8**4
SCHEDULE = {0:'original',1:'front',3:'half'}
TRIALS = list(product(SCHEDULE,['free','near'],['worker','shared']))


def evidence(study,version,case):
    live = study/'实据校核_20261225'
    run = study/'真实校准_20261225'
    root = live/('双标尺'+version)
    parts = {'A':5,'B':4}[version]
    i,mode,term = case
    if i==0:
        k = 375 if mode=='free' else 380
        lines = gate.validate(read(gate.report(k)))['rows']
        rows = [u for u in lines if u['case']==6 and u['closure']==term and
                u['kind']==('' if mode=='free' else mode) and u['lam']==1.]
        folder = (live/'库存底线A'/'c006'/term/'d5'/'direct' if mode=='free' else
                  live/'限仓树A'/'c006'/'near'/term/'d5')
    else:
        lines = timed.validate(read(timed.OUT))['rows']
        rows = [u for u in lines if u['ix']==i and u['mode']==mode and u['term']==term]
        folder = live/'时序树A'/f's{i:02}'/mode/term/'d5'
    require(rows,'Registered sequence')
    if not any(u['depth']==5 and u['passed'] for u in rows):
        return None,dict(stopped=max(u['depth'] for u in rows),passed=False)
    accepted = [u for u in rows if u['depth']==5 and u['passed']]
    require(len(accepted)==1 and accepted[0]['archive']==digest(folder/'audit.json')
            and accepted[0]['artifact']==digest(folder/'solution.npz'),'Replayed tree')
    if i:
        t = tree.system(run,root,parts,live/('分期解'+version),i,mode,term)
        r,v = tree.inspect(t,folder,5)
    else:
        args = (run,root,parts,6,term)
        t = (gate.floor.Floor(*args) if mode=='free' else
             gate.quota.Quota(*args,live/('仓量'+version),'near'))
        r = read(folder/'audit.json')
        require(r['policy']==t.artifact and (mode=='free' or t.position_source==r['position']),
                'Exact inherited policy')
        with np.load(folder/'solution.npz',allow_pickle=False) as f:
            v = [f[f'v{j}'] for j in range(6)]
    require(r['passed'] and t.lam==1 and t.m.primitive[0]>0,'Complete economic target')
    x = t.state(v[:5])
    with np.load(folder/'solution.npz',allow_pickle=False) as f:
        for j,u in enumerate(x):
            np.testing.assert_allclose(u,f[f'x{j}'],atol=1.e-11,rtol=0)
    z = [t.allocation(x[j],v[j]) for j in (3,4)]
    def change(name):
        return np.log(z[1][name]/np.repeat(z[0][name],8))
    outcomes = np.column_stack((change('spot'),change('q'),change('physical'),
                                np.log(z[1]['forward']/z[1]['spot'])))
    zero = abs(z[1]['inv'])<=1.e-8
    paths = np.asarray(list(product(range(8),repeat=4)))
    seq = t.m.eps[1::2,:3][paths]
    sig = np.asarray(t.m.primitive[:2])
    projected = schedule(seq,sig,news.kernel(SCHEDULE[i]))
    for j in range(4):
        current = np.repeat(x[j+1][:,:2],8**(3-j),axis=0)
        prior = np.repeat(x[j][:,:2],8**(4-j),axis=0)
        np.testing.assert_allclose(current-prior*[.8,.75],projected[:,j],rtol=0,atol=1.e-11)
    require(np.isfinite(outcomes).all() and outcomes.shape==(N,4),'All paths')
    return (outcomes,zero,projected),dict(policy=t.artifact,solution=r['artifact'],passed=True,
                            zeros=int(zero.sum()),scale=sig.tolist())


def schedule(seq,sig,weights):
    block = seq[:,:,:2]*sig
    result = block.copy()
    result[:,:,0] *= weights[0]
    for k in (1,2):
        result[:,k:,0] += block[:,:-k,0]*weights[k]
    return result


def observed(panel,spot,quote):
    def log(name):
        return np.log([row[name] for row in panel])
    p = np.diff(log(spot)-log('cpi'))
    return np.column_stack((p,np.diff(log('q')),np.diff(log('U')),log(quote+'1')[1:]-log(spot)[1:]))[2:]


def windows(panel,name):
    y = np.array([[row[name],row['composite']] for row in panel])
    return np.stack([y[j:j+4] for j in range(14)])


def deviations(paths,blocks,sd,memory):
    def distances(j,start):
        x = paths[:,start:,j]/sd[j]
        y = blocks[:,start:,j]/sd[j]
        return ((y**2).sum(1)[:,None]+(x**2).sum(1)[None,:]-2*y@x.T)
    return distances(0,4-memory),distances(1,0)


def kernel(u,c,role,width):
    q = u*int(role in ('demand','both'))+c*int(role in ('cost','both'))
    w = np.exp((q.min(1)[:,None]-q)*(.5/width**2))
    w /= w.sum(1)[:,None]
    require(w.min()>0 and abs(w.sum(1)-1).max()<1.e-11,'No excluded history')
    return w


def metrics(y,fit):
    mse = (fit-y)**2
    total = np.sum(y*y,axis=0)
    require(np.all(total>0),'Nonzero controls')
    joint = np.sqrt(np.mean(mse.sum(0)/total))
    corr = []
    for a,b in zip(y.T,fit.T,strict=True):
        failed = min(np.ptp(a),np.ptp(b))<1.e-12
        corr.append(None if failed else float(np.corrcoef(a,b)[0,1]))
    return dict(joint=float(joint),rmse=np.sqrt(mse.mean(0)).tolist(),
            mae=abs(y-fit).mean(0).tolist(),agreement=((y*fit)>0).sum(0).tolist(),corr=corr)


def compare(y,fit,prior):
    x = metrics(y,fit)
    extra = (prior-y)**2-(fit-y)**2
    a,b = extra.sum(0),np.sum(y**2,axis=0)
    gains = extra/b
    diff = (a-extra)/(b-y**2)
    half = [metrics(y[k:k+7],fit[k:k+7])['joint'] for k in (0,7)]
    return dict(**x,delta=(a/b).tolist(),positive=(gains>1.e-13).sum(0).tolist(),
                joint_wins=int((gains.mean(1)>1.e-13).sum()),half=half,
                drop=[float(diff.mean(1).min()),float(diff.mean(1).max())])


def run(study,version,dest):
    private_directory(dest)
    panel = data.panel(study)
    require(len(panel)==17 and panel[0]['month']=='2024-05' and panel[-1]['month']=='2025-09',
            'Four consecutive histories')
    price = {(p,q):observed(panel,p,q) for p,q in product(P['price'],P['quote'])}
    names = news.filtered()
    prior_sd = read(tree.sc.cost.OUT)['settings']['composite']['sigma']
    trials,decisions,results = [],[],[]
    for case in TRIALS:
        sample,report = evidence(study,version,case)
        index = dict(profile=SCHEDULE[case[0]],mode=case[1],term=case[2])
        print('Replay',case,report['passed'],flush=True)
        if not report['passed']:
            trials.append(dict(**index,**report))
            continue
        y,zero,paths = sample
        base = np.broadcast_to(y.mean(0),(14,4))
        main,comparisons = {},[]
        for name,lag in product(P['proxies'],P['memory']):
            d,c = deviations(paths,windows(panel,name),(names[name],prior_sd),lag)
            for width,role in product(P['width'],P['roles']):
                w = kernel(d,c,role,width)
                pred = w@y
                neff = 1./(w*w).sum(1)
                probability = w@zero
                central = (name,lag,width)==('material_622',2,1)
                if central:
                    for j in range(14):
                        decisions.append(dict(**index,role=role,end=panel[j+3]['month'],
                            **dict(zip(KEYS,pred[j],strict=True)),neff=neff[j],share=probability[j]))
                if role=='prior':
                    np.testing.assert_allclose(pred,base,atol=1e-11,rtol=0)
                for (p,q),actual in price.items():
                    comp = compare(actual,pred,base)
                    identity = dict(**index,role=role,proxy=name,memory=lag,width=width,spot=p,quote=q)
                    row = dict(**identity,joint=comp['joint'],wins=comp['joint_wins'],
                               drop_min=comp['drop'][0],drop_max=comp['drop'][1],
                               early=comp['half'][0],late=comp['half'][1],
                               mean_mass=probability.mean(),min_n=neff.min())
                    for j,k in enumerate(KEYS):
                        for label in ('rmse','mae','agreement','corr','delta','positive'):
                            row[k+'_'+label] = comp[label][j]
                    results.append(row)
                    if role=='both':
                        comparisons.append(row)
                    if central and (p,q)==('spot','close'):
                        main[role] = dict(**comp,neff=[float(neff.min()),float(neff.max())],
                            zero=float(probability.mean()),peak=float(probability.max()))
        def extrema(field):
            vals = [a[field] for a in comparisons]
            return [float(min(vals)),float(max(vals))]
        trials.append(dict(**index,**report,central=main,sensitivities=len(comparisons),
                limits=extrema('joint'),below_one=sum(int(a['joint']<1.) for a in comparisons),
                better=sum(int(a['drop_min']>0) for a in comparisons),
                worse=sum(int(a['drop_max']<0) for a in comparisons)))
    benchmark = metrics(price['spot','close'],np.zeros((14,4)))['rmse']
    return finish(dest,dict(sha256_lf=fingerprints(FILES),plan=P,keys=KEYS,trials=trials,
                     n=len(results),bench=benchmark,estimated=False),{'scores.csv':results,'paths.csv':decisions})


def validate(r):
    check_hashes(r,FILES)
    labels = [(SCHEDULE[i],mode,term) for i,mode,term in TRIALS]
    require(not r['estimated'] and r['plan']==P and r['keys']==KEYS and
            [(a['profile'],a['mode'],a['term']) for a in r['trials']]==labels,'Registered scope')
    accepted = [a for a in r['trials'] if a['passed']]
    require(len(accepted)>0 and r['n']==len(accepted)*384,'Sensitivity grid')
    for a in accepted:
        require(a['sensitivities']==96 and a['better']+a['worse']<=96 and
                abs(a['central']['prior']['zero']-a['zeros']/N)<1.e-12 and
                set(a['central'])==set(P['roles']),'History weighting')
        for item in a['central'].values():
            require(abs(np.linalg.norm(np.divide(item['rmse'],r['bench']))/2.-item['joint'])<1.e-10
                    and 0<=item['joint_wins']<=14 and 0<=item['zero']<=item['peak']<=1
                    and 1<=item['neff'][0]<=item['neff'][1]<=N+1.e-8,'Units and coverage')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    result = validate(run(**args))
    if public:
        write_json(OUT,result)
