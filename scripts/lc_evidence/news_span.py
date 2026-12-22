"""All mixtures of three demand dates, input news and construction news as an outer bound."""
import argparse
from pathlib import Path

import numpy as np

from . import marginal_timing as mt,news_cone as nc
from .record import VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,write_json

mw,mn = mt.mw,mt.mn
OUT = VERIFY/'lc_evidence_news_span_20261223.json'
FILES = [*mt.FILES,mt.OUT,Path(nc.__file__),Path(__file__).resolve()]
STOCKS = ['common_last','common_nearest','monthly']
SETS = dict(pq=['pq'],production=['production'],futures=['futures'],
            combined=['production','futures'],
            **{k:[k] for k in STOCKS},
            **{'joint_'+k:['production',k,'futures'] for k in STOCKS},
            **{'without_futures_'+k:['production',k] for k in STOCKS},
            **{'without_routes_'+k:['pq',k,'futures'] for k in STOCKS})
PLAN = dict(sources=mn.PLAN['names'],column=['d0','d1','d2','ore','installation'],windows=SETS,
            shift=11,precision=nc.GAP,calls=nc.LIMIT,limit=1.e-10,
            scope='Fixed tangent columns and arbitrary joint contemporaneous PSD weights, '
            'constant across time. No change to primitive shocks. Each observed block may '
            'rescale all its variances by its own factor. This is not estimation or a p value.')


def construct(v,x,j):
    """Check every independently solved response, including exposure to other news."""
    r = v['experiments'][j:j+11]
    block = x[j:j+11]
    name = r[0]['spec']
    only = ['now','one_lead','two_lead']
    require([z['spec']['arrival'] for z in r[:3]]==only,'Unit reports')
    a = np.concatenate([block[:3,:,:,0].transpose(1,2,0),block[0,:,:,1:3]],axis=2)
    peak = 0.
    for i,q in enumerate(r):
        s = q['spec']
        require(all(s[t]==name[t] for t in name if t not in ['arrival','norm']),'Schedule')
        w = np.array(mn.ARRIVALS[s['arrival']],float)
        w /= np.linalg.norm(w) if s['norm']=='energy' else w.sum()
        err = max(abs(block[i,:,:,0]-a[:,:,:len(w)]@w).max(),
                  abs(block[i,:,:,1:3]-a[:,:,3:]).max(),abs(block[i,:,:,3]).max())
        peak = max(peak,float(err))
    require(peak<PLAN['limit'],'Nonadditive responses')
    return a,peak


def loadings(a):
    # A different column dimension from the original four. Marginal date maps are unchanged.
    def L(j,b,e):
        k = np.arange(b,e)[:,None]-np.arange(69)
        return np.where((k>=0)[:,:,None],a[k,j],0.)
    def delta(j,b,e):
        return L(j,b,e)-L(j,b-1,e-1)
    def cen(x):
        return ((x-x.mean(axis=0))/np.sqrt(len(x)-1)).reshape(-1,x.shape[2])
    X = dict(p=delta(0,37,64),q=delta(1,37,64),relative=delta(11,37,64)-delta(10,37,64),
             p_s=delta(0,53,69),q_s=delta(1,53,69),stock=delta(2,53,69),
             current=delta(0,48,68),spread=L(4,48,68)-L(0,48,68),future=delta(0,49,69))
    return {k:cen(v) for k,v in X.items()}


def data():
    obs = read(mn.ms.OUT)['market']
    P,C = obs['route'],obs['chain']
    def spec(cols,stdev,c):
        a = np.eye(len(cols))
        a[np.triu_indices(len(cols),k=1)] = c
        return [cols,list(stdev),(a+a.T-np.eye(len(cols))).tolist()]
    route = ['p','q']
    scales = [P['sd_p'],P['sd_q']]
    R = dict(pq=spec(route,scales,[P['pq']]),
             production=spec(route+['relative'],scales+[obs['relative_sd']],
                             [P['pq'],obs['rise'],obs['output']]),
             futures=spec(['current','spread','future'],[C['change'],C['spread'],C['next_change']],
                          [C['now'],C['serial'],C['future']]))
    for name in STOCKS:
        r = obs['stocks'][name]
        R[name] = spec(['p_s','q_s','stock'],[r['sd_p'],r['sd_q'],r['sd_q']*r['ratio']],
                       [r['pq'],r['ps'],r['qs']])
    return R


def blocks(a):
    x = loadings(a)
    return {k:nc.moments([x[i]/s for i,s in zip(cols,sd,strict=True)],c)
            for k,(cols,sd,c) in data().items()}


def pack(items,obs):
    index = np.triu_indices(5)
    out = {}
    for k,(h,v) in items.items():
        w = np.array(obs[k][2])
        t = np.r_[w.diagonal(),w[np.triu_indices(len(w),1)]]
        out[k] = (h+t[:,None,None]*v)[:,index[0],index[1]].tolist()
    return out


def expand(values,obs):
    ix = np.triu_indices(5)
    require(list(values)==list(obs),'All empirical groups')
    out = {}
    for k,(_,_,C) in obs.items():
        w = np.asarray(C)
        ix1 = np.triu_indices(len(w),1)
        t = np.r_[w.diagonal(),w[ix1]]
        a = np.zeros((len(t),5,5))
        a[:,ix[0],ix[1]] = a[:,ix[1],ix[0]] = np.asarray(values[k])
        b = np.broadcast_to(a[:len(w)].mean(axis=0),a.shape)
        require(np.linalg.eigvalsh(a[:len(w)]).min()>=-1.e-14,'Negative variance')
        out[k] = a-t[:,None,None]*b,b
    return out


def validate(v):
    check_hashes(v,FILES)
    source = mt.validate(read(mt.OUT))
    require(v['plan']==PLAN and list(v['results'])==PLAN['sources'] and v['data']==data(),'Input')
    for name,group in v['results'].items():
        require(group['archive']==source['cases'][name]['files'][0] and
                len(group['policies'])==9,'Responses')
        for j,case in zip(range(0,99,PLAN['shift']),group['policies'],strict=True):
            s = mt.PLAN['spec'][j]
            require(case['start']==j and case['inventory']==s['inventory'] and
                    case['revision']==s['revision'] and case['peak']<PLAN['limit'],'Timing policy')
            b = expand(case['gram'],v['data'])
            values = case['tests']
            require(list(values)==list(SETS),'All combinations')
            for k,keys in SETS.items():
                test = nc.verify([b[h] for h in keys],values[k])
                for h in keys:
                    require(test['upper']>=values[h]['lower']-1.e-8,'Nesting')
            for k in STOCKS:
                for label in ['combined','without_routes_'+k,'without_futures_'+k]:
                    require(values['joint_'+k]['upper']>=values[label]['lower']-1.e-8,'Joint bound')
    return v


def run(root,out):
    private_directory(out)
    obs = data()
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),data=obs,results={})
    log = []
    for name in PLAN['sources']:
        path = root/'消息批次A'/name
        models,x = mw.load(path)
        case = v['results'][name] = dict(archive=digest(path/'audit.json'),policies=[])
        for j in range(0,99,PLAN['shift']):
            a,peak = construct(models,x,j)
            packed = pack(blocks(a),obs)
            b = expand(packed,obs)
            s = models['experiments'][j]['spec']
            z = dict(start=j,inventory=s['inventory'],revision=s['revision'],peak=peak,gram=packed,tests={})
            case['policies'].append(z)
            for k,keys in SETS.items():
                test = z['tests'][k] = nc.bounds([b[h] for h in keys])
                log.append(dict(name=name,j=j,target=k,lower=test['lower'],upper=test['upper'],
                                calls=test['calls']))
            print(name,j,flush=True)
    return finish(out,validate(v),{'brackets.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','out'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.root is None:
        require(args.out is None and not args.publish,'Provide inputs')
        validate(read(OUT))
    else:
        v = run(args.root,args.out)
        if args.publish:
            write_json(OUT,v)
