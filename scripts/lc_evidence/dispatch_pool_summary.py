"""#800. Price-fixed commodity pooling, never a claim of equilibrium."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_pool_gate as gate
from .record import ROOT,read,require,fingerprints,digest


old = gate.old
FILES = [*gate.FILES,Path(__file__).resolve()]
PUBLIC = ROOT/'docs/validation'/gate.REG.name
ORDER = ('interior','all_zero','resource','tight')
COLS = ('n','old','pool','both','lost','new','book','new_book')


def gather(folder,e,key):
    path = folder/(e+'.json')
    a = read(path)
    require(a['source']==key and a['edition']==e and a['id']==800 and
            a['proof']==digest(path.with_suffix('.npz')),'Actual #800 dual tape')
    flags,err,lower = {},0.,[]
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as tape:
        ends,values = tape['ends'],tape['values']
        require(len(ends)==len(a['records'])==6343 and np.isfinite(values).all()
                and len(values)==ends[-1] and (np.diff(np.r_[0,ends])>0).all(),'Complete proofs')
        for (k,item),j,i in zip(a['records'].items(),ends,np.r_[0,ends[:-1]],strict=True):
            ok,v = item['ok'],item['stat']
            flags[k] = ok
            err = max(err,max(v[q] for q in gate.check.floor.job.comparison.prior.CHECKS))
            w = values[i:j]
            require(ok==(v['lower_bound']<=gate.EPS),'LP decision')
            if ok:
                require(w.shape==(15,) and w[-1]==1. and item['margin'] is None,'Primal witness')
            else:
                require(w.min()>=-gate.EPS and abs(w.sum()-1.)<=gate.EPS and
                        item['margin']>0.,'Separated even after error correction')
                lower.append(item['margin'])
    return flags,a['info'],digest(path),dict(peak=err,least=min(lower,default=None))


def count(rows):
    return np.sum([[1,int(y),int(z),int(y and z),int(y and not z),int(z and not y),
                    int(z and b),int(z and not y and b)] for y,z,b in rows]
                    or [np.zeros(len(COLS),int)],axis=0).tolist()


def totals(wins,days):
    x = np.array([wins[d] for d in days])
    return dict(addresses=x.sum(0).tolist(),windows=(x>0).sum(0).tolist())


def report(ledger):
    o = [x['order'] for x in ledger]
    def summary(k):
        v = [q[k] for q in o]
        return [min(v),float(np.median(v)),max(v)]
    return dict(parents=len(ledger),required=sum(x['required'] for x in ledger),
        misses=np.sum([x['misses'] for x in ledger],axis=0).tolist(),
        extra=sum(x['extra'] for x in ledger),
        pooled_D=sum(abs(q['pooled'])<=q['tol'] for q in o),
        negative=sum(q['pooled']< -q['tol'] for q in o),
        rejected={k:sum(q[k]< -q['tol'] for q in o) for k in ORDER},
        ranges={k:summary(k) for k in ('pooled',*ORDER,'min_zero','available_zero')},
        too_few=sum(q['min_zero']>q['available_zero'] for q in o),
        agreement=max(q['error'] for q in o),static=max(x['peak'] for x in ledger),
        width=max(x['width'] for x in ledger))


def compute(lab):
    folder = lab/gate.FOLDER
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Licensed records')
    sig = gate.signature()
    a,pa,ha,sa = gather(folder,'A',sig)
    b,pb,hb,sb = gather(folder,'B',sig)
    require(a==b and pa==pb and len(pa)==216,'Both profile and parent bounds agree')
    public = read(gate.earlier.PUBLIC)
    gate.earlier.verify(public)
    initial = lab/gate.check.FOLDER/'paired.json'
    require(digest(initial)==public['archive'],'Same frozen-price pairs')
    w,detail = {},{}
    for d,rows in read(initial)['addresses'].items():
        pairs = []
        for j,x in enumerate(rows):
            i,m = divmod(j,64)
            s,t = divmod(m,8)
            key = f'{d}_{i}_{s}_{t}'
            if x[1] is None:
                require(key not in a,'Already excluded by physical growth')
                continue
            q = pa[f'{d}_{i}']['order']
            pair = (x[1][0][-1],a[key],q['tight']>=-q['tol'])
            pairs.append(pair)
            detail[key] = list(pair)
        w[d] = count(pairs)
    require(set(detail)==set(a),'Every physical survivor')
    rise = read(old.cap.PUBLIC)['accumulation']
    out = folder/'comparison.json'
    old.store(out,dict(files=dict(A=ha,B=hb),pairs=detail))
    return dict(id=800,source=old.canonical(fingerprints(FILES)),archive=digest(out),
        columns=list(COLS),windows=w,all=totals(w,old.DAYS),rising=totals(w,rise),
        bounds=report(list(pa.values())),rising_bounds=report([v for k,v in pa.items() if k[:7] in rise]),
        solver=dict(A=sa,B=sb))


def verify(r):
    public = read(gate.earlier.PUBLIC)
    gate.earlier.verify(public)
    w = r['windows']
    require(r['source']==old.canonical(fingerprints(FILES)) and r['id']==800 and r['columns']==list(COLS)
            and len(bytes.fromhex(r['archive']))==32 and tuple(w)==old.DAYS and
            r['all']==totals(w,old.DAYS) and r['rising']==totals(w,read(old.cap.PUBLIC)['accumulation']),
            'Frozen paired universe')
    for d,z in w.items():
        n,a,b,c,l,g,t,u = z
        v = public['windows'][d]['physical_logs']
        require([n,a]==[v['n'],v['frozen'][-1]] and 0<=c<=min(a,b) and a==c+l and b==c+g
                and c+l+g<=n and 0<=u<=min(g,t) and t<=b and t-u<=c,'Old and new decisions')
    for a in r['solver'].values():
        require(a['peak']<=gate.EPS and (a['least'] is None or a['least']>0.),'Checked LP margin')
    require(r['bounds']['parents']==216 and r['all']['addresses'][0]==6343,'All D')
    for b in [r['bounds'],r['rising_bounds']]:
        n = b['parents']
        o = b['rejected']
        require(b['agreement']<=1.e-10 and b['static']<1.e-10 and b['width']<=gate.EPS and
                b['negative']+b['pooled_D']<=n and 0<=o['all_zero']<=o['resource']<=o['interior']
                <=b['negative']<=n and o['resource']<=o['tight']<=n and
                0<=b['required']<=n*72 and 0<=b['too_few']<=n and
                0<=b['extra']<=b['misses'][0]<=b['misses'][1]<=b['misses'][2]<=72*n,
                'Consumption, corner and purchase bounds')
    return r['all'],r['rising'],r['bounds']['rejected']


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.lab is not None,'Authorized private inputs required')
    r = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(r))
    if args.publish:
        old.store(PUBLIC,r)
