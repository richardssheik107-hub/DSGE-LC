"""Decompose cross-sectional term spreads and actual matched-contract changes."""
import argparse
from pathlib import Path
import numpy as np
from . import live_curve_data as src
from .record import check_hashes, fingerprints,finish,private_directory,read,require,write_json

ADD = src.ROOT/'references/lc_evidence_live_curve_delivery_20261225.json'
EXTRA = read(ADD)
FILES = list(dict.fromkeys([*src.FILES,ADD,Path(__file__).resolve()]))
OUT,PLAN = src.OUT,src.PLAN
KEYS = ['rho','slope','kink','second','third','loading','complement','variation','basis_sd','slope_sd']


def covariances(v,controls):
    """Same annihilator and common units. Entries 5 and 6 add to the first."""
    require(len(v)>=8 and all(np.isfinite(a).all() for a in (v,controls)),'Complete panel')
    reg = np.column_stack((np.ones(len(v)),controls))
    require(np.linalg.matrix_rank(reg)==reg.shape[1],'Independent controls')
    w = v-reg@np.linalg.lstsq(reg,v,rcond=None)[0]
    size = np.linalg.norm(w,axis=0)
    require(size.min()>1.e-10,'Degenerate group')
    rho = (w.T@w[:,0])/(size[0]*size)
    a = rho[2:4]*size[2:4]/size[1]
    np.testing.assert_allclose(a.sum(),rho[1],atol=1.e-11,rtol=0)
    vshare = float(w[:,1]@w[:,2]/size[1]**2)
    return np.r_[rho[1:],a,vshare,size[1:3]/np.sqrt(len(v)-1)]


def view(records,p,q,driver='spot',use='next',drop=-1):
    n = len(records)
    x = np.arange(1,n)
    keep = (x!=drop)&(x-1!=drop)
    if use.startswith('delivery'):
        good = [r[q+'0']!='' and (use!='delivery_open' or r['interest0']>0)
                and (use!='delivery_range' or (r['in_range0']==1 and r['in_range1']==1))
                for r in records[1:]]
        keep &= np.array(good)
    if use=='active':
        keep &= np.array([all(r['vol'+str(k)]>0 for k in range(1,5)) for r in records[1:]])
    if use=='range':
        keep &= np.array([r['in_range1']==r['in_range2']==1 for r in records[1:]])
    def log(k):
        return np.log([r[k] for r in records])
    real = log(p if driver!='future' else q+'1')-log('cpi')
    growth = np.column_stack((np.diff(real),np.diff(log('q'))))
    if driver=='plain':
        growth = growth[:,:0]
    I = np.diff(log('mysteel'))
    f,g,h,j = [log(q+str(k)) for k in range(1,5)]
    basis = (f-log(p))[1:]
    term = (g-f)[1:]
    if use.startswith('delivery'):
        term = (f[1:]-np.log([r[q+'0'] or 1 for r in records[1:]]))
    v = np.stack([I,basis,term,basis-term,(h-g)[1:],(j-h)[1:]],axis=1)
    if keep.sum()<EXTRA['min_count']:
        require(use in ('delivery_range','delivery_open'),'Main clock coverage')
        return dict(n=int(keep.sum()),**dict.fromkeys(KEYS))
    vec = covariances(v[keep],growth[keep])
    return dict(n=int(sum(keep)),**dict(zip(KEYS,vec.tolist(),strict=True)))


def links(x,tag):
    data = []
    for a,b in zip(x[:-1],x[1:],strict=True):
        require(a['code2']==b['code1'] and src.src.shift(a['month'],1)==b['month'],'Matched expiry')
        cc = (np.log(b['cpi']/a['cpi']) if b['cpi'] else None)
        term = np.log(a[tag+'2']/a[tag+'1'])
        fixed = np.log(b[tag+'1']/a[tag+'2'])
        carry = np.log(b[tag+'1']/a[tag+'1'])
        require(abs(term+fixed-carry)<1.e-12,'Change equals prior slope plus repricing')
        data.append(dict(rank=a['rank'],quote=tag,month=b['month'],origin=a['month'],
                contract=a['code2'],day=a['day'],next_day=b['day'],slope=term,
                fixed=fixed,rolling=carry,real='' if cc is None else fixed-cc))
    return data


def summarize(group):
    a = np.array([[r[k] for k in KEYS] for r in group])
    return dict(count=len(group),minimum=a.min(0).tolist(),maximum=a.max(0).tolist(),
                negative=(a<0).sum(0).tolist(),equal_signs=int(np.sum(a[:,0]*a[:,1]>0)))


def run(folder,dest):
    private_directory(dest)
    tape,shared = src.load(folder)
    panels = {j:[r for r in tape if r['rank']==j] for j in src.RANKS}
    matches = [t for r in panels.values() for q in src.LEGS for t in links(r,q)]
    tests,summary = [],[]
    for n in PLAN['checks']['months']:
        for rank,data in panels.items():
            for p in src.SPOT:
                for q in src.LEGS:
                    cuts = []
                    for k in range(-1,n):
                        rec = view(data[:n],p,q,drop=k)
                        cuts.append(rec)
                        tests.append(dict(months=n,rank=rank,spot=p,quote=q,drop=k,
                                          driver='spot',use='next',**rec))
                    if rank in EXTRA['extra_ranks']:
                        for use in ('delivery','delivery_open','delivery_range'):
                            obs = view(data[:n],p,q,'spot',use)
                            tests.append(dict(months=n,rank=rank,spot=p,quote=q,drop=-1,
                                              driver='spot',use=use,**obs))
                    if rank==10:
                        extra = {}
                        for mode,use in [('plain','next'),('future','next'),('spot','active'),
                            ('spot','range'),('spot','delivery'),('spot','delivery_open'),
                            ('spot','delivery_range')]:
                            obs = view(data[:n],p,q,mode,use)
                            extra[mode+'_'+use] = obs
                            tests.append(dict(months=n,rank=rank,spot=p,quote=q,drop=-1,
                                              driver=mode,use=use,**obs))
                        summary.append(dict(months=n,spot=p,quote=q,main=cuts[0],
                                            influence=summarize(cuts[1:]),other=extra))
    family = []
    for n in PLAN['checks']['months']:
        for drops in (False,True):
            pool = [r for r in tests if r['months']==n and r['driver']=='spot' and
                    r['use']=='next' and (r['drop']>=0)==drops]
            family.append(dict(months=n,omit=drops,**summarize(pool)))
    coverage = []
    for k in '01234':
        present = [t for t in tape if t['close'+k]]
        coverage.append(dict(horizon=int(k),n=len(present),
            zero_position=sum(t['interest'+k]==0 for t in present),
            zero_volume=sum(t['vol'+k]==0 for t in present),
            outside=sum(t['in_range'+k]==0 for t in present)))
    info = dict(sha256_lf=fingerprints(FILES),known_shared=shared,plan=PLAN,keys=KEYS,
                linked=len(matches),coverage=coverage,comparisons=len(tests),tenth=summary,
                stress=family,estimated=False,extra_delivery=[t for t in tests
                if t['rank']!=10 and t['use'].startswith('delivery')])
    return finish(dest,info,{'strip.csv':tape,'matched.csv':matches,'windows.csv':tests})


def validate(x):
    check_hashes(x,FILES)
    require(x['keys']==KEYS and x['plan']==PLAN and not x['estimated'],'Fixed design')
    require(x['linked']==600 and len(x['tenth'])==8 and x['comparisons']==2128
            and len(x['extra_delivery'])==72
            and [r['n'] for r in x['coverage']]==[248,310,310,260,260],'Coverage')
    for row in x['tenth']:
        main = row['main']
        require(main['n']==row['months']-1 and row['influence']['count']==row['months'],'No deletions')
        for r in [main,*row['other'].values()]:
            if r['n']<EXTRA['min_count']:
                require(all(r[k] is None for k in KEYS),'Unscored sparse sensitivity')
                continue
            require(abs(r['rho']-r['loading']-r['complement'])<1.e-10 and
                    all(abs(r[k])<=1.0000001 for k in KEYS[:5]),'Additivity')
    return x


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    z = validate(run(a.run,a.dest))
    if a.publish:
        write_json(OUT,z)
    else:
        require(z==read(OUT),'Unexpected change')
    for r in z['tenth']:
        print(r['months'],r['spot'],r['quote'],r['main']['rho'],r['main']['slope'],r['main']['loading'])
