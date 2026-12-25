"""#438. Innovations around the actual plan and the previous traded price."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from . import live_dated_signals as market
from .record import (ROOT, VERIFY, read, require, rows, check_hashes, fingerprints,
                     private_directory, finish, write_json)

u,d = market.inner,market.inner.d
same = u.same
DOC = ROOT/'references/lc_evidence_live_innovation_pair_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*market.FILES,market.OUT,DOC,Path(__file__).resolve()]
TOL = 1.e-9


def data(study,version):
    plan,lag,windows,targets = market.inputs(study,version)
    m = market.market
    root = study/'实据校核_20261225'
    p = [t for t in rows(root/('排产'+version)/'issues.csv',read(m.plan.OUT)['local_sha256']['issues.csv'])
         if t['target'] in market.DATES[1:]]
    q = [t for t in rows(root/('曲线'+version)/'strip.csv',read(m.curve.OUT)['local_sha256']['strip.csv'])
         if t['month'] in market.DATES and t['rank']=='10']
    require([t['target'] for t in p]==market.DATES[1:] and [t['month'] for t in q]==market.DATES,
            'Clock')
    survey = np.array([np.log(float(t['reported'])/float(t['prior'])) for t in p])
    same(survey-plan,[np.log(float(t['reported'])/float(t['planned'])) for t in p])
    obs = {}
    for key in market.QUOTES:
        spot,f = key
        now = targets[key]
        direct = [np.log(float(y[spot])/float(x[f+'1']))-np.log(float(y['cpi'])/float(x['cpi']))
                  for x,y in zip(q[:-1],q[1:],strict=True)]
        same(now[:,0]-lag[key],direct)
        for tag,actual in [('primary',now[:,1]),('survey',survey)]:
            obs['_'.join([*key,tag])] = np.column_stack([lag[key],plan,now[:,0]-lag[key],actual-plan])
    return obs,windows


def branches(t,x,v,j,summary):
    """Axes are prior basis, internally planned growth, price surprise, execution."""
    n = len(x[j])
    z = t.allocation(x[j],v[j])
    full = t.m.successors(x[j],z)
    same(full[:,1::2].reshape(-1,27),x[j+1])
    f = t.allocation(full.reshape(-1,27),np.repeat(v[j+1],2,axis=0))
    def repeat(x):
        return np.repeat(x,16)
    previous = repeat(z['spot'])
    forward = repeat(z['forward'])
    output = repeat(z['q'])
    plan = repeat(z['planned'])
    same(full[:,:,17].ravel(),plan)
    same(full[:,:,16].ravel(),forward)
    same(full[:,:,18].ravel(),repeat(z['inv']))
    matrix = np.column_stack([np.log(forward/previous),np.log(plan/output),np.log(f['spot']/forward),
                              np.log(f['q']/plan)])
    same(matrix[::2],matrix[1::2])
    same(matrix[:,0]+matrix[:,2],np.log(f['spot']/previous))
    same(matrix[:,1]+matrix[:,3],np.log(f['q']/output))
    values = matrix.reshape(n,16,4)
    same(values.mean(1),np.column_stack([summary[:,2],summary[:,0],summary[:,3]-summary[:,2],
                                        summary[:,4]-summary[:,0]]))
    same(values[:,:,2:].var(1),summary[:,13:15])
    return matrix[1::2].copy()


def co(x):
    a = x-x.mean(0)
    y = a[:,:2]+a[:,2:]
    scale = y.std(0).prod()
    require(scale>0. and np.min(a.std(0))>0.,'Non-constant series')
    x0 = a[:,[0,2]]
    x1 = a[:,[1,3]]
    parts = x0.T@x1/len(y)/scale
    r = float(np.corrcoef(y.T)[0,1])
    same(parts.sum(),r)
    return dict(r=r,parts=parts.ravel().tolist(),surprises=float(np.corrcoef(a[:,2:].T)[0,1]))


def planes(points):
    require(points.ndim==2 and points.shape[1]==2 and np.isfinite(points).all(),'Finite pairs')
    hull = ConvexHull(points)
    normals = hull.equations[:,:2].copy()
    support = -hull.equations[:,2]
    same(np.linalg.norm(normals,axis=1),1.)
    require(support.min()>1.e-9,'Origin inside')
    edge = points[hull.simplices]
    same((edge*normals[:,None,:]).sum(2),np.repeat(support[:,None],2,axis=1))
    # Independently recompute unit normals from consecutive actual vertices.
    vertices = points[hull.vertices]
    edges = np.roll(vertices,-1,axis=0)-vertices
    right = edges[:,[1,0]]*np.array([1.,-1.])
    right /= np.linalg.norm(right,axis=1,keepdims=True)
    require(len(vertices)==len(normals) and
            np.max(np.min(np.linalg.norm(right[:,None]-normals[None],axis=2),axis=1))<=1.e-7,
            'Every normal recovered')
    for start in range(0,len(normals),32):
        take = slice(start,start+32)
        same((points@normals[take].T).max(0),support[take])
    return normals,support,points.min(0),points.max(0)


def translate(n,h,b):
    """Minimum common scale over all translations. Check a feasible dual certificate."""
    a = -np.column_stack([n,h])
    v = linprog([0.,0.,1.],A_ub=a,b_ub=-b,bounds=[(None,None)]*3,method='highs-ds',
                options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
    require(v.success,'Translated hull')
    dual = -v.ineqlin.marginals
    require(np.min(dual)>=-1.e-9 and (a@v.x+b).max()<=1.e-8 and abs(dual@b-v.fun)<=1.e-8 and
            np.max(abs(dual@n))<=1.e-8 and abs(dual@h-1.)<=1.e-8 and v.fun>=-1.e-8,
            'Hull certificate')
    return max(0.,float(v.fun))

def test(geometry,y,small=False):
    n,h,lo,hi = geometry
    values = y@n.T
    axes = (y<lo-TOL)|(y>hi+TOL)
    outside = (values-h>TOL).any(1)
    require((~axes.any(1)|outside).all(),'Joint set within the box')
    result = dict(n=len(y),axes=axes.sum(0).tolist(),outside=int(outside.sum()),
                  joint_only=int((outside&~axes.any(1)).sum()))
    if not small:
        b = values.max(0)
        scale = float(np.max(b/h))
        shifted = translate(n,h,b)
        drops = np.array([translate(n,h,np.delete(values,k,0).max(0)) for k in range(len(y))])
        result.update(origin=scale,shift=shifted,drop=[float(drops.min()),float(drops.max())])
    return result


def score(z,targets,windows):
    geometry = planes(z[:,2:])
    result = dict(vertices=len(geometry[0]),physical=len(z),model=co(z),panels={})
    for tag,actual in targets.items():
        cases = {}
        for key,mask in windows.items():
            if key!='early' and not tag.startswith('spot_close_'):
                continue
            sample = actual[mask]
            r = test(geometry,sample[:,2:],key=='before_month')
            if key!='before_month':
                r.update(observed=co(sample),sd_ratio=(z[:,2:].std(0)/sample[:,2:].std(0)).tolist())
            cases[key] = r
        result['panels'][tag] = cases
    return result


def run(study,version):
    market.validate(read(market.OUT))
    raw = d.validate(read(d.OUT))
    record = u.validate(read(u.OUT))
    folder = study/'实据校核_20261225'/('内生排产'+version)
    require(read(folder/'audit.json')==record,'Identical underlying histories')
    targets,windows = data(study,version)
    archive,groups,table = [],{},[]
    for mode in u.P['modes']:
        r = next(c for c in raw['cases'] if c['mode']==mode)
        for depth in [5,6]:
            t,x,v,entry = u.saved(study,version,mode,depth,r)
            require(entry in record['cases'],'Retain choices')
            for dep,j in u.P['layers']:
                if depth!=dep:
                    continue
                name = u.table_key(mode,depth,j)
                old = u.load(folder,record,mode,depth,j)
                z = branches(t,x,v,j,old)
                archive.append(z)
                groups[name] = score(z,targets,windows)
                print('Hull',name,len(z),groups[name]['vertices'],flush=True)
            del t,x,v
    groups['pooled'] = score(np.concatenate(archive),targets,windows)
    for name,sample in targets.items():
        for i,row in enumerate(sample):
            table.append(dict(source=name,month=market.DATES[i+1],eligible=int(windows['early'][i]),
                    lag=row[0],schedule=row[1],p_error=row[2],q_error=row[3]))
    return dict(sha256_lf=fingerprints(FILES),cases=groups),table


def validate(r):
    check_hashes(r,FILES)
    history = u.validate(read(u.OUT))
    expected = {k:8*v['statistics']['n'] for k,v in history['layers'].items()}
    expected['pooled'] = sum(expected.values())
    require(list(r['cases'])==list(expected),'Every support')
    def check_stats(v):
        same(sum(v['parts']),v['r'])
        require(max(abs(v['r']),abs(v['surprises']))<=1.+1.e-10,'Correlations')
    for name,group in r['cases'].items():
        require(group['physical']==expected[name] and 3<=group['vertices']<=group['physical']
                and len(group['panels'])==8,'Population')
        check_stats(group['model'])
        for tag,s in group['panels'].items():
            require(len(s)==(5 if tag.startswith('spot_close_') else 1),'Alternative quotes')
            for label,v in s.items():
                require(v['n']==dict(early=22,initial=13,extension=9,clean=15,before_month=3)[label]
                    and max(v['axes'])<=v['outside']-v['joint_only']<=sum(v['axes'])
                    and v['outside']<=v['n'],'Coverage')
                pool = r['cases']['pooled']['panels'][tag][label]
                require(pool['outside']<=v['outside'],'Union cannot hurt')
                if label=='before_month':
                    require(len(v)==4,'Counts only')
                    continue
                check_stats(v['observed'])
                require(v['drop'][0]<=v['drop'][1]<=v['shift']+1.e-7 and
                        v['shift']<=v['origin']+1.e-7 and pool['shift']<=v['shift']+1.e-7,
                        'Nested lower bounds')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT),'Private output')
    result,table = run(a.study,a.version)
    validate(result)
    finish(private_directory(a.dest),result,{'innovations.csv':table})
    if a.public:
        write_json(OUT,result)
