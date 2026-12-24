"""Independent input pairing and direct separating certificates for the four coordinates."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import market_overlap as m
from scripts.lc_evidence.record import read,require,rows


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-8,equal_nan=False)


def local(base,night,out):
    v = m.validate(read(m.OUT))
    require(read(out/'audit.json')==v,'Local summary')
    obs,_ = m.rm.instruments(base,night/'后期核验A',night/'报价时点E',night/'调查扩展A/月度')
    history = []
    for x in obs.values():
        for skip in [None,*range(22)]:
            idx = [i for i in range(21) if skip not in (i,i+1)]
            s,t,u,r = x[idx].T
            h = np.column_stack([np.ones_like(s),s,t])
            pair = [i for i in idx if i+1 in idx]
            res = np.column_stack([u,r])
            res -= h@np.linalg.pinv(h)@res
            y = [(s,t),(s,u),tuple(res.T),(x[pair,2],x[np.add(pair,1),1])]
            history.append([np.corrcoef(a,b)[1,0] for a,b in y]+x[idx].std(0,ddof=1).tolist())
    A = np.array(history)
    B = A[:,:4]
    hull = ConvexHull(B).equations
    require(A.shape==(644,8),'Full sample and level deletions')
    def get(folder,file,cert):
        return rows(folder/file,read(cert)['local_sha256'][file])
    def key(row):
        return (int(row['s']),row['label'],row['design'],int(row['start']),int(row['path']),float(row['weight']))
    logs = get(out,'paired.csv',m.OUT)
    paired = {key(r):r for r in logs}
    survey = {(key(z),z['version']):z for z in get(night/'排产日历A','windows.csv',m.cal.OUT)}
    targets = read(m.cal.av.OUT)['windows']
    hits = {key(r):r for r in v['hits']}
    require(len(paired)==len(logs)==6336 and len(hits)==len(v['hits']),'Unique keys')
    for row in get(night/'六组市场A','windows.csv',m.mc.OUT):
        k = key(row)
        log = paired.pop(k)
        raw = np.array([float(row[n]) for n in m.rm.PLAN['labels']])
        x = raw[:4]
        bounds = A[:,4:]/raw[7:]
        l = bounds.min(0).max()
        u = bounds.max(0).min()
        close([float(log[c]) for c in ['lower','upper','ratio']],[l,u,l/u])
        inside = ((B.min(0)<=x)&(x<=B.max(0))).all()
        require(inside==(log['box']=='True')==(k in hits),'Rectangle')
        if inside:
            result = hits.pop(k)
            close(x,result['x'])
            d = np.array(result['contrast'])
            w = np.zeros(len(B))
            for j,b in result['weights']:
                w[j] = b
            close(w.sum(),1.)
            require(min(w)>=0 and abs(d).sum()<=1.+1.e-8,'Weights')
            close(np.linalg.norm(x-w@B,ord=np.inf),result['distance'])
            close(x@d-max(B@d),result['gap'])
            close(min(np.linalg.norm(a-x,ord=np.inf) for a in B),result['nearest'])
            require(((hull[:,:4]@x+hull[:,4]).max()<=1.e-8)==(result['distance']<=1.e-8),
                    'Independent hull')
            require(sum(bool(((a.min(0)<=x)&(x<=a.max(0))).all()) for a in np.split(B,28))
                    ==result['clocks'],'Same clock')
        flagged = bool(float(row['flag']) or float(row['post_flag']))
        for method in ['planned','expectation']:
            z = survey.pop((k,method))
            flagged |= z['flagged']=='True'
            mask = []
            for c in ('prior','stamp'):
                a,b = [float(z[c+'_'+h]) for h in ('early','late')]
                i,j = [targets[h][c]['scores']['raw']['full']['plan_change'] for h in ('early','primary')]
                test = a>0>b and a-b>=i-j
                mask.extend([test,test and max(float(z[c+'_error_'+h]) for h in ('early','late'))<0])
            mask.extend([mask[0] and mask[2],mask[1] and mask[3]])
            require(mask==[log[method+str(i)]=='True' for i in range(6)],'Identical-window results')
        require(flagged==(log['flag']=='True'),'All numerical flags')
    require(not (paired or survey or hits),'Unused rows')
    for r in v['summary']:
        part = [a for a in logs if float(a['weight'])==r['weight']]
        box = [a for a in part if a['box']=='True']
        fit = [a for a in v['hits'] if a['weight']==r['weight']]
        require(len(part)==r['n'] and len(box)==len(fit)==r['rect'] and
                r['flagged']==sum(a['flag']=='True' for a in part),'All paired records')
        close(r['best'],min(float(a['ratio']) for a in part))
        for a,k in [(part,'scale'),(box,'joint_scale')]:
            require(r[k]==sum(float(b['upper'])>=float(b['lower']) for b in a),'Scale')
        for k,field in [('single','nearest'),('hull','distance'),('one_clock','clocks')]:
            require(r[k]==sum(b[field]>0 if field=='clocks' else b[field]<=1.e-8 for b in fit),'Count')
        for name in ['planned','expectation']:
            require(r['events'][name]==[sum(a[name+str(i)]=='True' for a in box) for i in range(6)],
                    'Schedule overlaps')
    print('644 independent vectors, 6336 market windows, 12672 schedule keys, all primal/dual pairs verified')


class Support(unittest.TestCase):
    def test_inside_coordinates_outside_hull(self):
        x = np.array([[[0.,0.],[0.,1.]],[[1.,0.],[0.,0.]]])
        out = m.support(x,np.array([.9,.9]))
        close([out['gap'],out['distance'],out['nearest']],[.4,.4,.9])
        self.assertEqual(out['clocks'],0)
        close(m.support(x,np.array([.4,.4]))['distance'],0.)

    def test_scale_interval(self):
        close(m.scale(np.array([1.,2.]),np.array([2.,8.]),np.array([3.,9.])),[4.,3.])

    def test_record(self):
        v = m.validate(read(m.OUT))
        self.assertEqual(v['unique'],len({tuple(r[k] for k in m.KEY[:-1]) for r in v['hits']}))
        self.assertTrue(all(d['rect']>=d['one_clock'] for d in v['summary']))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
