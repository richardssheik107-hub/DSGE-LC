"""#482. Verify the accounting identities on every shared rounding trajectory."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import date,datetime,timedelta
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import delivery_weekly as m
from scripts.lc_evidence.record import read,rows,require


def audit_paths(levels):
    """All 6^8 paths, in blocks. Derive offsets by matching gains and losses."""
    errors = [(*e,sum(e)) for e in product([-1,1],repeat=3) if sum(e) in (-1,1)]
    states = np.asarray(levels,dtype=np.int64)[:,None,:]*2+np.array(errors)
    blocks = []
    for i in range(7):
        d = states[i+1][None,:,:]-states[i][:,None,:]
        require(np.array_equal(d[:,:,3],d[:,:,:3].sum(2)),'All level changes add up')
        require(np.all(np.sign(d)==np.sign(d[:1,:1,:])) and
                np.all(np.sign(d[:,:,:2].sum(2))==np.sign(d[0,0,:2].sum())),'Absolute values remain linear')
        up = np.maximum(d[:,:,:3],0)
        down = np.maximum(-d[:,:,:3],0)
        aggregate = up.sum(2)+down.sum(2)
        total_offset = 2*np.minimum(up.sum(2),down.sum(2))
        trader_offset = 2*np.minimum(up[:,:,:2].sum(2),down[:,:,:2].sum(2))
        blocks.append(np.stack([aggregate,total_offset,trader_offset],2))
    step = np.array(blocks)
    require(step.shape==(7,6,6,3),'Seven joint transitions')
    extrema = {}
    visited = 0
    tail = np.indices([6]*6,dtype=np.int16).reshape(6,-1)
    constant = np.ones(tail.shape[1],dtype=np.int16)
    for x,y in product(range(6),repeat=2):
        nodes = [constant*x,constant*y,*tail]
        g,c,p = sum(step[i,nodes[i],nodes[i+1]] for i in range(7)).T
        require(np.all(g>=c) and np.all(c>=p) and np.all(c>0),'Additive variations and offsets')
        for tag,n,d in (('cancel',c,g),('within',p,c)):
            for k in range(0,101,5):
                test = 100*n-k*d
                low,high = extrema.get((tag,k),(np.inf,-np.inf))
                extrema[tag,k] = min(low,int(test.min())),max(high,int(test.max()))
        visited += len(g)
    require(visited==6**8,'Every intermediate week is shared')
    return visited,extrema


def audit(study,v,dest):
    report = m.validate(read(dest/'audit.json'))
    require(report==read(m.OUT),'Published receipt')
    tables = {k:rows(dest/k,h) for k,h in report['local_sha256'].items()}
    ref = read(m.vtg.OUT)
    base = study/'数据归档_20261226'/('归档'+v)
    index = '10_surveys/正文筛选表.csv'
    strict = rows(base/index,ref['files'][index])
    weekly = [x for x in strict if x['数据表']=='分环节碳酸锂周库存']
    anchors = [x for x in strict if x['数据表']=='冶炼厂月库存' and x['统计期']=='2026-11']
    require(len(weekly)==32 and len(anchors)==1 and anchors[0]['区间终日']=='','Clock and scope')
    names = ['锂盐厂吨','贸易商吨','材料厂及终端吨','合计吨']
    by = {(x['统计期'],x['指标']):x for x in weekly}
    days = sorted(set(t for t,_ in by))
    require(len(days)==8 and len(by)==32,'No duplicate sweep')
    values = []
    for k,t in enumerate(days):
        members = [by[t,n] for n in names]
        amount = tuple(int(a['数值']) for a in members)
        rec = tables['weekly.csv'][k]
        require(sum(amount[:3])==amount[-1] and
                amount==tuple(int(rec[n]) for n in ('plant','trader','materials','total')),
                'Reconstructed weekly levels')
        stamp = {x['发布时点'] for x in members}
        day = date.fromisoformat(t)
        notes = {'代持' in x['备注'] for x in members}
        require(stamp=={rec['published']} and notes=={bool(int(rec['custody_note']))}
                and day==date(2026,11,4)+timedelta(weeks=k)
                and (datetime.fromisoformat(rec['published']).date()-day).days==int(rec['lag']),
                'Delegated inventory and actual timestamps')
        values.append(amount)
    require(Counter(z['lag'] for z in tables['weekly.csv'])==Counter({'0':3,'1':5}) and
            sum(int(z['custody_note']) for z in tables['weekly.csv'])==2 and
            tables['weekly.csv'][3]['published']<anchors[0]['发布时点']<tables['weekly.csv'][4]['published'],
            'Publication consistency')
    tags = [int(x['custody_note']) for x in tables['weekly.csv']]
    require(sum(x*y for x,y in zip(tags,tags[1:]))==1,'Both explicitly tagged')
    checked,all_paths = audit_paths(values)
    require(all_paths=={(x['metric'],int(x['cut'])):(int(x['lower']),int(x['upper']))
                        for x in tables['support.csv']},'Exact support bounds')
    for label,limits in report['rounded_shares'].items():
        low = max(k for (tag,k),(a,b) in all_paths.items() if label==tag and a>=0)
        high = min(k for (tag,k),(a,b) in all_paths.items() if label==tag and b<=0)
        require(limits==[low,high],'Conservative bracket')
    counts = Counter()
    floors = []
    positive = 0
    for a,b,rec in zip(values[:-1],values[1:],tables['changes.csv'],strict=True):
        u,t,d,s = [y-x for x,y in zip(a,b,strict=True)]
        sign = 1 if s>0 else -1
        require(sign*t>1 and sign*(u+t)>2,'The joint bucket aligns under rounding')
        floors.append(F(-sign*u-1,sign*t+1))
        shifts = (u,t,d,s,u+t)
        count = [x*s<0 for x in shifts]
        counts.update([label for label,valid in zip(m.NAMES,count,strict=True) if valid])
        positive += int(any(count))
        require(shifts==tuple(int(rec[k]) for k in m.NAMES) and
                int(rec['realloc_min'])==u-a[1] and int(rec['realloc_max'])==u+b[1],
                'Endpoint classification')
    require(dict(zip(m.NAMES,[counts[k] for k in m.NAMES],strict=True))==report['opposite'] and
            positive==report['positive_offsets'],'Reported sign counts')
    target = int(anchors[0]['数值'])
    # An optimistic fixed x still needs x > each directional floor and
    # x <= at least one of the two monthly upper limits.
    cap = max(F(2*(target-a[0]+1),2*a[1]-1) for a in values[3:5])
    require(max(floors)>=cap and report['fixed']['monthly_joint']=='excluded','No common fraction')
    require(min(z[0] for z in values[3:5])+1<=target<=max(z[0] for z in values[3:5])-1 and
            min(z[0]+z[1] for z in values[3:5])>target+1.5,'No extrapolation from the month')
    require(max(2*z[0]+1 for z in values)<min(2*z[0]+2*z[1]-2 for z in values) and
            report['variable']=={'constant_possible':True,'ambiguous_links':7},'Nonempty common level')
    require(report['fixed']==dict(aligned=[7,7,7],monthly_joint='excluded',
            plant_inside=True,combined_possible=False),'Rounding-robust fixed rule')
    print(v,checked,'shared rounding paths, all bounds verified')



class WeeklyTests(unittest.TestCase):
    def test_additivity(self):
        z = m.changes((5,4,3,12),(2,9,6,17))
        self.assertEqual(z,(-3,5,3,5,2))
        self.assertEqual(m.variation(z),(11,6,0))
        self.assertEqual(m.variation((3,4,-5,2,7)),(12,0,10))
        with self.assertRaises(ValueError):
            m.changes((5,4,3,12),(2,9,6,18))

    def test_joint_rounding(self):
        levels = [(100,100,100,300),(90,130,95,315),(105,100,100,305)]
        edges = m.paths(levels)
        self.assertEqual(len(m.CORNERS),6)
        for tag,cut in product(('cancel','within'),(0,40,85)):
            obj = []
            for i,j,k in product(range(6),repeat=3):
                g,p,r = [x+y for x,y in zip(edges[0][i][j],edges[1][j][k],strict=True)]
                obj.append(100*(p+r)-cut*g if tag=='cancel' else 100*p-cut*(p+r))
            self.assertEqual(m.extrema(edges,tag,cut),(min(obj),max(obj)))
        with self.assertRaises(ValueError):
            m.paths([levels[0],levels[0]])

    def test_shared_reallocation(self):
        self.assertEqual(m.dynamic([(20,20),(25,20),(30,20)]),
                         dict(ambiguous_links=2,constant_possible=True))
        # Pairwise overlap does not suffice for a constant trajectory.
        self.assertEqual(m.dynamic([(20,20),(33,20),(45,20)]),
                         dict(ambiguous_links=2,constant_possible=False))
        self.assertEqual(m.dynamic([(20,20),(50,20)])['ambiguous_links'],0)

    def test_coupled_screen(self):
        x = [(20+10*i,10+10*i,30+3*i,60+23*i) for i in range(5)]
        self.assertEqual(m.check_fixed(x,55)[0]['monthly_joint'],'guaranteed')
        y = [(100-5*i,10+10*i,20+3*i,130+8*i) for i in range(5)]
        z,checks = m.check_fixed(y,82)
        self.assertEqual(z,dict(aligned=[4,4,4],monthly_joint='excluded',
                                plant_inside=True,combined_possible=False))
        self.assertTrue(any(a['fraction']=='1/2' and a['aligned']==0 for a in checks))

    def test_release(self):
        report = m.validate(read(m.OUT))
        extra = deepcopy(report)
        extra['weekly.csv'] = []
        with self.assertRaises(ValueError):
            m.validate(extra)
        moved = deepcopy(report)
        moved['rounded_shares']['within'][0] += 1
        with self.assertRaises(ValueError):
            m.validate(moved)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    opts = parser.parse_args()
    audit(opts.study,opts.version,opts.dest)
