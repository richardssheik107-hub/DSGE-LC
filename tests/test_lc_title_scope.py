"""Published tests plus an independent daily LP using the original local survey extracts."""
import argparse
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, vstack

from scripts.lc_evidence import title_scope as ts
from scripts.lc_evidence.record import digest, read, require, rows


class TitleScope(unittest.TestCase):
    def test_dates(self):
        fields=('2025年11月2025年10月客户6999.13884.19碳酸锂60吨'
                '2025年11月27日2025年12月3日自提2025/11/27合计')
        q=ts.date_summary(ts.parse_orders(fields))
        self.assertEqual((q['spans'],q['same_day_payment'],q['weighted']),(1,1,6.0))
        self.assertEqual(q['mismatch'],[0,1,0])

    def test_heterogeneous_cutoffs(self):
        # Observe A before it ships, B after it makes a new unit.
        # The mixed report can exceed all four common-date snapshots.
        levels=np.array([[1.,0.],[0.,0.],[0.,1.],[0.,1.]])
        x=levels[0,0]+levels[-1,1]
        self.assertGreater(x,levels.sum(1).max())
        self.assertEqual(x,levels[0].sum()+1.)
        self.assertEqual(levels[1,0]+levels[0,1],levels[-1].sum()-1.)

    def test_replay(self):
        v=ts.validate(read(ts.OUT))
        for j,n in [('-1',4),('0',4),('1',6)]:
            r=v['matches'][j]['range']
            self.assertEqual([r[k]['unmatched'] for k in ts.PLAN['grid']],[n,n])
            self.assertGreater(r['raw']['distance'],.159)
        self.assertGreater(v['matches']['1']['range']['raw']['distance'],
                           v['matches']['1']['range']['raw']['single'])
        self.assertEqual(v['company']['orders']['same_day_payment'],14)

    def test_reject_edits(self):
        v=read(ts.OUT)
        v['matches']['0']['range']['raw']['distance']=.9
        with self.assertRaises(ValueError):
            ts.validate(v)
        v=read(ts.OUT)
        del v['source']['monthly.html']
        with self.assertRaises(ValueError):
            ts.validate(v)


def daily(panel,stock,vol,dates,offset,clock,mode):
    # Daily nonnegative output, dispatch and inventory. No compressed calendar.
    start=date.fromisoformat(panel[0]['month']+'-01')-timedelta(days=1)
    end=ts.pb.end(panel[-1]['month'])
    n=(end-start).days
    dim=3*n+2
    equal=lil_matrix((n,dim))
    for j in range(n):
        equal[j,j]=-1.
        equal[j,n+j]=1.
        equal[j,2*n+j]=-1.
        equal[j,2*n+j+1]=1.
    def at(day):
        return (day-start).days
    scale=sum(float(r['book_volume']) for r in panel)/len(panel)
    unit=np.eye(1,dim,dim-1)[0]
    lim=[]
    rhs=[]
    def band(index,low,high):
        row=lil_matrix((1,dim))
        row[0,index]=1.
        lim.extend([row,-row])
        rhs.extend([high/scale,-low/scale])
    for d,v in stock.items():
        j=at(d)+offset
        if 0<j<=n:
            band(2*n+j,v-.5,v+.5)
    days=sorted(vol)
    for before,d in zip(days,days[1:]):
        if (d-before).days==7 and before>=start and d<=end:
            band(slice(at(before),at(d)),vol[d]-.5,vol[d]+.5)
    table={}
    for r in panel:
        k=r['month']
        left=at(date.fromisoformat(k+'-01'))-1
        right=at(ts.pb.end(k))
        q=float(r['book_volume'])
        band(slice(left,right),q-.5,q+.5)
        table[k]=r
    for d,v in dates.items():
        t=table[d.isoformat()[:7]]
        a,b=v-50.,v+50.
        if mode=='output':
            q,h,m=[float(t[k]) for k in ('volume','half','book_volume')]
            a,b=a*(m-.5)/(q+h),b*(m+.5)/(q-h)
        left,right=(at(d)-3,at(d)) if clock=='range' else (at(d)-int(clock),)*2
        # Mixed readings bounded by closing stock minus all new production,
        # and closing stock plus all departing shipments (by flow conservation).
        pair=lil_matrix((2,dim))
        pair[0,2*n+right]=1.
        pair[1,2*n+right]=-1.
        if left<right:
            pair[0,left:right]=-1.
            pair[1,n+left:n+right]=-1.
        pair[:,-1]=-1.
        lim.append(pair)
        rhs.extend([b/scale,-a/scale])
    sol=linprog(unit,vstack(lim).tocsr(),rhs,equal.tocsr(),np.zeros(n),method='highs-ipm',
                options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    require(sol.success,sol.message)
    return sol.fun


def local(base,src,folder):
    v=ts.validate(read(ts.OUT))
    require(read(folder/'audit.json')==v and ts.archive(src)==v['source'],'Frozen records')
    for k,h in v['local_sha256'].items():
        require(digest(folder/k)==h,'Local hash')
    raw=rows(folder/'surveys.csv')
    visits={date.fromisoformat(t['day']):int(t['up']) for t in raw}
    require(len(visits)==6 and ts.public_week(src)[1]==visits and ts.company(src)[1]==v['company'],
            'Originals')
    panel,stock,vol=ts.pb.load(base)
    errs=[]
    for off,series in v['matches'].items():
        for clock,pair in series.items():
            for mode,r in pair.items():
                a=daily(panel,stock,vol,visits,int(off),clock,mode)
                errs.append(abs(r['distance']-a))
    require(len(errs)==24 and max(errs)<1.e-7,'Independent audit mismatch')
    print('Daily LP',len(errs),'max discrepancy',max(errs))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',type=Path,nargs=3,required=True)
    local(*p.parse_args().local)
