"""Independent check of the dated charts and the leave-spodumene-out intervals.

--local BASE SRC OUT uses a second PDF engine (PDFium) on the visible columns.
No remote requests, plots or model solves.
"""
from copy import deepcopy
import ctypes
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_denominator as sd
from scripts.lc_evidence.record import digest, mapped, months, read, require, rows


def near(x,y,tol=1.e-10):
    np.testing.assert_allclose(x,y,rtol=0.,atol=tol,equal_nan=False)


def public(v):
    sd.validate(v)
    reg = read(sd.REG)
    p = v['plan']
    require(p['period']==['2024-02','2026-06'] and p['target']==['2025-09','2026-06'] and
            p['unit'].startswith('physical tonnes') and p['point']==[.12,.5] and
            p['tonne']==p['pp']==p['stack_point']==.5 and p['table']=='th0723',
            'Calendar and units')
    require(len(reg['unavailable'])==4 and all(a['status'] in (403,404) for a in reg['unavailable'])
            and len(reg['public_files'])==6,'Source ledger')
    for name,entry in reg['public_files'].items():
        require(entry['status']==200 and entry['url'].startswith('https://') and
                len(bytes.fromhex(entry['sha256']))==32,'Original '+name)
    require(v['rate_mismatches']==[0,18] and v['joint_point']==['2025-07','2025-08'] and
            .12<v['min_joint_radius']<.50 and v['overlap_54c']['huatai_matches']==[15,15] and
            v['overlap_54c']['tonghui_matches']==12,'Historical overlap and unresolved observations')
    for change in v['vintages']:
        require(change['overlaps']==34 and
                set(change['different']+change['different_rate'])<={'2026-10'},'Retain revisions')
    x,y = v['checks']
    require(x['missing_joint']==x['missing_three']==['2025-08'] and
            y['missing_joint']==y['missing_three']==[],'Tight and wide checks')
    for c in (x,y):
        require(c['primary']==29 and c['all_products']==0 and c['stack_matches']==[17,17],
                'National rate scope')
        for k,results in c['clocks'].items():
            require(results['twelve_equal']['ordered'] and not results['calendar']['ordered'] and
                    all(1<=r['blocks']<=29 and 0<=r['up']+r['down']<=28 for r in results.values()),
                    'Duration hypothesis')
            for j,t in enumerate(c['paired'][k]):
                require(t['first']==['2025-08','2025-09'][j] and t['higher']==10 and
                        0<t['min_growth'] and t['capacity'][0]>0,'Matched dates')
    for k in ('sc','primary'):
        for a,b in zip(x['paired'][k],y['paired'][k],strict=True):
            require(b['capacity'][0]<=a['capacity'][0]<=a['capacity'][1]<=b['capacity'][1],
                    'Nested intervals')
            near(a['change'],b['change'])
    for name in ['monthly','charts','stack','scope','pairs']:
        require(len(bytes.fromhex(v['local_sha256'][name+'.csv']))==32,'Local ledger')
    return v


def vertices(obj):
    from pypdfium2 import raw
    x,y = ctypes.c_float(),ctypes.c_float()
    values = []
    for j in range(raw.FPDFPath_CountSegments(obj)):
        s = raw.FPDFPath_GetPathSegment(obj,j)
        require(raw.FPDFPathSegment_GetPoint(s,ctypes.byref(x),ctypes.byref(y)),'PDF point')
        values.append((x.value,y.value))
    return np.asarray(values)


def chart_values(page,n,kind):
    """Use the lower-left PDF coordinate system; recover line centers via normal offsets."""
    from pypdfium2 import raw
    objects = [o for o in page.get_objects() if o.type==raw.FPDF_PAGEOBJ_PATH]
    coords = np.array([o.get_bounds() for o in objects])
    x,y,x1,y1 = coords.T
    # Horizontal grid lines are in one path, zero line is separate.
    top, = coords[(x>520)&(x1-x>189)&(y>120)&(y<130)&(y1>190)]
    zero, = coords[(x>520)&(x1-x>189)&(y>106)&(y<112)&(y1-y<1)]
    base = (zero[1]+zero[3])/2
    height = top[3]-(zero[3]-zero[1])/2-base
    bars = coords[(x>top[0])&(x1<top[2])&(x1-x<2)&(abs(y-base)<.01)&(y1-y>20)]
    require(len(bars)==n,'Visible dates including last tick')
    centers = (bars[:,0]+bars[:,2])/2
    amounts = (bars[:,3]-base)*[200000,60000][kind]/height
    lines = []
    for obj in objects:
        left,_,_,upper = obj.get_bounds()
        if left<480 or upper>210 or raw.FPDFPath_CountSegments(obj)<100:
            continue
        points = vertices(obj)
        edge = np.diff(points,axis=0)
        ids = np.flatnonzero(edge[:,0]>4.)
        # Offset the upper edge by half the stroke width along its normal.
        dx,dy = edge[ids].T
        shift = 1.125*np.column_stack([-dy,dx])/np.hypot(dx,dy)[:,None]
        axis = np.vstack([points[ids]+shift,points[ids[-1]+1]+shift[-1]])[-n:]
        near(axis[:,0],centers,.002)
        lines.append((page.get_height()-axis[:,1]-base)*[100,140][kind]/height-[20,40][kind])
    require(len(lines)==2,'Growth and operating rate')
    return amounts,*lines


def charts(raw,chart,stacks):
    import pypdfium2 as pdf
    from pypdfium2 import raw as lib
    files = read(sd.REG)['public_files']
    require(len(chart)==103 and len(stacks)==25,'Whole chart lengths')
    for key in ['EA20261107','EA20261128','EA20261221']:
        ref = files[key]
        rows0 = [r for r in chart if r['issue']==ref['issue']]
        require([r['month'] for r in rows0]==months('2024-01',ref['end']) and
                digest(raw/ref['name'])==ref['sha256'],'Vintage dates')
        with pdf.PdfDocument(raw/ref['name']) as doc:
            for k,col in enumerate(['primary','hydroxide']):
                amounts,change,rate = chart_values(doc[10+2*k],len(rows0),k)
                near(amounts,[float(r[col]) for r in rows0],.15)
                near(change,[float(r[col+'_yoy']) for r in rows0],.005)
                near(rate,[float(r[col+'_rate']) for r in rows0],.005)
                near(change[12:],100*(amounts[12:]/amounts[:-12]-1),.01)
    # The four ZC stacks are four PDF paths of 25 rectangles apiece. Use
    # their common local coordinates; no page scaling or legend extrapolation.
    with pdf.PdfDocument(raw/'ZC20250710.pdf') as doc:
        page = doc[3]
        blocks = []
        for o in page.get_objects():
            if o.type!=lib.FPDF_PAGEOBJ_PATH:
                continue
            if lib.FPDFPath_CountSegments(o)==125:
                blocks.append(np.ptp(vertices(o)[:,1].reshape(25,5),axis=1))
            if len(blocks)==4 and lib.FPDFPath_CountSegments(o)==20:
                axis = np.ptp(vertices(o)[:,1])
                break
        require(len(blocks)==4,'Four layers')
        for k,layer in zip(('recycle','sc','mica','unlabelled'),blocks,strict=True):
            near(layer*180000/axis,[float(r[k]) for r in stacks],.05)


def feasible(q,u,rate,low,high):
    """Independent piecewise-linear feasibility test; no linear solver.

    At fixed aggregate output, allocate the uncertain tonnes to the highest
    rates first to minimize capacity, and the lowest rates first to maximize.
    Only knots and the crossings of each pair of bounds need be tested.
    """
    def bounds(g):
        extra = np.clip(g+1.5-np.arange(3),0.,1.)
        out = []
        for e in (.005,-.005):
            w = 1/(u+e)
            order = np.argsort(w)
            if e<0:
                order = order[::-1]
            out.append((q-.5)@w+extra@w[order])
        return np.array([out[0],(q.sum()+g)/(rate+.005),low])[:,None]-np.array(
            [out[1],(q.sum()+g)/(rate-.005),high])[None,:]
    for left,right in [(-1,-.5),(-.5,.5),(.5,1)]:
        a,b = bounds(left).ravel(),bounds(right).ravel()
        if ((a>0)&(b>0)).any():
            continue
        l,r = 0.,1.
        for x,y in zip(a,b,strict=True):
            if x>0:
                l = max(l,x/(x-y))
            if y>0:
                r = min(r,x/(x-y))
        if l<=r+1.e-12:
            return True
    return False


def minimum_blocks(lo,hi):
    # Dynamic programming, independent of the greedy cut dates.
    seq = [0]
    for i in range(1,len(lo)+1):
        seq.append(1+min(seq[k] for k in range(i) if max(lo[k:i])<=min(hi[k:i])))
    return seq[-1]


def local(base,src,out):
    v = public(read(out/'audit.json'))
    if sd.OUT.is_file():
        require(read(sd.OUT)==v,'Published report')
    def private(key):
        return rows(out/(key+'.csv'),v['local_sha256'][key+'.csv'])
    a,c,b,detail,pairs = map(private,['monthly','charts','stack','scope','pairs'])
    require(len(a)==29 and len(detail)==58 and len(pairs)==44 and
            [r['month'] for r in a]==months('2024-02','2026-06'),'No missing dates')
    charts(src/'原件',c,b)
    table = base/'改期与市场_20261225/产量延续A/核验/vintages.csv'
    levels = mapped([r for r in rows(table,read(sd.pf.OUT)['local_sha256']['vintages.csv'])
                     if r['source']=='th0723'],'month')
    chart = mapped([r for r in c if r['issue']=='2026-11-27'],'month')
    direct = mapped(b,'month')
    for r in a:
        d = r['month']
        require(r['primary']==chart[d]['primary'] and r['hydroxide']==chart[d]['hydroxide'] and
                r['primary_rate']==r['primary_rate_th'] and
                int(r['hydroxide_rate'])==round(float(chart[d]['hydroxide_rate'])) and
                r['sc_direct']==direct.get(d,{}).get('sc',''),'Direct monthly input')
    for check,tail in zip(v['checks'],('','_wide'),strict=True):
        point = check['point']
        audit = mapped([r for r in detail if float(r['point'])==point],'month')
        for row in a:
            d = row['month']
            z = levels[d]
            q,u = np.array([[float(z[k+s]) for k in ('sc','mica','salt')] for s in ('','_rate')])
            u /= 100
            low,high = (float(row['primary_'+k+tail]) for k in ('low','high'))
            near([low,high],float(row['primary'])+np.array([-1.,1.])*2*point*200000/83.686,1.e-7)
            require(feasible(q,u,int(row['primary_rate'])/100,low,high)==
                    bool(int(audit[d]['agrees_joint'])),'Shared total '+d)
            vals = [cap-(q[1]+d1*.5)/(u[1]+e1*.005)-(q[2]+d2*.5)/(u[2]+e2*.005)
                    for cap in (low,high) for d1,e1,d2,e2 in product((-1,1),repeat=4)]
            near([min(vals),max(vals)],[float(row['sc_'+k+tail]) for k in ('low','high')])
        for k in ('sc','primary'):
            lo,hi = [np.array([float(r[k+'_'+name+tail]) for r in a]) for name in ('low','high')]
            check_k = check['clocks'][k]
            dates = np.array([r['month'] for r in a],dtype='datetime64[M]')
            days = ((dates+1).astype('datetime64[D]')-dates.astype('datetime64[D]')).astype(float)
            years = dates.astype('datetime64[Y]')
            lengths = ((years+1).astype('datetime64[D]')-years.astype('datetime64[D]')).astype(float)
            for clock,f in [('twelve_equal',12.),('calendar',lengths/days)]:
                require(minimum_blocks(lo*f,hi*f)==check_k[clock]['blocks'] and
                        (np.maximum.accumulate(lo*f)<=hi*f).all()==check_k[clock]['ordered'],
                        'Timing '+k)
            sample = [p for p in pairs if float(p['point'])==point and p['group']==k]
            for j,r in enumerate(sample):
                m,n = r['early'],r['late']
                col = 'q' if k=='primary' else 'sc'
                q0,q1 = float(levels[m][col]),float(levels[n][col])
                i = j+6
                require(m==a[i]['month'] and n==a[i+12]['month'],'Matched pair')
                # Independent identity: quantity change minus the utilization term.
                effect = [q1-q0-.5*(x+y)*(q1/y-q0/x) for x in (lo[i],hi[i])
                          for y in (lo[i+12],hi[i+12])]
                near([min(effect),max(effect)],[float(r['capacity_low']),float(r['capacity_high'])])
            for j,window in enumerate(check['paired'][k]):
                selection = sample[j:j+10]
                den = sum(float(levels[p['early']]['q']) for p in selection)
                near(window['capacity'],[sum(float(p[t]) for p in selection)/den
                                         for t in ('capacity_low','capacity_high')])
    print('Checked 3 editions, 206 capacity columns, 100 stack segments, 29 months, 44 paired bounds.')


class Denominator(unittest.TestCase):
    def test_public(self):
        public(read(sd.OUT))

    def test_mutations(self):
        for key in ('date','match','gap','clock','quantity'):
            v = deepcopy(read(sd.OUT))
            c = v['checks'][0]
            if key=='date':
                v['plan']['target'][0]='2025-08'
            if key=='match':
                v['rate_mismatches'][0]=1
            if key=='gap':
                c['missing_joint']=[]
            if key=='clock':
                c['clocks']['primary']['calendar']['ordered']=True
            if key=='quantity':
                c['all_products']=29
            with self.subTest(key=key),self.assertRaises(ValueError):
                public(v)

    def test_feasible(self):
        q = np.array([10.,40.,21.])
        u = np.array([.75,.45,.30])
        for v in (.41,.43,.50):
            l,h = sd.span_joint(q,u,v)
            for a,b in [(159.,170.),(163.,164.),(171.,200.)]:
                self.assertEqual(feasible(q,u,v,a,b),max(a,l)<=min(b,h))

    def test_holdout(self):
        q,u = np.array([[20.,40.]]),np.array([[.4,.5]])
        lo,hi = sd.residual_capacity(np.array([190.]),2.,q,u)
        self.assertLess(lo[0],60.)
        self.assertGreater(hi[0],60.)
        with self.assertRaises(ValueError):
            sd.residual_capacity(np.array([190.]),2.,np.c_[q,1.],np.c_[u,.7])

    def test_clock(self):
        a = np.array([4.,6.,5.,7.])
        b = np.array([7.,7.,5.5,9.])
        r = sd.timing(a,b)
        self.assertEqual(minimum_blocks(a,b),r['blocks'])
        self.assertFalse(r['ordered'])
        self.assertEqual(r['down'],1)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
