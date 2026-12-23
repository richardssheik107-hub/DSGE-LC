"""Check the 120-date experiment without selecting paths or retraining the policy."""
import gzip
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import long_rule as lm
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests.test_lc_high_read import euler, near


GROUPS = ('paired','fresh','additional')
SEEDS = {'paired':(202612232033,202612232061),'fresh':(202612232051,202612232062)}
OPENING = (1,16,256,4096,512)
CHECKS = (3,5,9,10,17,18,19,20,59,60,119)


def innovations(group):
    if group=='additional':
        return np.random.default_rng(202612232141).integers(16,size=(16,120))
    return np.concatenate([np.random.default_rng(k).integers(16,size=(16,60))
                           for k in SEEDS[group]],axis=1)


def gate(peak,slack,cash):
    return peak<=1.e-8 and slack>0. and cash<=1.e-12


def group_stats(a,n):
    require(a['n']==n and 0<=a['bad']<=n and
            np.isfinite([a[k] for k in ('slack','peak','cash','bonds','stock','futures')]).all() and
            all(0.<=a[k]<=a['peak'] for k in ('cash','bonds','stock','futures')) and
            (a['bad']==0)==gate(a['peak'],a['slack'],a['cash']),'Original tolerances')


def verify(key,v):
    check_hashes(v,lm.FILES)
    require(v['plan']==lm.PLAN and v['group']==key and key in GROUPS,'Group')
    require(v['tape']==innovations(key).tolist(),'Innovation history')
    require(len(bytes.fromhex(v['nodes']))==len(bytes.fromhex(v['fit']))==32,'Fingerprints')
    require(('tree' in v)==(key=='additional'),'Common tree recorded once')
    if 'tree' in v:
        require(list(v['tree'])==list('01234'),'Opening support')
        for t,n in enumerate(OPENING):
            group_stats(v['tree'][str(t)],n)
    require(list(v['dated'])==[str(t) for t in range(3,120)],'Date order')
    first = v['first']
    require(len(first)==16 and all(t is None or t in range(3,120) for t in first),'First date')
    require(v['complete']==first.count(None) and
            v['first60']==sum(t is None or t>=60 for t in first),'Path counts')
    for k,a in v['dated'].items():
        group_stats(a,16)
        t = int(k)
        require(first.count(t)<=a['bad']<=sum(j is not None and j<=t for j in first),
                'Earliest failure')
    return v


def policy_files(root):
    """Verify the fitted correction, dates, opening tree and archives used in fitting."""
    old = root/'过渡A'
    tail = root/'远期拓展A'
    src = root/'宽域A'
    fit = read(src/'fit.json')
    check_hashes(fit,lm.FILES)
    p = read(lm.br.OUT)['A']
    require(fit['plan']==lm.PLAN and fit['rule']==digest(src/'bridge.npz') and
            fit['parent']==p['fit']==digest(old/'fit.json') and
            fit['terminal']==digest(tail/'fit.json'),'Lineage')
    require(max(fit['norm']['raw'])<1.e-11 and max(fit['norm']['scaled'])<3.e-9,
            'Opening numerical solve')
    require(fit['boundary']['n']==16384 and set(fit['log'])==set(map(str,range(3,20))),
            'Transition training')
    original = read(old/'fit.json')
    require(digest(old/'plan.json')==p['design'],'Original design')
    for t in range(3,20):
        require(digest(old/f'rule{t}.npz')==original[str(t)]['rule'],'Original date')
    with np.load(src/'bridge.npz',allow_pickle=False) as d:
        require(d['layers'].shape==(73,26) and np.isfinite(d['layers']).all(),'Opening')
        for t in range(3,20):
            for name,shape in [('center',(23,)),('P',(23,16)),('beta',(442,26))]:
                x = d[f'{t}_{name}']
                require(x.shape==shape and np.isfinite(x).all(),'Dated correction')
            P = d[f'{t}_P']
            require(np.max(abs(P))<1.e5 and (t>=6 or not np.any(P[:,3*t:])),
                    'Predetermined coordinates')
    meta = read(tail/'fit.json')
    check_hashes(meta,lm.probe.wt.FILES)
    require(meta['plan']==lm.PLAN['terminal'] and meta['training']==digest(tail/'train.npz')
            and meta['correction']==digest(tail/'extra.npz'),'Stationary correction')
    with np.load(tail/'train.npz',allow_pickle=False) as a,np.load(tail/'extra.npz',allow_pickle=False) as b:
        require(np.array_equal(a['signs'],np.random.default_rng(202612232132).integers(16,size=(144,48))),
                'Independent training draws')
        for name,shape in [('states',(6912,27)),('X',(6912,23)),('Y',(6912,8,23)),('R',(6912,26))]:
            require(a[name].shape==shape and np.isfinite(a[name]).all(),'Training support')
        near(b['center'],a['X'].mean(0))
        require(b['P'].shape==(23,16) and b['beta'].shape==(442,24) and
                np.isfinite(b['P']).all() and np.isfinite(b['beta']).all(),'Terminal dimensions')
    return digest(src/'fit.json')


def linkage(t,draw,old,current):
    """Independently check the realized transition at and after the join, including 59 to 60."""
    x = np.array([a['x'] for a in current])
    require(x.shape==(16,27) and np.isfinite(x).all(),'Full state')
    near(x[:,0]-x[:,23],np.where(draw>=8,.0025,-.0025),1.e-13)
    near([a['basis'] for a in current],[a['current']['forward']-a['current']['spot'] for a in current])
    near([a['premium'] for a in current],[a['forecast']-a['current']['forward'] for a in current])
    if t>19:
        for j,k in ((4,'q'),(16,'forward'),(18,'inv')):
            near(x[:,j],[a['current'][k] for a in old])
        near(x[:,24],[a['x'][0]-a['x'][23] for a in old],1.e-13)
        near(x[:,7],[a['x'][8] for a in old])


def recount(stream,tag,t,group,n):
    """Recover all summary statistics from absolute native residuals, including failures."""
    floor,largest = np.inf,(-1.,'')
    maxima = dict(cash=0.,bonds=0.,stock=0.,futures=0.)
    failed = []
    records = []
    for i in range(n):
        item = json.loads(next(stream))
        require((item['tag'],item['t'],item['index'])==(tag,t,i),'Missing or reordered row')
        a = item['result']
        raw = a['raw']
        require(np.isfinite([*raw.values(),a['floor'],a['settlement']]).all() and
                a['settlement']==raw['settlement'] and abs(raw['innovation'])<1.e-12,
                'Raw support or settlement')
        top = max((abs(v),k) for k,v in raw.items())
        require(a['peak']==top[0]==abs(raw[a['binding']]),'Reported peak')
        largest = max(largest,top)
        floor = min(floor,a['floor'])
        maxima['cash'] = max(maxima['cash'],a['settlement'])
        maxima['stock'] = max(maxima['stock'],abs(raw['stock_interior']))
        for name,prefix,size in [('bonds','E35.',15),('futures','E22.',3)]:
            r = [abs(v) for k,v in raw.items() if k.startswith(prefix)]
            require(len(r)==size,'Equation family')
            maxima[name] = max(maxima[name],max(r))
        bad = not gate(top[0],a['floor'],a['settlement'])
        failed.append(bad)
        require(('x' in item)==bad,'Failure record')
        if bad:
            require(len(item['x'])==27 and np.isfinite(item['x']).all(),'Failed state')
        if tag=='paths' and t>=19:
            require((not bad or item['x']==a['x']) and len(a['branch_floor'])==len(a['branch_ledger'])==16,
                    'Failure and 16 child ledgers')
            require(a['floor']<=min(a['branch_floor']) and
                    max(a['branch_ledger'])==raw['child_ledger'],'Child checks')
            records.append(a)
    require(group==dict(n=n,bad=sum(failed),peak=largest[0],worst=largest[1],slack=floor,**maxima),
            'Aggregate mismatch at '+tag+' '+str(t))
    return failed,records


def check_visits(v,failed):
    first = [next((t for t in range(3,120) if row[t]),None) for row in failed]
    require(v['first']==first and v['complete']==int((~failed.any(1)).sum()) and
            v['first60']==int((~failed[:,:60].any(1)).sum()),'Actual first failure and survivors')


def archive(root,key,signature):
    folder = root/('宽域检查'+key)
    v = verify(key,read(folder/'audit.json'))
    file = folder/'nodes.jsonl.gz'
    require(v['nodes']==digest(file) and v['fit']==signature,'Node or policy digest')
    failed = np.zeros((16,120),bool)
    draws = innovations(key)
    with gzip.open(file,'rt',encoding='utf8') as stream:
        if key=='additional':
            for t,n in enumerate(OPENING):
                recount(stream,'tree' if t<4 else 'sample',t,v['tree'][str(t)],n)
        old = []
        for t in range(3,120):
            failed[:,t],day = recount(stream,'paths',t,v['dated'][str(t)],16)
            if t>=19:
                linkage(t,draws[:,t-1],old,day)
            old = day
        require(not stream.readline(),'Trailing record')
    check_visits(v,failed)
    return v


def local(root):
    """No dependency on lm.OUT. Return only the original verified public summaries."""
    root = Path(root)
    signature = policy_files(root)
    return {k:archive(root,k,signature) for k in GROUPS}


def replay(root):
    """Optional more expensive check. Replay tape zero for every cohort and selected full FOCs."""
    records = local(root)
    p = lm.Wider(root.parent,root)
    m = p.m
    layers = p.restore(root,root/'宽域A')
    for key,v in records.items():
        rows = {}
        with gzip.open(root/('宽域检查'+key)/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
            for line in stream:
                a = json.loads(line)
                if a['tag']=='paths' and a['index']==0:
                    rows[a['t']] = a
        tape = v['tape'][0]
        x = m.base[None].copy()
        x[0,:4] += m.eps[0]*m.p.shock_scales
        x[0,18] += .5*m.c0.q
        ix = 0
        for t in range(3):
            z = lm.lr.wp.operating(m,x,layers[t][ix:ix+1])
            x = m.successors(x,z)[:,tape[t]]
            ix = ix*8+tape[t]//2
        for t in range(3,120):
            r = rows[t]['result']
            if 'x' in rows[t]:
                near(x[0],rows[t]['x'],2.e-10)
            if t>=19:
                near(x[0],r['x'],2.e-10)
            z = p.decide(t,x) if t<20 else p.stationary(x)
            y = m.successors(x,z)[0]
            near(z['forward'][0]-z['spot'][0],r['basis'],2.e-11)
            if t in CHECKS:
                g = p.decide(t+1,y,pairs=False) if t<19 else p.stationary(y)
                near(g['spot'].mean(),r['forecast'],2.e-11)
                for name,value in euler(m,x,z,g).items():
                    near(value[0],r['raw'][name],2.e-11)
            x = y[tape[t]:tape[t]+1]
        print(key,'path zero and',len(CHECKS),'unmerged branch sets checked',flush=True)


class LongRule(unittest.TestCase):
    def test_seeds_and_horizon(self):
        self.assertEqual(lm.PLAN['groups'],list(GROUPS))
        self.assertEqual((lm.PLAN['paths'],lm.PLAN['months']),(16,120))
        self.assertEqual(lm.lr.PLAN['depth'],[min(max(t-4,0),3,20-t) for t in range(20)])
        for k in GROUPS:
            np.testing.assert_array_equal(lm.tapes(k),innovations(k))
        self.assertEqual(np.unique(np.vstack([innovations(k) for k in GROUPS]),axis=0).shape,(48,120))

    def test_gates_and_failures(self):
        self.assertTrue(gate(1.e-8,1.e-12,1.e-12))
        self.assertFalse(gate(1.01e-8,1.,0.))
        self.assertFalse(gate(0.,1.,1.01e-12))
        self.assertFalse(gate(0.,0.,0.))
        failed = np.zeros((16,120),bool)
        failed[2,[59,60,119]] = True
        failed[7,60] = True
        v = dict(first=[None]*16,first60=15,complete=14)
        v['first'][2],v['first'][7] = 59,60
        check_visits(v,failed)
        failed[1,119] = True
        with self.assertRaises(ValueError):
            check_visits(v,failed)

    def test_archives(self):
        all_groups = read(lm.OUT)
        self.assertEqual(set(all_groups),set(GROUPS))
        self.assertEqual(len({v['fit'] for v in all_groups.values()}),1)
        for key in GROUPS:
            verify(key,all_groups[key])


if __name__=='__main__':
    if '--local' in sys.argv:
        require(local(Path(sys.argv[-1]))==read(lm.OUT),'Public summaries')
        print('All three archives agree.')
    elif '--replay' in sys.argv:
        replay(Path(sys.argv[-1]))
    else:
        unittest.main()
