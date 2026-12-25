"""#403. Portable boundary tests and an authorized state- and date-based reconstruction."""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_offtake as src
from scripts.lc_evidence.record import check_hashes, digest, months, read, require, rows


class OfftakeTests(unittest.TestCase):
    def test_interval(self):
        a = dict(label='2024-01-27', lag=4, q=310.)
        b = dict(label='2024-02-28', lag=1, q=29.)
        self.assertAlmostEqual(src.interval(a, b, 'q'), 68.)
        b['lag'] = 0
        with self.assertRaises(ValueError):
            src.interval(a, b, 'q')

    def test_delivery_and_reservation(self):
        m = SimpleNamespace(ns=27, npositive=24, positive_anchor=np.ones(24), qref=1.,
                            e=.25, late=.25, tau=.5, p=SimpleNamespace(inventory_survival=.98))
        x, v = np.zeros((1, 27)), np.zeros((1, 24))
        x[0, [5, 18, 19]], v[0, 2] = [.4, .1, .3], np.log(.4)
        y = src.physical(m, x, v)
        self.assertEqual(y['free'][0], 0.)
        self.assertAlmostEqual(y['protected'][0], .1/.98)
        self.assertAlmostEqual(y['client'][0], .05/.98)
        self.assertAlmostEqual(y['invoice'][0], 1.098)
        self.assertAlmostEqual(y['shipment'][0], 1.098+.075-.1/.98)
        self.assertAlmostEqual(y['shipment'][0], y['flexible'][0]+.3)
        a, b = (src.moments(y, y, lossy=w)[0] for w in (True,False))
        self.assertAlmostEqual(b[4]-a[4], .02*(.1+.075/.98))
        self.assertAlmostEqual(b[2], 0.)
        self.assertAlmostEqual(b[3], a[3])

    def test_identity_has_signed_cross_terms(self):
        x, y = np.zeros((2, 8)), np.zeros((2, 8))
        y[:, :4] = [-1., -2., 0., 1.]
        self.assertEqual(src.decomposition(x, y)['shares'], [-1., 2., 0.])
        self.assertIsNone(src.decomposition(y, y)['shares'])
        y[0, 3] = 0.
        with self.assertRaises(ValueError):
            src.decomposition(x, y)

    def test_public(self):
        a = read(src.OUT)
        check_hashes(a, src.FILES)
        self.assertEqual(a['plan'], read(src.DOC))
        self.assertEqual((a['score_rows'], a['alternative']['n']), (2880, 288))
        self.assertEqual((a['period']['groups']['all']['n'], a['paired']['groups']['all']['n']), (16,14))
        self.assertEqual(a['paired']['groups']['high']['n'], 0)
        self.assertLess(max(a['original_error'], a['receipts_error']), 1.e-10)
        for c in a['comparisons'].values():
            for group in c.values():
                self.assertEqual(group['n'], 12)
                block = group['intervals']
                self.assertTrue(sum(block['share_'+k][0] for k in src.KEYS[:3]) <= 1.+1.e-9)
                self.assertTrue(sum(block['share_'+k][-1] for k in src.KEYS[:3]) >= 1.-1.e-9)
        self.assertEqual(a['comparisons']['primary']['all']['intervals']['ratio_above'][-1], 0.)
        self.assertEqual(a['comparisons']['primary']['draw']['intervals']['direction'][-1], 0.)


def close(x, y, tol=1.e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0.)


def independent_market(study, label, table, levels, links):
    live = study/'实据校核_20261225'
    panel = src.old.data.panel(study)
    issues = rows(live/('排产'+label)/'issues.csv', read(src.plan.OUT)['local_sha256']['issues.csv'])
    coverage = rows(live/('覆盖'+label)/'coverage.csv', read(src.cover.OUT)['local_sha256']['coverage.csv'])
    vintage = {z['target']:float(z['reported']) for z in issues}
    vintage['2024-06'] = float(issues[0]['prior'])
    prior = sorted(float(z['smelter_t'])/float(z['primary_t']) for z in coverage[:11])[5]
    require([r['month'] for r in levels]==months('2024-05','2025-09') and len(links)==16,
            'Calendar or joins')
    load = {}
    for row, survey, local in zip(panel, coverage[11:], levels, strict=True):
        key = row['month']
        q = float(survey['primary_t'])
        require(key == survey['month'] == local['month'] and row['label']==local['label'], 'Survey date')
        need = {k:row[k] for k in ('U','D','O','A','I','q')}
        need['T'] = row['U']+row['D']
        need.update(total=float(survey['total_t']), worksheet=float(survey['worksheet_t']),
                    available=float(survey['net_t'])+float(survey['worksheet_t']))
        if key in vintage:
            need['steel'] = vintage[key]
        else:
            require(key=='2024-05' and not local['steel'], 'Missing May bulletin')
        close([float(local[v]) for v in need], list(need.values()), 1.e-7)
        close(q, sum(float(local[k]) for k in ('sc','mica','salt')), 1.e-7)
        close(q+float(local['recycle']), need['total']+float(local['sum_gap']), 1.e-7)
        load[key] = need
    data = {}
    for name, (stage, flow, lossy, adjust) in src.DESIGN.items():
        book = [z for z in table if z['case']==name]
        previous = None
        arrays = []
        for a, b, snap, link in zip(panel[:-1], panel[1:], book, links, strict=True):
            start, end = [date.fromisoformat(u['label']) for u in (a,b)]
            beginning, ending = load[a['month']][stage], load[b['month']][stage]
            require(snap['month']==link['month']==b['month'] and snap['stage']==stage and snap['flow']==flow,
                    'Boundary indices')
            require(int(link['draw'])==int(b['U']<a['U']) and int(link['high'])==int(a['U']/a['q']>=prior),
                    'Unknown window classification')
            if adjust:
                day, q = start, 0.
                while day < end:
                    day += timedelta(days=1)
                    q += load[day.strftime('%Y-%m')][flow]/monthrange(day.year, day.month)[1]
            else:
                q = load[b['month']][flow]
            d = ending-beginning
            loss = beginning*(1.-.99**((end-start).days/30. if adjust else 1.)) if lossy else 0.
            x = q-d-loss
            close([float(snap[k]) for k in ('inflow','opening','closing','delta','loss_t','implied')],
                  [q,beginning,ending,d,loss,x], 1.e-7)
            if name=='availability':
                close(x, float(coverage[12+len(arrays)]['balance_t']), 1.e-7)
            if previous:
                lag, last = previous
                metric = [(q-lag)/lag, (x-lag)/lag, loss/lag, d/lag, x/q, (x-q)/lag,
                          (x-last)/lag, x/beginning]
                close([float(snap[k]) for k in src.KEYS], metric)
                arrays.append(metric)
            else:
                require(not snap['change'], 'Missing first growth')
                arrays.append(None)
            previous = q, x
        data[name] = np.array(arrays[2:])
    return panel, data



def from_successors(file, m):
    """Reconstruct goods via successor states, then independently compare the solver's demand."""
    periods = []
    for j in (3,4):
        x, v, children = file[f'x{j}'], file[f'v{j}'], file[f'x{j+1}']
        items = children[:, [4,18,19]].reshape(len(x),8,3)
        require(np.ptp(items, axis=1).max()<1.e-12, 'Any child recovers the same quantity')
        q, free, future_due = items[:,0].T
        s = m.p.inventory_survival
        old = x[:,18]+m.e*x[:,19]/s
        protected = m.e*future_due/s
        stock = free+protected
        xnew = q+s*old-stock
        paid = q+s*x[:,18]-free
        bond = v[:,24:26]
        z = m.recover(x, m.positive_anchor*np.exp(v[:,:24]), np.c_[bond, -bond.sum(1)])
        close(z['ds']+x[:,19], xnew)
        close(z['physical'], stock)
        close(z['earmarked']+z['client'], protected)
        close(z['toll'], m.tau*(protected+(1.-m.e)*x[:,19]))
        close(paid, z['ds']+z['toll']+(1.-m.tau)*(protected+(1.-m.e)*x[:,19]))
        periods.append(np.repeat(np.c_[q, old, stock, xnew, (1.-s)*old, paid,
                                          x[:,19], z['ds'], protected, s*(old-x[:,18])], 8**(4-j), axis=0))
    (p, _, before, prev, last_loss), (q, old, stock, new, loss, billed, due, flexible, saved, used) = (
        periods[0][:,:5].T, periods[1].T)
    close(old, before)
    designs = {}
    for lossy in (False,True):
        ship, last = (new,prev) if lossy else (new+loss,prev+last_loss)
        designs[lossy] = np.c_[(q-p)/p, (ship-p)/p, (loss*lossy)/p, (stock-before)/p,
                                ship/q, (ship-q)/p, (ship-last)/p, ship/before]
    return designs, np.c_[q, due, flexible, new, billed, saved, used]


def replay_row(r, observed, calculated):
    e = calculated-observed
    norm = np.linalg.norm(e[:,3])
    parts = [(e[:,3]*e[:,i]).sum()*sign/norm**2 for i,sign in enumerate((1.,-1.,-1.))]
    means = [float(r['mean_'+k]) for k in src.KEYS]
    rmse = [float(r['error_'+k]) for k in src.KEYS]
    projected = [float(r['share_'+k]) for k in src.KEYS[:3]]
    require(int(r['n'])==len(e) and int(r['direction'])==np.sum(observed[:,3]*calculated[:,3]>0.)
            and int(r['ratio_above'])==int((calculated[:,4]>1.).sum())
            and int(r['shipment_change_direction'])==np.sum(observed[:,6]*calculated[:,6]>0.),
            'Mismatch in direction')
    return max(abs(np.array(projected)-parts).max(), abs(means-calculated.mean(0)).max(),
               abs(rmse-np.linalg.norm(e,axis=0)/len(e)**.5).max())


def local(study, label, dest=None):
    from tests.test_lc_live_ownership import independent_weights
    live = study/'实据校核_20261225'
    dest = dest or live/('出库'+label+'2')
    audit = read(src.OUT)
    check_hashes(audit, src.FILES)
    require(digest(dest/'audit.json')==digest(src.OUT), 'Public certificate')
    tables = {k[:-4]: rows(dest/k,sha) for k,sha in audit['local_sha256'].items()}
    panel, actual = independent_market(study,label,tables['boundaries'],tables['levels'],tables['links'])
    require({k:len(v) for k,v in tables.items()}==dict(levels=17,links=16,boundaries=272,
            predictions=168, scores=2880, weights=288), 'Input and output counts')
    def series(name):
        return np.array([p[name] for p in panel])
    q = actual['primary'][:,3]
    down = np.flatnonzero(q<0.)
    parts = [s for s in np.split(down,1+np.flatnonzero(np.diff(down)>1)) if len(s)>1]
    groups = dict(all=np.arange(14), draw=down, build=np.flatnonzero(q>=0.), repeated=np.concatenate(parts),
                  longest=max(parts,key=len))
    costs = series('composite')
    sigma = read(src.old.tree.sc.cost.OUT)['settings']['composite']['sigma']
    scales = src.old.news.filtered()
    m = src.owner.emp_supply.Local(0).core
    worst = 0.
    for case, trial in zip(src.old.TRIALS, read(src.old.OUT)['trials'], strict=True):
        archive = src.owner.archive(live, case)/'solution.npz'
        require(digest(archive)==trial['solution'], 'Tree version')
        with np.load(archive, allow_pickle=False) as f:
            hist, deliveries = from_successors(f,m)
        def weights(proxy, memory, width, role):
            return independent_weights(trial,series(proxy),costs,(scales[proxy],sigma),memory,width,role)
        def select(name):
            return [r for r in tables[name] if all(r[k]==trial[k] for k in ('profile','mode','term'))]
        datewise, score, sensitivity = map(select, ['predictions','scores','weights'])
        require(len(score)==240 and len(sensitivity)==24 and
                [r['month'] for r in datewise]==months('2024-08','2025-09'), 'Tree calendar')
        for r in sensitivity:
            w = weights(r['proxy'], int(r['memory']), float(r['width']), 'both')
            worst = max(worst, replay_row(r, actual['primary'], w@hist[True]))
        for role in ('prior','cost','demand','both'):
            w = weights('material_622', 2, 1., role)
            predictions = {l:w@v for l,v in hist.items()}
            for r in score:
                if r['role']!=role:
                    continue
                name = r['comparison']
                indices = groups[r['group']]
                item = predictions[src.DESIGN[name][2]][indices]
                worst = max(worst, replay_row(r,actual[name][indices],item))
            if role=='both':
                for l, prefix in [(True,'level_'), (False,'simple_')]:
                    close([[float(r[prefix+k]) for k in src.KEYS] for r in datewise], predictions[l])
                levels = w@deliveries
                columns = ['q','due','flexible','physical','invoice','reserve','matured','pooled','due_share']
                close([[float(r[k]) for k in columns] for r in datewise],
                      np.c_[levels, levels[:,3]/levels[:,0], levels[:,1]/levels[:,3]])
    require(worst<=1.e-9, 'Replay discrepancy')
    print(label, '272 physical balances, 49152 complete histories, 2880 main and 288 sensitivity rows',
          'maximum score discrepancy', worst)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local', type=Path)
    p.add_argument('--label', choices=('A','B'), default='A')
    p.add_argument('--dest', type=Path)
    args, remain = p.parse_known_args()
    if args.local:
        local(args.local, args.label, args.dest)
    else:
        unittest.main(argv=[__file__,*remain])
