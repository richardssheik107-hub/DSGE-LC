"""#857. Bounds on capacity reassignment and unavailability under fixed starts."""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import dispatch_industry_direct as direct
from . import dispatch_industry_joint as prior
from . import dispatch_industry_routes as routes
from . import dispatch_industry_scale as scale
from . import dispatch_industry_split as split
from . import dispatch_industry_timing_bound as timing
from .dispatch_v2_reference import canonical, seal
from .record import ROOT, VERIFY, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_capacity_shift_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES, *prior.PUBLIC, *timing.FILES, timing.PUBLIC,
                            REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_capacity_shift.py']))

UNIT = 100_000.
CEILING = 200_000.
WIDTH = .25
NODES = 2048
NUMERICAL = 1.e-8
FIRM_SCALES = dict(jiangte_all_four=45000/12, canmax_one=26500/12)
MODES = ('switch', 'idle', 'both')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simulate(n, vector, params):
    """Replay the original queue, with raw unused terminal starts fixed to zero."""
    rho, w1, w2 = params
    m, b1, b2, z1, z2 = vector[:5]
    sequence = []
    for t in range(n):
        sequence.append(m + w1*z1 + w2*z2)
        j = vector[5+t] if t+3<n else 0.
        m, b1, b2, z1, z2 = rho*(m+z2), b2, j, b1, rho*z1
    return np.array(sequence)


class Box:
    def __init__(self, lo, hi, params, months, mode, active=None, forbidden=()):
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        n = len(months)
        assert n >= 5 and lo.shape == hi.shape == (n, 2)
        assert np.isfinite([lo, hi]).all() and np.all((lo > 0) & (hi >= lo))
        self.n, self.params, self.months = n, params, months
        self.lo, self.hi = lo/UNIT, hi/UNIT
        self.k = k = n+2
        identity = np.eye(k)
        self.design = G = np.column_stack([simulate(n, e, params) for e in identity])
        assert G.min() >= 0 and G.max(axis=0).min() > 0
        d = 2*k+4*n+1
        ix = np.arange(d)
        self.tcols = ix[2*k:2*k+2*n].reshape(n, 2)
        self.hcols = ix[2*k+2*n:-1].reshape(n, 2)
        Z = np.zeros((n, 2, d))
        Z[:, 0, :k], Z[:, 1, k:2*k] = G, G
        effective = Z.copy()
        donor = -Z
        caps = np.zeros((n, d))
        for t in range(n):
            for i in range(2):
                out, off = self.tcols[t, i], self.hcols[t, i]
                effective[t, i, [out, off]] = -1.
                effective[t, 1-i, out] = 1.
                donor[t, i, [out, off]] = 1.
                caps[t, [out, off]] = 1.
            caps[t, -1] = -1.
        self.A = np.vstack((effective.reshape(2*n, d), -effective.reshape(2*n, d),
                            donor.reshape(2*n, d), caps))
        self.b = np.r_[self.hi.ravel(), -self.lo.ravel(), np.zeros(3*n)]
        self.cost = np.r_[np.zeros(d-1), 1.]
        # Every visible cohort contributes in at least one month. With the cap,
        # installed sum = effective sum + idle <= max(observed sum) + ceiling.
        cap = CEILING / UNIT
        cohorts_cap = (self.hi.sum(axis=1).max()+cap)/G.max(axis=0)
        self.ub = np.r_[cohorts_cap, cohorts_cap, np.full(4*n+1, cap)]
        if mode in ('none', 'idle'):
            self.ub[self.tcols] = 0
        if mode in ('none', 'switch'):
            self.ub[self.hcols] = 0
        if active is not None:
            keep = np.array([day in active for day in months], bool)
            self.ub[self.tcols[~keep]] = 0
            self.ub[self.hcols[~keep]] = 0
        for t, line in forbidden:
            assert 0 <= t < n-3 and line in (0, 1)
            self.ub[line*k+5+t] = 0
        self.start_a = np.arange(5, k)
        self.start_b = self.start_a+k
        self.calls = 0

    @staticmethod
    def dual_bound(A, b, ub, objective, marginals):
        # For any lambda <= 0 and A x <= b, c x >= b lambda +
        # min_{0<=x<=ub}(c - A'lambda)x. Residuals are charged at ub.
        lam = np.minimum(np.asarray(marginals, dtype=float), 0.)
        residual = objective - A.T @ lam
        floor = float(b @ lam + np.minimum(residual, 0.) @ ub)
        guard = 1.e-10*(1.+sum(abs(b*lam))+sum(abs(residual*ub)))
        return floor - guard

    def solve_lp(self, A, b, ub, c):
        self.calls += 1
        with catch_warnings():
            simplefilter('ignore', OptimizeWarning)
            return linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack((ub*0, ub)),
                           method='highs-ds',
                           options={'threads': 1, 'primal_feasibility_tolerance': 1.e-10,
                                    'dual_feasibility_tolerance': 1.e-10})

    def attempt(self, low=0., high=1., point=False):
        margins = np.zeros((2*len(self.start_a), len(self.ub)))
        indices = np.arange(len(self.start_a))
        margins[indices, self.start_a] = low-1
        margins[indices, self.start_b] = low
        margins[indices+len(indices), self.start_a] = 1-high
        margins[indices+len(indices), self.start_b] = -high
        A = np.vstack((self.A, margins))
        b = np.r_[self.b, np.zeros(len(margins))]
        result = self.solve_lp(A, b, self.ub, self.cost)
        if not result.success:
            # x=0 plus enough artificial slack satisfies the phase problem.
            aug = np.column_stack((A, -np.ones(len(b))))
            up = np.r_[self.ub, 1+max(0., -float(b.min()))]
            obj = np.r_[self.cost*0, 1.]
            phase = self.solve_lp(aug, b, up, obj)
            if phase.success:
                level = self.dual_bound(aug, b, up, obj, phase.ineqlin.marginals)
                if level > NUMERICAL:
                    return dict(rejected=True, phase_floor=float(level*UNIT))
            raise ArithmeticError(f'LP result without certificate: {result.message}')
        x = np.maximum(0., result.x)
        err = max(0., float((A@x-b).max()), float((x-self.ub).max()))
        assert err <= NUMERICAL
        floor = max(0., self.dual_bound(A, b, self.ub, self.cost, result.ineqlin.marginals))
        sta, stb = x[self.start_a], x[self.start_b]
        total = sta.sum()+stb.sum()
        candidate = float(np.clip(sta.sum()/total, low, high)) if total > 0 else (low+high)/2
        rep = dict(rejected=False, floor=float(floor*UNIT), suggested=candidate)
        if point or (low == 0 and high == 1):
            rep['witness'] = self.witness(x, low if point else None)
        return rep

    def witness(self, x, p):
        t, h = x[self.tcols], x[self.hcols]
        net = t[:, 1]-t[:, 0]
        # Opposite movements cancel. Normalization also handles no switch.
        outgoing = np.column_stack((np.maximum(-net, 0.), np.maximum(net, 0.)))
        structural = np.column_stack([simulate(self.n, x[i*self.k:(i+1)*self.k], self.params)
                                      for i in range(2)])
        effective = structural + np.column_stack((net, -net)) - h
        load = outgoing.sum(axis=1)+h.sum(axis=1)
        start = np.column_stack((x[self.start_a], x[self.start_b]))
        rank_error = float(abs(start[:, 0] - p*start.sum(axis=1)).max()) if p is not None else 0.
        audit = max(0., float((self.lo-effective).max()), float((effective-self.hi).max()),
                    float((outgoing+h-structural).max()), float(load.max()-x[-1]), rank_error,
                    float((x-self.ub).max()), float(abs(effective.sum(axis=1) -
                          (structural-h).sum(axis=1)).max()))
        assert audit <= NUMERICAL
        i = int(load.argmax())
        return dict(cap_t=float(x[-1]*UNIT), realized_cap_t=float(load[i]*UNIT),
                    peak_month=self.months[i] if load[i] > NUMERICAL else None,
                    peak_net_to_sc_t=float(net[i]*UNIT), peak_idle_t=(h[i]*UNIT).tolist(),
                    share=p, error_t=audit*UNIT, cohorts_t=(x[:2*self.k].reshape(2,-1)*UNIT).tolist(),
                    structural_t=(structural*UNIT).tolist(), effective_t=(effective*UNIT).tolist(),
                    net_to_sc_t=(net*UNIT).tolist(), idle_t=(h*UNIT).tolist())


def optimize(box, fixed):
    root = box.attempt()
    if root['rejected']:
        return dict(status='rejected_to_ceiling', lp_calls=box.calls,
                    phase_floor_t=root['phase_floor'], types='fixed' if fixed else 'free')
    if not fixed:
        return _brief(box, root['floor'], root['witness'], 1)
    best = None
    checked = set()
    def probe(p):
        nonlocal best
        if p in checked:
            return
        checked.add(p)
        row = box.attempt(p, p, point=True)
        if not row['rejected'] and (best is None or row['witness']['cap_t'] < best['cap_t']):
            best = row['witness']

    for p in (root['suggested'], 0., 1., .5):
        probe(p)
    live = [(root['floor'], 0., 1.)]
    closed_floor = float('inf')
    nodes = 1
    while live and nodes+2 <= NODES:
        floor, a, b = heapq.heappop(live)
        if best is not None and floor >= best['cap_t']-WIDTH:
            heapq.heappush(live, (floor, a, b))
            break
        mid = (a+b)/2
        if mid in (a,b):
            heapq.heappush(live, (floor, a, b))
            break
        for left, right in ((a, mid), (mid, b)):
            value = box.attempt(left, right)
            nodes += 1
            if value['rejected']:
                continue
            child_floor = max(floor, value['floor'])
            if best is not None and child_floor >= best['cap_t']-WIDTH:
                closed_floor = min(closed_floor, child_floor)
            else:
                probe(value['suggested'])
                probe((left+right)/2)
                heapq.heappush(live, (child_floor, left, right))
    if best is None:
        return dict(status='unresolved' if live else 'rejected_to_ceiling',
                    lower_t=float(live[0][0]) if live else None,
                    lp_calls=box.calls, nodes=nodes)
    best_floor = min(live[0][0] if live else float('inf'), closed_floor, best['cap_t'])
    return _brief(box, best_floor, best, nodes)


def _brief(box, floor, best, nodes):
    width = best['cap_t']-floor
    assert width >= -NUMERICAL*UNIT
    status = 'certified' if width <= WIDTH+NUMERICAL*UNIT else 'bounded'
    return dict(status=status, lower_t=floor, upper_t=best['cap_t'], width_t=width,
                share=best['share'], lp_calls=box.calls, nodes=nodes, witness=best,
                benchmarks={key: ('above' if floor > value else
                                  'within' if best['cap_t'] <= value else 'unresolved')
                            for key, value in FIRM_SCALES.items()})


def critical_bound(lo, hi, params, months):
    rho, w, _ = params
    j = months.index('2025-05')
    coefs = np.array([7*rho*rho, -16*rho, 9.])/9.
    G = Box(lo, hi, params, months, 'none').design
    contrast = coefs @ G[j+1:j+4]
    assert abs(contrast[5+j]-w) <= 1.e-12
    assert np.delete(contrast, 5+j).max() <= 1.e-12
    gap = coefs[0]*lo[j+1]+coefs[1]*hi[j+2]+coefs[2]*lo[j+3]
    assert gap.min() > 0.
    magnitude = {}
    for line, label in enumerate(('sc','mica')):
        magnitude[label] = dict(gap_t=float(gap[line]),
                                switch_or_both_t=float(gap[line]/abs(coefs).sum()),
                                idle_only_t=float(gap[line]/(-coefs[1])))
    magnitude['joint'] = dict(gap_t=float(gap.sum()), switch_possible=False,
                              idle_or_both_t=float(gap.sum()/(-coefs[1])))
    return magnitude


def input_data(lab, edition):
    registered = prior.verify(list(map(read, prior.PUBLIC)))
    timing.verify(read(timing.PUBLIC))
    split.verify(read(split.PUBLIC))
    signed = {p.name: sha(p) for p in (*prior.PUBLIC, timing.PUBLIC, split.PUBLIC)}
    proxy, route_receipt = routes.load(lab)
    require(route_receipt == read(scale.PUBLIC)['source'], 'Original route source')
    chart, visual_receipt = direct.load(lab.parent.parent, edition)
    require(visual_receipt == read(prior.old.PUBLIC[1])['source'], 'Original chart source')
    timing_receipt = timing.provenance(lab, proxy['single29'])
    require(timing_receipt == read(timing.PUBLIC)['source'], 'Original printed corroboration')
    timing_home = timing.basis.folder(lab)
    require(sha(timing_home / f'timing_bound{edition}.json') == read(timing.PUBLIC)['private'],
            'Original date thresholds')
    home = lab.parent.parent
    got = {}
    for name, evidence in read(REG)['firm_sources'].items():
        location = ('夜间推进_20261223/停产预告外证/原件' if name.startswith('ji')
                    else '供给扩张_20261225/企业线A/raw')
        archive = home/location
        pdf = archive/f'{name}.pdf'
        metadata = read(archive/f'{name}.json')
        got[name] = sha(pdf)
        require(got[name] == metadata['sha256'] == evidence['sha256']
                and metadata['url'] == evidence['url'], 'Firm PDF and receipt')
    receipt = dict(upstream=signed, prior_check=registered, proxy=route_receipt,
                   chart=visual_receipt, timings=timing_receipt, firms=got)
    return proxy, chart, receipt, prior.invest.parameters()


def run(lab, edition, out):
    proxy, chart, receipt, params = input_data(lab, edition)
    plan = read(REG)
    seal(out/'输入签收.json', dict(inputs=receipt, params=list(params), code=signature()))
    event = frozenset(('2025-06','2025-07','2025-08'))
    result, witnesses, analytic = {}, {}, {}
    for key in ('single29','early19','later11','main21','full25'):
        panel = proxy[key] if key in proxy else chart[key]
        require(len(panel['month']) == plan['replay']['months'][key], 'Registered date window')
        for width in (('printed','wide') if key in proxy else ('rect',)):
            if key in proxy:
                lo, hi = routes.limits(panel, 'month', .5 if width=='printed' else 5)
                lo, hi = lo[:, :2], hi[:, :2]
            else:
                lo, hi = panel['lo'], panel['hi']
            days, months = panel['days'], panel['month']
            cells = []
            for unit in ('month','daily_equiv'):
                scale = 1. if unit == 'month' else (365.25/12)/days[:,None]
                ll, uu = lo*scale, hi*scale
                add = [(name,name,True,None,()) for name in MODES]
                add.extend((('unaltered_free','none',False,None,()),
                            ('unaltered_fixed','none',True,None,())))
                if key == 'single29' and unit == 'month':
                    add.extend(('event_'+m,m,True,event,()) for m in MODES)
                    j = months.index('2025-05')
                    analytic[width] = critical_bound(lo, hi, params, months)
                    for label, lines in (('no_may_sc',(0,)),('no_may_mica',(1,)),('no_may_either',(0,1))):
                        add.extend((label+'_'+m,m,False,event,tuple((j,i) for i in lines)) for m in MODES)
                cells.extend((unit + '/' + label, mode, fixed, active, omit, ll, uu)
                             for label, mode, fixed, active, omit in add)
            for label, mode, fixed, active, omit, ll, uu in cells:
                keyname = f'{key}/{width}/{label}'
                result[keyname] = value = optimize(Box(ll, uu, params, months, mode, active, omit), fixed)
                if 'witness' in value:
                    witnesses[keyname] = value.pop('witness')
    for base in tuple(result):
        if not base.endswith('/both'):
            continue
        both = result[base]
        for alternate in ('idle','switch'):
            one = result[base.rsplit('/',1)[0]+'/'+alternate]
            if 'upper_t' in one:
                assert both['lower_t'] <= one['upper_t']+NUMERICAL*UNIT
    for width in ('printed','wide'):
        for route in ('sc','mica'):
            for mechanism, proof in (('switch','switch_or_both_t'),('both','switch_or_both_t'),
                                     ('idle','idle_only_t')):
                one = result[f'single29/{width}/month/no_may_{route}_{mechanism}']
                if 'upper_t' in one:
                    assert one['upper_t'] >= analytic[width][route][proof]-NUMERICAL*UNIT
        impossible = result[f'single29/{width}/month/no_may_either_switch']
        assert impossible['status']=='rejected_to_ceiling'
    seal(out/'汇总.json', dict(results=result, analytic=analytic, firm_scales=FIRM_SCALES))
    seal(out/'路径见证.json', witnesses)
    public_rows = {key: {field: row[field] for field in (
        'status','lower_t','upper_t','width_t','benchmarks','nodes','lp_calls') if field in row}
        for key, row in result.items()}
    return dict(id=857, code=signature(), inputs=canonical(receipt),
                private={f: sha(out/f) for f in ('输入签收.json','汇总.json','路径见证.json')},
                results=public_rows, analytic=analytic, firm_scales=FIRM_SCALES,
                case_count=len(result), witness_count=len(witnesses),
                max_witness_error_t=max(v['error_t'] for v in witnesses.values()))


def signature():
    plan = read(REG)
    require(plan['id'] == 857 and plan['after'] == [835,840,841]
            and plan['replay']['limit_t_per_month'] == CEILING
            and plan['replay']['tolerance_t_per_month'] == WIDTH
            and plan['replay']['nodes'] == NODES, 'Registered mechanism design')
    return canonical(fingerprints(FILES))


def compute(lab):
    home = lab/'夜间_20261229'/'产能机制'
    home.mkdir(parents=True, exist_ok=True)
    if (home/'预登记.md').exists():
        require(sha(home/'预登记.md') == read(REG)['initial_private_registration_sha256'],
                'Original exploratory preregistration')
    releases = []
    for edition in 'AB':
        output = home/f'复算{edition}'
        output.mkdir(exist_ok=True)
        releases.append(run(lab, edition, output))
    require(releases[0] == releases[1], 'Independent A/B receipts and paths')
    body = releases[0]
    verify(body)
    return body


def verify(body):
    plan = read(REG)
    require(body['id'] == 857 and body['code'] == signature()
            and all(len(bytes.fromhex(x)) == 32 for x in (
                body['inputs'], *body['private'].values())), 'Release fingerprint')
    rows = body['results']
    ok = sum(row['status'] in ('certified','bounded') for row in rows.values())
    require(len(rows) == body['case_count'] == plan['replay']['cases']
            and ok == body['witness_count'] and 0 <= body['max_witness_error_t'] <= NUMERICAL*UNIT
            and body['firm_scales'] == FIRM_SCALES, 'Coverage and path replay')
    for row in rows.values():
        require(row['status'] in ('certified','bounded','rejected_to_ceiling','unresolved')
                and row['lp_calls'] > 0, 'Known diagnostic')
        if row['status'] in ('certified','bounded'):
            a, b = row['lower_t'], row['upper_t']
            require(0 <= a <= b <= CEILING and abs(row['width_t']-(b-a)) < 1.e-9
                    and (row['status'] != 'certified' or b-a <= WIDTH+NUMERICAL*UNIT),
                    'Numerical bracket')
    for size in ('printed','wide'):
        base = f'single29/{size}/month/'
        require(rows[base+'unaltered_free']['upper_t'] == 0 and
                rows[base+'unaltered_fixed']['status']=='rejected_to_ceiling'
                and rows[base+'no_may_either_switch']['status']=='rejected_to_ceiling'
                and body['analytic'][size]['joint']['switch_possible'] is False,
                'Unadjusted and local start-exclusion controls')
        for m in MODES:
            require(rows[base+'event_'+m]['status']=='rejected_to_ceiling',
                    'Event cannot explain the entire sample')
    return dict(cases=len(rows), witnesses=ok, statuses={k: sum(r['status']==k for r in rows.values())
                for k in ('certified','bounded','rejected_to_ceiling','unresolved')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=lambda p: Path(p).resolve())
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.lab is not None, '--publish requires --lab')
    body = compute(args.lab) if args.lab is not None else read(PUBLIC)
    if args.publish:
        seal(PUBLIC, body)
    print(json.dumps(verify(body), ensure_ascii=False))


if __name__ == '__main__':
    main()
