"""#786. Retrospective August spodumene bounds from certified #777 and #784."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import dispatch_share_slots as slots, emp_routes as survey, plant_actuals as plant
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_json


REG = ROOT/'references/lc_evidence_dispatch_spodumene_scope_20261229.json'
PUBLIC = VERIFY/REG.name
CAT = ROOT/'data/catalog'
SOURCES = [CAT/('20261228_'+k)/'sources.csv' for k in ('scheduling','price_output')]
FILES = list(dict.fromkeys([*slots.FILES,slots.PUBLIC,*survey.FILES,survey.OUT,
                            *plant.FILES,plant.OUT,*SOURCES,REG,Path(__file__).resolve()]))
PAIR = ('2025-07','2025-08')
DAY = PAIR[1]
WIDTHS = (.5,5.)
IDS = ('lc202507','lc202508','sm825','cn25','ys25')
TOL = 1.e-8
stamp = slots.src.pair.fingerprint


def signature():
    r = read(REG)
    require(r['id']==786 and r['basis']==[88,131,320,777,784]
            and (r['previous'],r['month'])==PAIR and (r['parents'],r['addresses'])==(8,64)
            and tuple(r['half_tonnes'])==WIDTHS and r['half_rate']==.005 and r['tolerance']==TOL
            and r['report']=='TH2603' and r['pages']==[14,15] and tuple(r['evidence'])==IDS
            and r['status'].startswith('Retrospective.') and r['slots']==slots.verify(read(slots.PUBLIC)),
            'Registered retrospective scope and certified #784')
    return stamp(fingerprints(FILES))


def calendar_line():
    h = read(plant.OUT)['summary']['yongshan']
    require(h==plant.product_calendar() and h['windows']['2025']['resume']==DAY+'-01'
            and h['windows']['2025']['elapsed_days']==45,'#131 switch and two reporting windows')
    return h['rate_from_2025_t_per_year']['LC']*monthrange(2025,8)[1]/365


def scale(q0,q1,u0,u1,line,half,gaps):
    """Conditional same-scope denominator bounds. All rates are fractions."""
    d = .005
    gap = np.asarray(gaps)
    require(half in WIDTHS and min(q0,q1)>half and d<min(u0,u1)<=max(u0,u1)<=1-d
            and np.isfinite([q0,q1,u0,u1,line]).all() and line>0 and gap.size
            and np.isfinite(gap).all() and (gap>0).all(),'Positive inputs and valid precision')
    first = (q0+half)/(u0-d)
    last = (q1-half)/(u1+d)
    growth = q1-q0-2*half
    require(last>first and growth>0,'August-specific positive separation')
    # July high/low and August low/high are shared by each ratio endpoint.
    increase = [last/first-1,(q1/u1)/(q0/u0)-1,(q1+half)/(u1-d)*(u0+d)/(q0-half)-1]
    return dict(conditional_capacity_growth=increase,min_delta=last-first,YS_calendar=line,
                max_fraction_of_delta=line/(last-first),max_fraction_of_growth=line/growth,
                line_vs_july_upper=line/(q0-half),leaves_uncovered=int((gap>line/(q0-half)).sum()),
                min_residual_increase=(q1-half-line)/(q0+half)-1)


def rebase(panel,peaks):
    """Convert reported peaks back to fractions of each parent's own route."""
    need = panel['toll_need'][:,:,0]
    toll = panel['toll'][:,:,0]
    require(need.shape==toll.shape==(8,8) and (need>0).all() and (toll>0).all()
            and panel['day_ratio']==1.,'Eight parents and equal natural days')
    alpha = need/(need+toll)
    prior = alpha*panel['previous'][:,0,None]
    installed = panel['installed'][:,:,0]
    regular = np.minimum(installed.max(1),panel['slots'][:,:,0].max(1))[:,None]
    require(np.ptp(alpha)<TOL and (prior>0).all() and (regular>0).all()
            and (installed>0).all() and all(v.shape==(8,8) and (v>0).all() for v in peaks.values()),
            'Same route partition and strict positive gap')
    route = peaks['route']
    target = panel['rates'][0,0]*prior
    require(np.max(abs(route+regular-target))<=TOL and (target<=installed+TOL).all(),
            'Every realized route gap equals its own lower endpoint minus the normal ceiling')
    return dict(model_regular_relative=regular/prior,gap_vs_regular=route/regular,
                gap_vs_parent_line=route/prior,gap_vs_installed=route/installed,
                joint_gap_vs_parent_line=peaks['joint']/prior,model_min_installed_share=(regular+route)/installed)


def check_ore(p):
    """Subtract only fixed client lots before checking the model's own-ore limit."""
    lo,hi = p['rates'][:,0,None,None]*p['previous'][None,:,0,None]-p['toll'][None,:,:,0]
    safe = p['own'][:,:,0]+p['ore_floor'][:,:,0]
    require(lo.shape==hi.shape==safe.shape==(8,8) and (lo>=0).all() and (hi>=lo).all()
            and (hi<=safe+TOL).all(),'Whole printed spodumene band within protected material')
    return hi.size


def replay(lab,edition):
    fn = slots.directory(lab)/(edition+'.json')
    spec = read(REG)
    require(digest(fn)==spec['archive'],'Unchanged #784 archive including dual witnesses')
    ref = read(slots.PUBLIC)
    arc = read(fn)
    signed = slots.src.manifest(lab,edition)
    require(arc['id']==784 and arc['source']==ref['source'] and signed['seal']==ref['source_panel']
            and slots.summarize(arc['rows'][DAY])==ref['rows'][DAY],'Linked August records')
    p = slots.src.validate_input(slots.src._arrays(signed['rows'][DAY]['input']),DAY)
    check_ore(p)
    peaks = {}
    for evidence in slots.EVIDENCE:
        values = arc['rows'][DAY][evidence]
        require(len(values)==64,'Complete August cases')
        for address,state in enumerate(values):
            i,j = divmod(address,8)
            r = {k:v[i] if k in slots.KEYS else v for k,v in p.items()}
            proofs = arc['certificates'][DAY][evidence][str(address)]
            require(not state['shared'] and state['installed'] and len(proofs)==4
                    and abs(state['peak']-state['line'][0])<=TOL,'Spodumene bound matches total')
            for axis,proof,goal in zip((None,0,1,2),proofs,[state['peak'],*state['line']],strict=True):
                problem = slots.constraints(r,j,evidence,'standby',axis)
                checked = slots.replay(problem,proof)
                require(abs(checked['value']-goal)<=TOL,'Saved optimum and certificate')
        peaks[evidence] = np.array([s['peak'] for s in values]).reshape(8,8)
    return p,rebase(p,peaks)


def observations(study,edition):
    receipt = read(survey.OUT)
    survey.validate(receipt)
    path = study/'真实校准_20261225'/('工艺'+edition)
    def table(name):
        return rows(path/name,receipt['local_sha256'][name])
    official = mapped(table('routes.csv'),'month')
    pair = [official[m] for m in PAIR]
    require(all((x['report'],x['report_date'],x['days'],x['q_page'],x['rate_page'])==
                ('TH2603','2026-03-12','31','14','15') for x in pair)
            and pair[0]['sha256']==pair[1]['sha256']==receipt['sources']['TH2603']['sha256'],
            'Single retrospective issue and printed pages')
    history = [r for r in table('editions.csv') if r['month'] in PAIR]
    early, = [r for r in history if r['month']==DAY and r['report']=='TH2509']
    require(early['n_fields']=='1' and not early['sc_pct'] and not early['sc_t']
            and all(r['different']=='0' for r in history),'September issue lacks August route fields')
    return [float(x['sc_t']) for x in pair]+[float(x['sc_pct'])/100 for x in pair]


def check_archive(study,folder):
    require(digest(folder/'private784.json')==read(REG)['exploration'],'Pinned exploratory arithmetic')
    early = read(folder/'private784.json')
    require(early['script']==digest(folder/'check784.py'),'Preserved private exploration code')
    base = study/'Agent/排产机制复核_20261228'
    for f,ids,sub in zip(SOURCES,(IDS[:2],IDS[2:]),('sources','after/sources'),strict=True):
        index = mapped(rows(f),'id')
        for key in ids:
            item = index[key]
            require(item==early['files'][key] and digest(base/sub/(key+'.'+item['format']))==item['sha256'],
                    'Dated supporting material '+key)
    return early


def triple(y):
    return [float(np.min(y)),float(np.median(y)),float(np.max(y))]


def aggregate(data):
    def percent(x):
        return round(100*x,2)
    bounds = {k:[percent(x) for x in v] for k,v in data['ratios'].items()}
    comparisons = {}
    for key,row in data['comparison'].items():
        comparisons[key] = dict(capacity_growth_pct=[percent(x) for x in row['conditional_capacity_growth']],
                                share_delta_pct=percent(row['max_fraction_of_delta']),
                                share_growth_pct=percent(row['max_fraction_of_growth']),
                                uncovered=row['leaves_uncovered'])
    return dict(ratios_pct=bounds,comparison=comparisons)


FIELDS = ('model_regular_relative','gap_vs_regular','gap_vs_parent_line','gap_vs_installed',
          'joint_gap_vs_parent_line','model_min_installed_share','util_growth')


def verify(body):
    require(set(body)=={'id','source','private','addresses','witnesses','ore_band_covered','ratios_pct','comparison','fingerprint'}
            and body['id']==786 and body['source']==signature() and slots.src._hash(body['private'])
            and body['addresses']==64 and body['witnesses']==512 and body['ore_band_covered']==64
            and body['fingerprint']==stamp({k:v for k,v in body.items() if k!='fingerprint'}),
            'Sealed #786 aggregate')
    def ordered(v):
        return isinstance(v,list) and len(v)==3 and all(type(x) is float and np.isfinite(x)
                and round(x,2)==x for x in v) and 0<v[0]<=v[1]<=v[2]
    ratios = body['ratios_pct']
    require(tuple(ratios)==FIELDS and all(ordered(v) for v in ratios.values())
            and ratios['model_regular_relative'][0]>100 and ratios['model_min_installed_share'][2]<100,
            'Positive normalized ratios and summary-only disclosure')
    require(tuple(body['comparison'])==tuple(map(str,WIDTHS)),'Both widths')
    for row in body['comparison'].values():
        require(set(row)=={'capacity_growth_pct','share_delta_pct','share_growth_pct','uncovered'}
                and ordered(row['capacity_growth_pct']) and type(row['uncovered']) is int
                and 0<=row['uncovered']<=64 and all(type(row[k]) is float and round(row[k],2)==row[k]
                and 0<row[k]<100 for k in ('share_delta_pct','share_growth_pct')),'Single-line comparison')
    a,b = body['comparison'].values()
    x,y = a['capacity_growth_pct'],b['capacity_growth_pct']
    require(y[0]<=x[0]<=x[1]==y[1]<=x[2]<=y[2] and b['uncovered']<=a['uncovered']
            and all(a[k]<=b[k] for k in ('share_delta_pct','share_growth_pct')),'Nested rounding checks')
    return body['fingerprint']


def compute(lab,edition):
    folder = lab/'check_aug784'
    require(not lab.is_relative_to(ROOT) and folder.resolve()==folder,'Local private folder')
    early = check_archive(lab.parent.parent,folder)
    panel,measure = replay(lab,edition)
    q0,q1,u0,u1 = observations(lab.parent.parent,edition)
    require(abs(panel['rates'][0,0]-(q1-.5)/(q0+.5))<1e-12,'Same primary route ratio')
    ratios = {k:triple(x) for k,x in measure.items()}
    ratios['util_growth'] = [(u1-.005)/(u0+.005)-1,u1/u0-1,(u1+.005)/(u0-.005)-1]
    line = calendar_line()
    comparison = {str(h):scale(q0,q1,u0,u1,line,h,measure['gap_vs_parent_line']) for h in WIDTHS}
    for key,value in {**ratios,**comparison}.items():
        require(early[key]==value,'Same exploratory value '+key)
    return dict(ratios=ratios,comparison=comparison,cells={k:y.tolist() for k,y in measure.items()})


def run(lab,publish=False):
    lab = lab.resolve()
    source = signature()
    a,b = (compute(lab,e) for e in ('A','B'))
    require(a==b and source==signature(),'Same signed measurements in A and B')
    for e,r in zip(('A','B'),(a,b),strict=True):
        path = lab/'check_aug784'/('scope786_'+e+'.json')
        require(path.resolve()==path,'Private replay output')
        if not path.exists():
            write_json(path,r)
        require(read(path)==r,'Preserve prior replay')
    out = dict(id=786,source=source,private=stamp(a),addresses=64,witnesses=512,ore_band_covered=64,**aggregate(a))
    body = dict(out,fingerprint=stamp(out))
    verify(body)
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Same published counts and ratios')
    return body['fingerprint']


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private inputs required for publication')
    print('Checked #786',run(args.lab,args.publish) if args.lab else verify(read(PUBLIC)))
