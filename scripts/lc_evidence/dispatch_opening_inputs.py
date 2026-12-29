"""#764. Prior-month D decisions, initial survey precision and all eight outcomes."""
import argparse
from pathlib import Path

import numpy as np

from . import (delivery_informed_vintage as vintage, dispatch_carry_cap_inputs as src,
               dispatch_round_inputs as rounding)
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_opening_inputs_20261229.json'
FILES = list(dict.fromkeys([*src.FILES,*vintage.FILES,*rounding.FILES,REG,Path(__file__).resolve()]))
DAYS, close, TOL, EPS = src.DAYS, src.close, src.TOL, src.pair.EPS
A, E, R = src.pair.A, .25, .09375
SURVEY = ('cover ratio cover_lo cover_hi cover_raw_lo cover_raw_hi '
          'survey_q survey_s survey_h half_q half_s half_h').split()
ROOTS = 'root_free root_stock root_held root_reserve'.split()
FIELDS = ([k for k in src.FIELDS if k!='P0']+'held0 reserve0 pair parent lag'.split()
          +SURVEY+ROOTS+['flex_prior','free_floor','root_free_floor'])
CHILDREN = src.CHILDREN+['free_floor2']
# The shared cross-pair floor is computed and stored last.
ORDER = FIELDS[:-1]+CHILDREN+['root_free_floor']
COUNTS = dict(months=22,openings=21,roots=176,parents=232,targets=1856,expanded=3712)


def lag(day):
    require(day in DAYS,'Original scored month')
    return 1+int(day==vintage.DELAYED)


def month(day):
    return vintage.survey.month_offset(day,-1-lag(day))


def size(day):
    return 8**lag(day)


def signature():
    s,base = read(REG),read(src.REG)
    require(s['id']==764 and s['fields']==FIELDS and s['children']==CHILDREN and s['checks']==COUNTS
            and s['tolerance']==TOL and s['ledger']==EPS and s['earliest']==month(DAYS[0])
            and all(s[k]==base[k] for k in ('calendar','excluded','delayed','rule','arm'))
            and DAYS==vintage.DATES and tuple(dict.fromkeys(map(month,DAYS)))==vintage.OPENINGS
            and sum(map(size,DAYS))==COUNTS['parents'] and len(vintage.OPENINGS)==COUNTS['openings']
            and all(size(d)*8==src.size(d) for d in DAYS),'Registered #764 roster and clock')
    src.signature()
    return src.pair.fingerprint(fingerprints(FILES))


def bounds(q,s,h,dq,ds,dh):
    """Two cover intervals. Preserve the same denominator in plan and stock."""
    require(all(np.isfinite(y) and np.isfinite(d) and y>d>0.
                for y,d in ((q,dq),(s,ds),(h,dh))),'Positive displayed levels and half-steps')
    ratio = h/q
    lo,hi = max(q-dq,(h-dh)/ratio),min(q+dq,(h+dh)/ratio)
    require(0.<lo<=q<=hi,'Common denominator at the signed plan ratio')
    return dict(cover=s/q,ratio=ratio,cover_lo=(s-ds)/hi,cover_hi=(s+ds)/lo,
                cover_raw_lo=(s-ds)/(q+dq),cover_raw_hi=(s+ds)/(q-dq),
                survey_q=q,survey_s=s,survey_h=h,half_q=dq,half_s=ds,half_h=dh)


def surveys(study,edition):
    tables,_ = vintage.survey.read_survey(study,edition)
    news = vintage.assemble(vintage.BOOK.vintages(study,edition),*tables)
    stocks,plans = tables[:2]
    result = {}
    for m,item in news.items():
        # The first balance need not have a preceding plan record.
        issue = plans[item['first']]
        q,dq = rounding._measure(issue['prior'],issue['prior_half'])
        h,dh = rounding._measure(issue['planned'],issue['plan_half'])
        s,ds = rounding._factory_stock(stocks[m])
        row = bounds(*map(float,(q,s,h,dq,ds,dh)))
        require(row['cover']==item['cover'] and row['ratio']==item['ratio']
                and all(month(d)==m and item['layers'][d]==lag(d)-1 for d in item['dates']),
                'Same earlier issue, precision, plan and delayed clock')
        result[m] = row
    return result


def floor(r,j):
    """Signed slack back to the initial balance across all pairs for this date."""
    limits = [r['root_free'].min(),r['free_floor'].min()/A**j]
    if j==2:
        limits.append(r['free0'].min()/A)
    return min(limits)


def check_opening(r,j):
    for k in SURVEY+ROOTS+['q_scale','spot_scale']:
        close(r[k],r[k][0])
    for k,value in bounds(*(r[key][0] for key in SURVEY[6:])).items():
        close(r[k],value)
    close(r['half_s'],float(rounding.STOCK_HALF))
    close(r['root_stock'],r['cover']*r['q_scale'])
    close(r['root_stock'],r['root_free']+r['root_held']+r['root_reserve'])
    C = r['root_held']/R
    close(r['root_reserve'],E*C/A)
    close(r['S0'],r['free0']+r['held0']+r['reserve0'])
    require(all(r[k].min()>=0. for k in ROOTS+['held0','reserve0','flex_prior'])
            and r['free0'].min()>=-EPS,'Opening physical levels')
    if j==1:
        close(r['Q0'],r['q_scale'])
        close(r['H1'],r['ratio']*r['q_scale'])
        close(r['flex_prior'],0.)
        for key,root in zip(('S0','free0','held0','reserve0'),('stock','free','held','reserve')):
            close(r[key],r['root_'+root])
    else:
        for k in ('S0','Q0','free0','held0','reserve0','H1','flex_prior'):
            close(r[k],np.repeat(r[k][::8],8))
        require(r['flex_prior'].min()>0.,'Intermediate actual shipment')
        close(r['held0'],r['root_held'])
        close(r['S0'],A*r['root_stock']+r['Q0']-(1.-R+A*R)*C-r['flex_prior'])
        close(r['free0'],A*r['root_free']+r['Q0']-(1.-E)*C-r['reserve0']-r['flex_prior'])
    require(r['free_floor2'].min()>=-EPS/A**(4-j) and (r['free_floor2']<=r['free2']+EPS).all(),
            'Full descendant floors in target units')
    close(r['free_floor'],np.minimum(r['free'],r['free_floor2'].min(1)/A))
    close(r['root_free_floor'],floor(r,j))


def check_physical(r):
    for suffix,old in (('','0'),('2','')):
        def new(key):
            return r[key+suffix]
        def left(key):
            return r[key][:,None] if suffix else r[key]
        I,J = new('free'),left('free'+old)
        d = left('share')
        require((I>=-left('itol')).all() and (new('Q')>=new('batch')-TOL).all()
                and all(new(k).min()>=0. for k in ('held','reserve','picked','flex','batch','U')),
                'Free inventory and physical accounts')
        due = np.broadcast_to(A*left('reserve'+old)/E,I.shape)
        close(R*due,(1.-E)*new('held')+E*left('held'+old))
        close(new('picked'),due-new('held')+A*left('held'+old))
        close(new('batch'),(1.-E)*due+new('reserve'))
        close(new('S'),I+new('held')+new('reserve'))
        close(new('S'),A*left('S'+old)+new('Q')-new('picked')-new('flex'))
        close(I,A*J+new('Q')-new('batch')-new('flex'))
        close(new('U'),left('u')*np.maximum(d*(new('Q')-new('reserve')-I)-(1.-d)*A*J,0.))


def check_finance(r):
    M,w = r['M'],r['w']
    close(r['mass'],M.mean(1))
    close(r['bond'],r['mass'],TOL)
    close(w,M/M.sum(1,keepdims=True))
    close(r['planned'],(w*r['Q2']).sum(1),TOL)
    close(r['value'],(w*r['P2']).sum(1))
    h,L,gap = r['position'],r['volume'],r['value']-r['F']
    close(r['wedge'],gap)
    close(r['side'],np.sign(h)*(np.abs(np.abs(h)-L)<=TOL))
    close(r['interval'],h-np.clip(h+gap,-L,L))
    close(r['regret'],L*np.abs(gap)-h*gap)
    require((np.abs(h)<=L+TOL).all() and all(np.abs(r[k]).max()<=TOL for k in ('interval','regret','kkt'))
            and np.abs(r['kkt']/r['q_scale']).max()<=TOL,'Producer position and opportunity cost')
    g,I = r['g'],r['free']
    close(g,src.gradient(r))
    gates = src.terms.renewal.s.stock.kkt(I,g,r['qref'],r['pref'])
    require((g>=-r['gtol']).all() and all(np.abs(eq).max()<=TOL for eq in (*gates,I*g,np.minimum(I,g))),
            'Original inventory gates')


def validate(r,day):
    n,j = size(day),lag(day)
    require(set(r)==set(FIELDS+CHILDREN),'All parent and realization columns')
    for k,y in r.items():
        require(y.shape==((n,8) if k in CHILDREN else (n,)) and y.dtype==np.float64
                and np.isfinite(y).all(),'Finite ordered field '+k)
    for k in 'Q0 S0 Q P S F H1 planned bond mass M w P2 Q2 S2 volume unit qref pref q_scale spot_scale'.split():
        require(r[k].min()>0.,'Positive '+k)
    close(r['pair'],np.repeat(np.arange(8),n//8))
    close(r['parent'],np.tile(np.arange(n//8),8))
    close(r['lag'],j)
    close(r['tol'],TOL)
    close(r['a'],A)
    close(r['itol'],TOL*np.minimum(1.,r['qref']))
    close(r['gtol'],TOL*np.minimum(1.,r['pref']))
    require((r['share']>0.).all() and (r['share']<=1.).all() and r['u'].min()>0.
            and r['k'].min()>=0.,'Original inventory gradient parameters')
    check_opening(r,j)
    check_physical(r)
    check_finance(r)
    return r


def extract(t,x,v,j,pair,survey):
    k,n,m = j-1,8**(j-1),t.m
    p = m.p
    require(m.loss==A and m.e==m.late==E and m.pickup_r==R and m.tau==.5 and m.title_excluded==0.,
            'Original D date, title and batch rule')
    floor2 = src.pair.cells.extract(t,x,v,j)['free_floor']
    root = x[0][0]
    close(root[[4,5,17,19]],[m.c0.q,m.c0.commitment,survey['ratio']*m.c0.q,m.c0.commitment])
    root_held,root_reserve = R*root[5],E*root[19]/A
    z = t.allocation(x[k],v[k])
    raw = src.pair.cells.supply.measure(t,x[k],z)
    close(z['held'],R*x[k][:,5])
    close(z['U'],m.u*z['hurry'])
    close(z['due'],x[k][:,19])
    reserve = z['client']+z['earmarked']
    r = dict(Q0=x[k][:,4],H1=x[k][:,17],free0=x[k][:,18],held0=z['held_old'],reserve0=E*x[k][:,19]/A,
             P=z['spot'],Q=z['q'],S=z['plant_stock'],free=z['inv'],held=z['held'],reserve=reserve,
             batch=raw['batch'],picked=z['picked'],flex=z['ds'],U=z['U'],planned=z['planned'],
             free_floor2=floor2.reshape(n,8),parent=np.arange(n,dtype=float))
    r['S0'] = r['free0']+r['held0']+r['reserve0']
    r['free_floor'] = np.minimum(r['free'],r['free_floor2'].min(1)/A)
    flex_prior = 0.
    if k:
        previous = t.allocation(x[0],v[0])
        flex_prior = previous['ds'][0]
        src.prior.orders._forecast(p,previous['consumption'][:,1],z['consumption'][:,1],
                                   previous['planned'],z['q'])
        first,_ = src.levels(t,x[k],z,previous,src.pair.cells.supply.measure(t,x[0],previous)['ore'])
        for field,y in first.items():
            close(y,r[field])
        close(r['S0'],previous['plant_stock'][0])
        close(r['reserve0'],previous['client'][0]+previous['earmarked'][0])
    rows = src.settlement.rows
    full,f = rows._successors(t,x[k],z,x[j],v[j])
    later,_ = src.levels(t,x[j],f,z,raw['ore'])
    r.update({key+'2':y.reshape(n,8) for key,y in later.items()})
    risk = rows.risk.risk(t,z,full)
    kernel = rows.risk.screen.risk
    values,_,disc = kernel.pricing(p,z,full)
    w = src.prior.orders._forecast(p,z['consumption'][:,1],f['consumption'][:,1],z['planned'],f['q'])
    M = p.beta*(z['consumption'][:,1,None]/f['consumption'][:,1].reshape(n,8))**p.gamma[1]
    close(np.repeat(M,2,axis=1),16.*disc[:,:,0])
    eq = kernel.src.projected(z['h'],z['forward'],values,t.volume,t.unit)
    h,gap = z['h'][:,0],risk['limit_I']
    r.update(bond=z['bond_price'],F=z['forward'],M=M,w=w,mass=risk['mass_I'],position=h,
             value=risk['value_I'],side=risk['side_I'].astype(float),wedge=gap,kkt=eq[:,1],
             interval=h-np.clip(h+gap,-t.volume,t.volume),regret=t.volume*np.abs(gap)-h*gap)
    constants = dict(volume=t.volume,unit=t.unit,a=A,share=m.share,u=m.u,k=m.factor*m.c0.spot/m.c0.q,
                     storage_linear=p.storage_linear,storage_quadratic=p.storage_quadratic,
                     qref=m.qref,pref=m.pref,itol=TOL*min(1.,m.qref),gtol=TOL*min(1.,m.pref),
                     tol=TOL,spot_scale=m.c0.spot,q_scale=m.c0.q,lag=j,pair=pair,flex_prior=flex_prior,
                     root_free=root[18],root_stock=root[18]+root_held+root_reserve,
                     root_held=root_held,root_reserve=root_reserve,**survey)
    r.update({key:np.full(n,value,dtype=float) for key,value in constants.items()})
    r['g'] = src.gradient(r)
    expanded = {key:y.reshape(n,16,*y.shape[1:]) for key,y in full.items()}
    gates = src.terms.renewal.s.stock.kkt(r['free'],r['g'],m.qref,m.pref)
    for scaled,gate in zip((True,False),gates):
        native = m.conditions(x[k],z,expanded,scaled,m.prob).reshape(n,m.nu)
        close(native[:,19],r['g']/(m.pref if scaled else 1.))
        submitted = t.equations(x[k],z,f,scaled)
        close(submitted[:,19],gate)
        close(submitted[:,11],r['kkt']/(m.c0.q if scaled else 1.))
        require(np.abs(submitted).max()<=TOL,'Original scaled and raw parent conditions')
    return r


def link(r,target,ref,day):
    i = ref['day']==day
    for k in ('pair','parent','w'):
        close(r[k],ref[k][i])
    close(ref['q_base'][i],r['Q2']/r['Q'][:,None])
    close(ref['h_base'][i],r['planned']/r['Q'])
    for k,field in [('P','P0'),('Q','Q0'),('S','S0'),('free','free0'),('planned','H1')]:
        close(np.repeat(r[k],8),target[field])
    for field in src.CHILDREN:
        if field.endswith('2'):
            close(r[field].ravel(),target[field[:-1]])


def stream(study,lab,edition):
    src.prior.verify(read(src.prior.PUBLIC))
    news = surveys(study,edition)
    seq = src.prior.archive.generate(study/'交付与存量_20261226',study/'交付与货权_20261227',
                                     'i1_near',edition,0,1)
    archived = src.load(lab,edition)
    with np.load(lab/'plan755'/(edition+'.npz'),allow_pickle=False) as f:
        ref = {k:f[k] for k in ('day','pair','parent','w','q_base','h_base')}
    require(ref['w'].shape==(232,8),'Complete #755 reference roster')
    for day in DAYS:
        stamp,target = next(archived)
        require(stamp==day,'Signed #760 target panel')
        parts = []
        for pair in range(8):
            d,key,j,t,(x,v),seal = next(seq)
            require((d,key,j)==(day,pair,lag(day)) and
                    tuple(seal[k] for k in ('id','rule','arm','day','pair','sign','month','layer'))
                    ==(607,'i1_near','both',day,pair,2*pair+1,month(day),j),'Signed D address')
            with src.prior.archive.market.model.installed(t,'both'):
                parts.append(extract(t,x,v,j,pair,news[month(day)]))
        r = {k:np.concatenate([part[k] for part in parts]) for k in FIELDS+CHILDREN if k!='root_free_floor'}
        r['root_free_floor'] = np.full(size(day),floor(r,lag(day)))
        link(r,target,ref,day)
        yield day,validate(r,day)
    require(next(seq,None) is next(archived,None) is None,'Complete signed archives')


def directory(lab,edition):
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private lab and edition')
    folder = lab/'opening764'/edition
    require(folder.resolve()==folder,'Dedicated private directory')
    return folder


def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        require(f.files==ORDER,'Registered fields in order')
        return {k:f[k] for k in f.files}


def summary(source,files):
    require(tuple(files)==DAYS and all(isinstance(h,str) and len(h)==64 for h in files.values()),
            'Ordered per-window digests')
    body = dict(id=764,source=source,counts=COUNTS,sha=files)
    return dict(body,fingerprint=src.pair.fingerprint(body))


def load(lab,edition):
    """Yield the previous model month and its eight scored children per row."""
    folder = directory(lab,edition)
    signed = read(folder/'manifest.json')
    require(signed==summary(signature(),signed['sha']),'Signed #764 panels and current source')
    repeated = {}
    for day in DAYS:
        path = folder/(day+'.npz')
        require(digest(path)==signed['sha'][day],'Signed private panel '+day)
        r = validate(unpack(path),day)
        issue = tuple(r[k][0] for k in SURVEY)
        require(repeated.setdefault(month(day),issue)==issue,'One survey per opening month')
        yield day,r


def build(study,lab,edition):
    source = signature()
    folder = directory(lab,edition)
    folder.mkdir(parents=True,exist_ok=True)
    compare = load(lab,'A') if edition=='B' else None
    files = {}
    for day,check in stream(study,lab,edition):
        path = folder/(day+'.npz')
        require(path.resolve()==path,'Dedicated opening panel')
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**{k:check[k] for k in ORDER})
        stored = unpack(path)
        require(all(np.array_equal(check[k],v) for k,v in stored.items()),'Existing panel must agree')
        files[day] = digest(path)
        if compare is not None:
            earlier,other = next(compare)
            require(earlier==day and all(np.array_equal(check[k],v) for k,v in other.items()),
                    'Same entries and order in A and B')
        print(edition,day,'opening',len(files),flush=True)
    require((compare is None or next(compare,None) is None) and signature()==source,'Full signed source')
    result = summary(source,files)
    path = folder/'manifest.json'
    require(path.resolve()==path,'Dedicated opening manifest')
    if not path.exists():
        write_json(path,result)
    require(read(path)==result,'Immutable private manifest')
    if compare is not None:
        require(result==read(directory(lab,'A')/'manifest.json'),'Identical two-edition digests')
    print('Checked #764',edition,result['fingerprint'],flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--lab',type=Path,required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    args = cli.parse_args()
    build(args.study,args.lab,args.edition)
