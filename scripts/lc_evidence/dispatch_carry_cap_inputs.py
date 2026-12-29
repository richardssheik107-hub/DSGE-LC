"""#760. Unscaled carry, production and futures inputs on the original D addresses."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_pair_inputs as pair, dispatch_settlement_release as settlement,
               dispatch_carry_terms as terms, dispatch_carry_states as states)
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_carry_cap_inputs_20261229.json'
FILES = list(dict.fromkeys([*pair.FILES,*settlement.FILES,settlement.PUBLIC,*terms.FILES,
                            *states.FILES,REG,Path(__file__).resolve()]))
DAYS, prior, close = pair.CALENDAR, pair.prior, pair.close
FIELDS = ('Q0 P0 free0 S0 Q P F free S held reserve batch picked flex U planned H1 bond mass '
          'position volume unit side value wedge kkt interval regret g a share u k storage_linear '
          'storage_quadratic qref pref itol gtol tol spot_scale q_scale').split()
CHILDREN = 'M w P2 Q2 free2 S2 held2 reserve2 batch2 picked2 flex2 U2'.split()
COUNTS = dict(months=22,roots=176,parents=232,targets=1856,retained=14848,expanded=29696,overlap=1728)
TOL = 1.e-8


def signature():
    s = read(REG)
    base = read(pair.REG)
    require(s['id']==760 and s['fields']==FIELDS and s['children']==CHILDREN and s['checks']==COUNTS
            and s['tolerance']==TOL and s['ledger']==pair.EPS and pair.COUNTS['first']==COUNTS['overlap']
            and all(s[k]==base[k] for k in ('calendar','excluded','delayed','rule','arm'))
            and len(DAYS)==22 and sum(size(d) for d in DAYS)==1856,'Registered #760 input contract')
    return pair.fingerprint(fingerprints(FILES))


def size(day):
    return 512 if day=='2026-03' else 64


def gradient(r):
    a,d,k = (r[k] for k in ('a','share','k'))
    local = (r['P']-d*r['U']+r['storage_linear']+r['storage_quadratic']*r['free']
             +k*(r['free']-r['free0']))
    payoff = a[:,None]*(r['P2']+(1.-d[:,None])*r['U2'])+k[:,None]*(r['free2']-r['free'][:,None])
    return local-(r['M']*payoff).mean(1)


def validate(r,n):
    require(set(r)==set(FIELDS+CHILDREN) and n>0 and n%8==0,'Complete target ledger')
    for k,y in r.items():
        require(y.shape==((n,8) if k in CHILDREN else (n,)) and y.dtype.kind=='f'
                and np.isfinite(y).all(),'Finite ordered field '+k)
    for k in 'Q0 P0 S0 Q P S F H1 planned bond mass M w P2 Q2 S2 volume unit qref pref q_scale spot_scale'.split():
        require(r[k].min()>0.,'Positive '+k)
    close(r['tol'],TOL)
    close(r['a'],pair.A)
    close(r['itol'],TOL*np.minimum(1.,r['qref']))
    close(r['gtol'],TOL*np.minimum(1.,r['pref']))
    for suffix,old in (('','0'),('2','')):
        def get(key):
            return r[key+suffix]
        def expand(key):
            return r[key][:,None] if suffix else r[key]
        a,d = expand('a'),expand('share')
        I,J = get('free'),expand('free'+old)
        require(np.all(I>=-expand('itol')) and (get('Q')>=get('batch')-TOL).all()
                and all(get(k).min()>=0. for k in ('held','reserve','picked','flex','batch','U')),
                'Physical accounts and free inventory floor')
        close(get('S'),I+get('held')+get('reserve'))
        close(get('S'),a*expand('S'+old)+get('Q')-get('picked')-get('flex'))
        close(I,a*J+get('Q')-get('batch')-get('flex'))
        close(get('U'),expand('u')*np.maximum(d*(get('Q')-get('reserve')-I)-(1.-d)*a*J,0.))
    M,w = r['M'],r['w']
    close(r['mass'],M.mean(1))
    close(r['bond'],r['mass'],TOL)
    close(w,M/M.sum(1,keepdims=True))
    close(r['planned'],(w*r['Q2']).sum(1),TOL)
    close(r['value'],(w*r['P2']).sum(1))
    h,L = r['position'],r['volume']
    gap = r['value']-r['F']
    close(r['wedge'],gap)
    close(r['side'],np.sign(h)*(np.abs(np.abs(h)-L)<=TOL))
    close(r['interval'],h-np.clip(h+gap,-L,L))
    close(r['regret'],L*np.abs(gap)-h*gap)
    require((np.abs(h)<=L+TOL).all() and all(np.abs(r[k]).max()<=TOL for k in ('interval','regret','kkt'))
            and np.abs(r['kkt']/r['q_scale']).max()<=TOL,'Near-market position tests')
    g,I = r['g'],r['free']
    close(g,gradient(r))
    require((g>=-r['gtol']).all() and np.abs(I*g).max()<=TOL and np.abs(np.minimum(I,g)).max()<=TOL
            and np.abs(np.minimum(I/r['qref'],g/r['pref'])).max()<=TOL,'Original inventory gates')
    return r


def levels(t,x,z,prev,ore):
    raw = pair.cells.supply.measure(t,x,z)
    close(raw['ore_open'],np.repeat(ore,8,axis=0))
    close(x[:,4],np.repeat(prev['q'],8))
    close(x[:,17],np.repeat(prev['planned'],8))
    close(x[:,18],np.repeat(prev['inv'],8))
    close(z['held_old'],np.repeat(prev['held'],8))
    close(z['held'],t.m.pickup_r*x[:,5])
    close(z['picked'],x[:,19]-z['held']+t.m.loss*z['held_old'])
    close(z['U'],t.m.u*z['hurry'])
    reserve = z['client']+z['earmarked']
    close(raw['batch'],(1.-t.m.e)*x[:,19]+reserve)
    require((raw['defer']==0.).all() and (raw['backlog']==0.).all(),'No delayed production in D')
    return dict(P=z['spot'],Q=z['q'],S=z['plant_stock'],free=z['inv'],held=z['held'],reserve=reserve,
                batch=raw['batch'],picked=z['picked'],flex=z['ds'],U=z['U']),raw['ore']


def extract(t,x,v,j):
    m,n = t.m,8**j
    p = m.p
    b = t.allocation(x[j-1],v[j-1])
    z = t.allocation(x[j],v[j])
    full,f = settlement.rows._successors(t,x[j],z,x[j+1],v[j+1])
    risk = settlement.rows.risk.risk(t,z,full)
    w0,w = (prior.orders._forecast(p,left['consumption'][:,1],right['consumption'][:,1],
                                  left['planned'],right['q']) for left,right in ((b,z),(z,f)))
    parent = pair.cells.supply.measure(t,x[j-1],b)
    r,ore = levels(t,x[j],z,b,parent['ore'])
    later,_ = levels(t,x[j+1],f,z,ore)
    r.update({key+'2':y.reshape(n,8) for key,y in later.items()})
    kernel = settlement.rows.risk.screen.risk
    values,_,disc = kernel.pricing(p,z,full)
    M = p.beta*(z['consumption'][:,1,None]/f['consumption'][:,1].reshape(n,8))**p.gamma[1]
    close(np.repeat(M,2,axis=1),16.*disc[:,:,0])
    eq = kernel.src.projected(z['h'],z['forward'],values,t.volume,t.unit)
    h,gap = z['h'][:,0],risk['limit_I']
    r.update(Q0=x[j][:,4],P0=np.repeat(b['spot'],8),free0=x[j][:,18],S0=np.repeat(b['plant_stock'],8),
             H1=x[j][:,17],planned=z['planned'],bond=z['bond_price'],F=z['forward'],M=M,w=w,
             mass=risk['mass_I'],position=h,value=risk['value_I'],side=risk['side_I'].astype(float),
             wedge=gap,kkt=eq[:,1],interval=h-np.clip(h+gap,-t.volume,t.volume),
             regret=t.volume*np.abs(gap)-h*gap)
    constants = dict(volume=t.volume,unit=t.unit,a=m.loss,share=m.share,u=m.u,k=m.factor*m.c0.spot/m.c0.q,
                     storage_linear=p.storage_linear,storage_quadratic=p.storage_quadratic,
                     qref=m.qref,pref=m.pref,itol=TOL*min(1.,m.qref),gtol=TOL*min(1.,m.pref),
                     tol=TOL,spot_scale=m.c0.spot,q_scale=m.c0.q)
    r.update({key:np.full(n,value,dtype=float) for key,value in constants.items()})
    r['g'] = gradient(r)
    old = states._read((x[j-1],b),states.FIELDS)
    audit = terms.terms(m,{k:np.repeat(y,8) for k,y in old.items()},states._read((x[j],z),states.FIELDS),
                        states._read((x[j+1],f),states.FUTURE))
    close(r['gtol'],audit['gtol']*r['P0'])
    close(r['itol'],audit['itol']*r['Q0'])
    expanded = {k:y.reshape(n,16,*y.shape[1:]) for k,y in full.items()}
    for scaled in (False,True):
        eq = m.conditions(x[j],z,expanded,scaled,m.prob).reshape(n,m.nu)
        close(eq[:,19],r['g']/(m.pref if scaled else 1.))
    return validate(r,n),w0


def link(r,w0,ref,d,pairs):
    i = ref['day']==d
    n = size(d)
    close(ref['pair'][i],np.repeat(np.arange(8),n//64))
    close(ref['parent'][i],np.tile(np.arange(n//64),8))
    close(ref['w'][i],w0)
    close(ref['q_base'][i].ravel(),r['Q']/r['Q0'])
    close(np.repeat(ref['h_base'][i],8),r['H1']/r['Q0'])
    if d in pair.DAYS:
        day,panels = next(pairs)
        require(day==d,'Consecutive signed #758 window')
        close(panels['first']['w'],w0)
        close(panels['second']['w'].reshape(n,8),r['w'])
        for stage,suffix,prev in (('first','','0'),('second','2','')):
            data = panels[stage]
            den = r['Q0'][:,None] if suffix else r['Q0']
            for key,field in [('q','Q'),('stock','S'),*((s,s) for s in ('picked','batch','flex','free'))]:
                y = r[field+suffix]/den
                close(data[key].reshape(y.shape),y)
            close(data['prev_stock'],np.repeat(r['S'+prev]/r['Q0'],8 if suffix else 1)
                  .reshape(data['prev_stock'].shape))


def stream(study,lab,edition):
    prior.verify(read(prior.PUBLIC))
    public = read(settlement.PUBLIC)
    require(public['id']==710 and public['source']==settlement.signature() and public['targets']==1856,
            'Original #710 source')
    seq = prior.archive.generate(study/'交付与存量_20261226',study/'交付与货权_20261227','i1_near',edition,0,1)
    pairs = pair.load(lab,edition)
    with np.load(lab/'plan755'/(edition+'.npz'),allow_pickle=False) as f:
        ref = {k:f[k] for k in ('day','pair','parent','w','q_base','h_base')}
    require(ref['w'].shape==(232,8),'Complete #755 parent roster')
    for d in DAYS:
        parts = []
        for k in range(8):
            stamp,key,j,t,(x,v),seal = next(seq)
            require((stamp,key,j,seal['arm'])==(d,k,2 if d=='2026-03' else 1,'both'),'Signed D opening')
            with prior.archive.market.model.installed(t,'both'):
                parts.append(extract(t,x,v,j))
        r = {k:np.concatenate([data[k] for data,_ in parts]) for k in FIELDS+CHILDREN}
        link(r,np.concatenate([w for _,w in parts]),ref,d,pairs)
        yield d,validate(r,size(d))
    require(next(seq,None) is next(pairs,None) is None,'All and only the signed addresses')


def directory(lab,edition):
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private parent lab directory and edition')
    folder = (lab/'finance760'/edition).resolve()
    require(folder.is_relative_to(lab),'Dedicated private directory')
    return folder


def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        require(f.files==FIELDS+CHILDREN,'Exact fields in registered order')
        return {k:f[k] for k in f.files}


def summary(source,files):
    require(tuple(files)==DAYS and all(isinstance(h,str) and len(h)==64 for h in files.values()),
            'Ordered per-window digests')
    body = dict(id=760,source=source,counts=COUNTS,sha=files)
    return dict(body,fingerprint=pair.fingerprint(body))


def load(lab,edition):
    """Yield the full unscaled flat target ledger for each #755 month."""
    folder = directory(lab,edition)
    signed = read(folder/'manifest.json')
    require(signed==summary(signature(),signed['sha']),'Local and source fingerprints')
    for day in DAYS:
        path = folder/(day+'.npz')
        require(digest(path)==signed['sha'][day],'Signed private panel '+day)
        yield day,validate(unpack(path),size(day))


def build(study,lab,edition):
    source = signature()
    folder = directory(lab,edition)
    folder.mkdir(parents=True,exist_ok=True)
    compare = load(lab,'A') if edition=='B' else None
    files = {}
    for day,check in stream(study,lab,edition):
        path = folder/(day+'.npz')
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**check)
        stored = unpack(path)
        require(all(np.array_equal(check[k],v) for k,v in stored.items()),'Existing panel must agree')
        files[day] = digest(path)
        if compare is not None:
            earlier,other = next(compare)
            require(earlier==day and all(np.array_equal(check[k],v) for k,v in other.items()),
                    'Same entries and order in A and B')
        print(edition,day,'carry',len(files),flush=True)
    require((compare is None or next(compare,None) is None) and signature()==source,'Full second archive')
    result = summary(source,files)
    f = folder/'manifest.json'
    if not f.exists():
        write_json(f,result)
    require(read(f)==result,'Private manifest is immutable')
    if compare is not None:
        require(result==read(directory(lab,'A')/'manifest.json'),'Identical two-edition file digests')
    print('Checked #760',edition,result['fingerprint'],flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--lab',type=Path,required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    args = cli.parse_args()
    build(args.study,args.lab,args.edition)
