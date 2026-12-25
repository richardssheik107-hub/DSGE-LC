"""#469. Check customer inclusion and the pre-bulletin curve together."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import live_custody_cone as cone, live_joint_quotes as j
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_dual_custody_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*cone.FILES,cone.OUT,*j.FILES,j.OUT,DOC,Path(__file__).resolve()]))
ck = cone.ck
cr = ck.cr
c = j.c
equal = j.equal
K = cone.K
METHODS = [*j.NEW,'combined']


def probabilities(raw,prior,signal,h,sigma,method):
    if method=='kernel':
        ratio = (raw[:,:,0]-signal[0])/sigma
        logp = -.5*ratio**2
    else:
        r = raw[:,:,[0,3]]-signal
        # Conditional regression form, algebraically identical to the full quadratic.
        slope = h[0,1]/h[0,0] if method=='joint' else 0.
        variance = h[1,1]-slope*h[0,1]
        require(variance>0.,'Spread innovation variance')
        logp = -.5*(r[:,:,0]**2/h[0,0]+(r[:,:,1]-slope*r[:,:,0])**2/variance)
    logp += np.log(prior)[:,None]
    w = np.exp(logp.ravel()-logp.max())
    return w/w.sum()


def reconstruct(study,version,archive,names,base_curve,expected):
    market = c.load(study,version)
    quotes,_ = j.markets(study,version,market)
    dates,_,source,price,_ = market
    signals,scale,h = quotes['close']
    y = source['spot_close'][:12]
    plans,_ = c.sc.sources()
    grid = np.linspace(0.,1.,K+1)
    collected = []
    last = None
    for n,(name,(tag,mode,depth,i,key,_)) in enumerate(zip(names,plans,strict=True)):
        if last!=(tag,mode,depth):
            if last:
                del t,x,v
            t,x,v,frozen = c.sc.recovered(study,version,archive,tag,mode,depth)
            last = (tag,mode,depth)
        require(frozen==key and name==f'{tag}_{mode}_{depth}_{i}','All priced histories')
        z,raw = c.layer(t,x,v,i)
        mass = c.sc.probabilities(z,y[:,1],y[:,0],'both')
        weights = np.stack([probabilities(raw,mass[k],signals[k],scale[k]*h,
                    price['close'][2][k],method) for method in j.NEW for k in range(12)])
        equal(weights@raw[:,:,1:].reshape(-1,3),expected[:,n].reshape(-1,3))
        before,after = [t.allocation(x[k],v[k]) for k in [i,i+1]]
        inputs = []
        for m,s in enumerate((before,after)):
            for col in (s['physical']-s['client'],s['client']):
                inputs.append(col if m else np.repeat(col,8))
        curve,limit = cr.evaluate(inputs,weights,grid)
        equal(curve[:,0:12],base_curve[:,n])
        require(limit<=read(cr.OUT)['max_error']*(8.*cr.N**2)+1.e-10,'Common curvature')
        collected.append(curve.reshape(len(grid),len(j.NEW),12))
        print(name,flush=True)
    result = np.stack(collected,axis=2)
    equal(result[-1],expected[:,:,:,1])
    return result


def full_check(row,production,physical,changes,r,p,moves):
    proof = json.loads(row['witness'])
    w = np.array(proof['weights'])
    a = proof['alpha']
    actual = r.copy()
    if row['clock']=='movable':
        actual[[1,3]] += moves@np.array(proof['endpoints'])
    elif row['clock']=='proportional':
        actual = p.copy()
    y,stock,b = (w@production.transpose(2,0,1))
    # Changed count is measured on each branch before any integration.
    smm = w@changes[row['index']]
    equal(stock,w@physical)
    base = actual.copy()
    base[[2,3]] += a*y
    gains = []
    for steel in (stock,smm):
        delta = a*np.stack([steel,smm,steel,smm,y,y,b])
        g = ((base**2-(base-delta)**2).sum(1))/(r*r).sum(1)
        equal(g[[1,6]],proof['gains'])
        require(min(g[1],g[6])>P['margin'],'Reproduce original two gains')
        gains.append(float(min(g)))
    return gains


def run(study,version,archive):
    earlier = cone.validate(read(cone.OUT))
    ref = j.validate(read(j.OUT))
    names,r,p,pred,moves,_ = ck.inputs(study,version)
    root = study/'实据校核_20261225'
    sample = rows(root/('两约联合'+version)/'response.csv',ref['local_sha256']['response.csv'])
    archive_rows = rows(root/('客户调查'+version)/'curves.csv',read(cr.OUT)['local_sha256']['curves.csv'])
    saved = np.asarray([[float(x['m'+str(k)]) for k in range(12)] for x in archive_rows])
    saved = saved.reshape(len(names),K+1,12).transpose(1,0,2)
    observed = {(x['method'],x['name'],x['month']):[float(x[k]) for k in ['quantity','stock','basis']]
                for x in sample if x['quote']=='spot_close'}
    actual = np.array([[[observed[key,n,t] for t in cr.mb.stock.T[:12]] for n in names] for key in j.NEW])
    equal(actual[0],pred)
    projections = reconstruct(study,version,archive,names,saved,actual)
    curvature = max(float(row['curvature']) for row in archive_rows)
    table,summary,ledgers = [],{},[]
    for scope in ['dynamic','all']:
        mask = np.asarray([scope=='all' or t.endswith('_6_3') for t in names])
        summary[scope] = {}
        for label in METHODS:
            take = [i for i,k in enumerate(j.NEW) if label in ('combined',k)]
            u = projections[:,take][:,:,mask].reshape(K+1,-1,12)
            v = actual[take][:,mask].reshape(-1,12,3)
            proof = []
            out = cone.inspect(scope,u,curvature,r,p,v[:,:,2],moves,proof)
            if label=='kernel':
                require(out==earlier['groups'][scope],'Full reproduction of first screen')
            for row in proof:
                gains = full_check(row,v,u[-1],u,r,p,moves) if row['witness'] else ['','']
                table.append(dict(method=label,**row,steel_full=gains[0],common=gains[1]))
            for clock,groups in out['cases'].items():
                groups['seven'] = [sum(int(item[key]>P['margin']) for item in table
                    if item['method']==label and item['scope']==scope and item['clock']==clock
                    and item['witness']) for key in ['steel_full','common']]
                require(groups['tail']<K,'Retain full-custody exclusions from the two-quote test')
            summary[scope][label] = out
    for k,method in enumerate(j.NEW):
        for i,name in enumerate(names):
            for b,row in enumerate(projections[:,k,i]):
                ledgers.append(dict(method=method,name=name,index=b,**{f'm{a}':q for a,q in enumerate(row)}))
    return dict(sha256_lf=fingerprints(FILES),cases=summary,records=[len(table),len(ledgers)]),{
              'screen.csv':table,'change.csv':ledgers}

def validate(report):
    check_hashes(report,FILES)
    old = cone.validate(read(cone.OUT))
    j.validate(read(j.OUT))
    require(report['records']==[2*4*3*(K+1),3*14*(K+1)] and
            list(report['cases'])==['dynamic','all'],'All actual branches')
    for scope,panel in report['cases'].items():
        require(list(panel)==METHODS,'All signals and union')
        for method,t in panel.items():
            require(t['vertices']>0 and list(t['cases'])==cone.CLOCKS,'Feasible simplex')
            for clock,x in t['cases'].items():
                require(set(x)=={'seven','upper','tail','excluded','largest','witnesses'} and
                    0<=x['tail']<K and K-x['tail']<=x['excluded']<=K and
                    0<=x['witnesses']<=x['largest']+1<=x['tail'] and
                    (x['witnesses']==0)==(x['largest']==-1) and
                    len(x['seven'])==2 and min(x['seven'])>=0 and max(x['seven'])<=x['witnesses'],
                    'Scopes and paired reduction')
                if method=='kernel':
                    require({k:v for k,v in x.items() if k!='seven'}==old['groups'][scope]['cases'][clock],
                            'Original comparison')
                if method!='combined':
                    group = panel['combined']['cases'][clock]
                    require(x['largest']<group['tail'],'Nested direction sets')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(all(not f.resolve().is_relative_to(ROOT) for f in [args.dest,args.archive]),'Private proof')
    result,tables = run(args.study,args.version,args.archive)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
