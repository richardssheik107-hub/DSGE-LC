"""Close the price and futures wealth fixed point for the moving boundary."""
from pathlib import Path

import numpy as np

from . import high_wealth as hw
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

hr = hw.hr
hs,st,wp = hr.hs,hr.st,hr.wp
FILES = [*hw.FILES,Path(__file__).resolve()]
PLAN = dict(previous=hs.PLAN,designs=[[24,3,'price'],[24,4,'price'],[48,4,'price']],
            sweeps=4,iterations=25,
            rule='Recompute inherited gains at projected spot and re-solve every dated control.')


def settled(m,x,centre,diagnostics=None):
    ref,v,H = centre
    guess = wp.feedback(m,x,ref,v,H)
    gain = m.c0.spot*(x[:,14:16]-ref[14:16])@H[:,12:14].T
    u = guess
    for _ in range(PLAN['sweeps']):
        price = st.budget_graph(m,x,u,'price')[:,4]
        u = guess+gain*(price-guess[:,4])[:,None]
    result = st.budget_graph(m,x,u,'price')
    if diagnostics is not None:
        z = wp.operating(m,x,result)
        before = hw.relative_cash(x,ref,m.c0.spot*(1.+price))
        after = hw.relative_cash(x,ref,z['spot'])
        raw,net,resources = hw.budgets(m,x,z)
        diagnostics.append(dict(n=len(x),cash=hw.peak(after-before),
            map_error=hw.peak(u-hw.affine(x,ref,v,H,after)),budgets=hw.peak(raw),
            settlements=hw.peak(net),resources=hw.peak(resources),
            min_consumption=float(z['consumption'].min())))
    return result


def local(m,centres,t,diagnostics=None):
    centre = tuple(a[t] for a in centres)
    def control(x):
        return settled(m,x,centre,diagnostics)
    def tail(y,levels):
        x = y.reshape(-1,m.ns)
        return wp.operating(m,x,control(x))
    return control,tail


def correct(m,centres,h,mat):
    layers = np.split(mat,[(8**j-1)//7 for j in range(1,h)])
    _,tail = local(m,centres,h)
    gains = st.factor(m,centres,h,tail)
    case = [(0.,None)]*h
    trace = []
    for j in range(PLAN['iterations']):
        states,errs,norm = st.ot.evaluate(m,tail,centres[0][:1],case,layers)
        trace.append(norm)
        if (max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9) or j+1==PLAN['iterations']:
            break
        layers = st.backward(m,layers,states,errs,gains)
    return np.vstack(layers),trace


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    orig = read(path/'solve.json')
    check_hashes(orig,hs.FILES)
    require(orig['role']==role and orig['sign']==sign and orig['plan']==hs.PLAN and
            orig['policy']==digest(path/'centred.npz'),'Parent rule')
    m,_ = st.c.load(root,hs.PLAN['roles'][role])
    rec = dict(plan=PLAN,role=role,sign=sign,sha256_lf=fingerprints(FILES),
               parent=orig['policy'],source=digest(path/'solve.json'),cases={})
    bank = {}
    with np.load(path/'centred.npz',allow_pickle=False) as d:
        for i,amount in enumerate(hs.PLAN['amounts']):
            for T,h,mode in PLAN['designs']:
                name = f'i{i}_t{T}'
                keys = [name+'_'+k for k in ('state','control','slope')]
                bank.update({k:d[k] for k in keys})
                label = hs.tag(i,T,h,mode)
                mat,trace = correct(m,[bank[k] for k in keys],h,d[label])
                require(np.isfinite(mat).all(),'Saved controls')
                rec['cases'][label] = dict(trace=trace,max_update=hw.peak(mat-d[label]))
                bank[label] = mat
                print(key,label,len(trace),max(trace[-1]['raw']),flush=True)
    file = folder/'centred.npz'
    with file.open('xb') as stream:
        np.savez(stream,**bank)
    rec['policy'] = digest(file)
    write_json(folder/'solve.json',rec)


if __name__=='__main__':
    a = hs.cli()
    run(a.root,a.src,a.out,a.role,a.sign)
