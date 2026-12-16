"""Disclosed lags missing from first comparison, no edits to defaults."""
from common import *
from model_tests import calc,setup
from dataclasses import replace
from decisions import decomposition
from model.dsge.local_projection import LocalProjection
from model.dsge.linear_re import solve_linear,linear_irfs
import itertools,traceback
def run():
    ref=pd.read_csv(REPO/'results/cost_sensitivity_20261210/cost_irfs.csv')
    table=[];rows=[];details={};raw=[];parts=[]
    for L,R,rho,s in itertools.product([16,17,24],[2,3,12],[.75,.98],[.001,.0005]):
        tag=f'L{L}_R{R}_r{int(rho*100)}_s{int(s*1e6)}'
        conf=dict(L=L,ramp='base',rho=rho,share=.4,sigma=s,id=tag)
        base=setup(conf)
        rw=base.ramp_weights if R==2 else tuple(np.arange(1,R+1)/(R+1))
        p=replace(base,congestion=.10/(L-1),ramp_weights=rw)
        conf['ramp']='base' if R==2 else 'linear'+str(R)
        try:
            d,z,r,dt=calc(conf,p,ref)
            m=LocalProjection(p);sol=solve_linear(m,[d['hI'],d['hD']])
            pts=decomposition(m,sol,linear_irfs(m,sol,37),tag)
            parts+=pts
            d.update(R=R,bound=p.chi_j-2*p.congestion*sum(p.beta**(.5*np.arange(1,L))))
            table.append(d);rows.append(z);raw+=r;details[tag]=dt
            print(tag,d['optimizer'],d['linear_ok'],d['domain_ok'],d['failed'],flush=True)
        except Exception as ex:
            table.append(dict(**conf,R=R,solved=False,reason=str(ex)))
            details[tag]=dict(exception=traceback.format_exc())
            print(tag,'FAIL',ex,flush=True)
    t=write(table,'project_check')
    if rows:
        write(pd.concat(rows,ignore_index=True),'project_irf');write(raw,'project_raw')
        write(parts,'project_decision')
    put(details,'project_detail')
    print('solved',sum(t.solved),'of',len(t),len(raw))
if __name__=='__main__':run()
