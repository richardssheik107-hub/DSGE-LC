"""量化开工率的发布精度。只改变观察和舍入，重放原35个月的一阶载荷。"""
from probe_moments import *
def data_moments():
    x=monthly()
    g=take('开工与产量').set_index('month')
    basis=read('tenor_stock').query("method=='10th'").copy()
    assert len(basis)==21
    basis.index=basis.t.str[:7]
    defl=x.cpi
    y={'P_actual':np.log(x.P/defl).diff(),'Q_book':np.log(x.Q).diff(),
       'Q_report':np.log(g.total_t).diff(),'U_report':np.log(g.util_pct).diff(),
       'M_sc_proxy':np.log(x.sc_cost/defl).diff(),'M_mica_proxy':np.log(x.mica_cost/defl).diff(),
       'M_ore_only':np.log(x.sc6_cny/defl).diff(),
       'B_tenth':np.log(basis.F/basis.P)}
    return pd.DataFrame(y,index=x.index)
def main(synthetic_dates=None):
    x=take('局部扰动核');raw=take('局部扰动配置')
    check=[];mon=[];gaps=[];ampl=[];scales=[]
    if synthetic_dates is None:
        hist=data_moments()
        emit(hist.reset_index(),'历史变化尺度')
    else:
        hist=pd.DataFrame(index=synthetic_dates)
        assert hist.shape==(T,0)
    for L in SPEC['L']:
        core=x.query("term=='center' and L==@L")
        ss=raw.query("term=='center' and L==@L").iloc[0]
        u=100*ss.ss_Q/ss.ss_K_effective
        h=series(core)
        linear=observed(h,'exact')
        obs=range(2,T);dv=u*h[2]
        bounds=np.sum(np.abs(dv),axis=1)
        rng=np.random.default_rng(SPEC['testseed'])
        n=SPEC['N_MC']
        signs=(2*rng.integers(0,2,size=(n,J),dtype=np.int8)-1).astype(float)
        v=signs@dv.T
        assert max((np.abs(v)-bounds).max(axis=0))<=1.e-12
        for t in range(T):
            # Independent bound by impulse summation and sign choices attaining each endpoint.
            bound=u*core[core.month<=t].U.abs().sum()
            assert abs(bound-bounds[t])<1e-12
            hd=np.sign(dv[t]);hd[hd==0]=1
            assert abs(hd@dv[t]-bound)<1e-12
            mon.append(dict(L=L,t=t,eligible=t>=2,date=str(hist.index[t]),u0_pct=u,bound_pp=bound,
                 lower=u-bound,upper=u+bound,sd_pp=np.linalg.norm(dv[t]),round_low=np.floor(u-bound+.5),
                 round_high=np.floor(u+bound+.5),min_draw_pp=v[:,t].min(),max_draw_pp=v[:,t].max()))
        for step in [1.,.1,.01]:
            a=u+v[:,2:];y=step*np.floor(a/step+.5)
            dy=np.diff(y,axis=1);dx=np.diff(a,axis=1)
            # The unknown fractional position sensitivity shifts only the reporting grid, not the model.
            grid=step*np.floor((v[:,2:]+step*rng.uniform(-.5,.5,(n,1)))/step+.5)
            dd=np.diff(grid,axis=1)
            low=step*np.floor((u-bounds[2:].max())/step+.5)
            high=step*np.floor((u+bounds[2:].max())/step+.5)
            check.append(dict(L=L,n=n,interval_pp=step,center_pct=u,all_paths_lower=u-bounds[2:].max(),
                all_paths_upper=u+bounds[2:].max(),min_rounded=low,max_rounded=high,
                guaranteed_flat=(high==low),changed_paths=(np.ptp(y,axis=1)>1.e-8).sum(),
                changes_seen=(abs(dy)>1.e-8).sum(),changes_total=dy.size,observed_nonzero=(abs(dy)>1.e-8).mean(),
                shifted_nonzero=(abs(dd)>1.e-8).mean(),shifted_changed_paths=(np.ptp(grid,axis=1)>1.e-8).sum(),
                rmse_pp=np.sqrt(np.mean((dy-dx)**2)),rms_true_pp=np.sqrt(np.mean(dx**2)),
                sign_agreement=np.mean(np.sign(dx)==np.sign(dy))))
        for key in hist:
            j=Y.index(key[0]);visible=hist[key].notna().to_numpy()
            ideal=np.sum(linear[j,visible]**2)/visible.sum()
            real=np.mean(hist.loc[visible,key]**2)
            gaps.append(dict(L=L,measurement=key,first=hist.index[visible][0],last=hist.index[visible][-1],
                obs=int(visible.sum()),rms_actual=np.sqrt(real),rms_theory=np.sqrt(ideal),ratio=np.sqrt(real/ideal)))
        for nm,df in core.groupby('shock'):
            row=df[df.month==0].iloc[0]
            ampl.append(dict(L=L,shock=nm,signal=row.U*u,P_pct=row.P*100,Q_pct=row.Q*100,
                K_pct=row.K_effective*100,U_pp_peak=df.U.abs().max()*u,peak_month=int(df.loc[df.U.abs().idxmax(),'month'])))
        # Independent-design diagnostic, finite moments under finite rounding. Keep rounded zeros.
        for step in [0.,1.,.1,.01]:
            st=u+v[:,2:]
            rounded=step*np.floor(st/step+.5) if step>0 else st
            diff=np.diff(np.log(rounded),axis=1)
            vals={'P':signs@linear[0,3:].T,'Q':signs@linear[1,3:].T,'U':diff}
            for var,w in vals.items():
                scales.append(dict(L=L,step_pp=step,pair=var+'U',n=n,monthly_n=diff.shape[1],
                    cross=np.mean(w*diff),sd=np.std(np.mean(w*diff,axis=1),ddof=1)))
    emit(mon,'负荷精度界')
    emit(ampl,'负荷幅度')
    if synthetic_dates is None:emit(gaps,'模拟与历史尺度')
    emit(scales,'取整后的矩')
    w=emit(check,'开工率显示精度')
    print(w[['L','interval_pp','all_paths_lower','all_paths_upper','guaranteed_flat','changed_paths','observed_nonzero','shifted_nonzero','sign_agreement']].round(6))
if __name__=='__main__':main()
