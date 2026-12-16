"""实物、成本和采购分别保存。企业生产量、分部合计和其他工厂的设计系数禁止拼接为单厂成本。"""
from cost_store import *
def run():
    jl=pages('SSE_MICA');w=pages('JI_AR24');yh=pages('YH_AR25')
    def test(blob,pgn,values):
        text=re.sub('[,，\\s]','', ''.join(blob[p] for p in pgn))
        for v in values:
            assert str(v) in text,(pgn,v)
    test(jl,[209,210],['7.5万吨','48000.00','23000.00','18000.00','93.20%','88.51%','85.91%'])
    test(jl,[208],['时点性数据'])
    a=pd.DataFrame(dict(year=[2022,2023,2024],annual_capacity=[18000.,23000.,48000.],
        year_end_capacity=[np.nan,np.nan,75000.],output=[15463.87,20357.62,44735.09],
        industrial=[7030.18,475.49,0.],battery=[8433.69,17537.30,44735.09],
        commissioned=[0.,2344.84,0.],util_pct=[85.91,88.51,93.20],
        sold=[14824.65,18937.22,45980.],sold_battery=[8241.99,15975.30,45980.],
        battery_sales_10k=[316848.55,296427.60,416387.28],
        battery_cost_10k=[82768.54,139997.65,249059.19],
        battery_unit_p=[384431.93,185553.70,90558.35]))
    for f in ('output','battery','industrial','commissioned','sold','sold_battery','battery_sales_10k','battery_unit_p'):
        test(jl,[210],[f'{z:.2f}' for z in a[f] if z!=0])
    test(jl,[371],[f'{z:.2f}' for z in a.battery_cost_10k])
    a['util_calc']=100*a.output/a.annual_capacity
    a['util_using_end']=100*a.output/a.year_end_capacity
    a['difference_pp']=a.util_calc-a.util_using_end
    a['production_identity']=a.output-a.industrial-a.battery-a.commissioned
    a['q_minus_sales']=a.output-a.sold
    a['unit_cost_sold']=10000*a.battery_cost_10k/a.sold_battery
    a['unit_p_calc']=10000*a.battery_sales_10k/a.sold_battery
    a['revenue_gap_10k']=a.battery_sales_10k-a.sold_battery*a.battery_unit_p/10000
    a['output_baseline_annual_capacity']=a.annual_capacity/12
    a['source']='SSE_MICA, 208-210,371'
    assert a.production_identity.abs().max()<.011
    assert (a.util_calc-a.util_pct).abs().max()<=.005
    emit(a,'九岭生产与销售')
    prices=[];users=[]
    def purchase(key,unit,record,cost=False):
        for y,(q,p,*c) in zip((2022,2023,2024),record):
            if not q:continue
            z=dict(year=y,item=key,unit=unit,qty=q*(1.e4 if cost else 1),
                unit_price=p,expense_10k=c[0] if c else np.nan,scope='能源消耗' if cost else '采购',source='SSE_MICA')
            z['ref_pages']='227—228' if cost else '226—227'
            test(jl,[226,227,228],[f'{v:.2f}' for v in (q,p,*c)])
            z['price_recomputed']=1e4*c[0]/z['qty'] if c else np.nan
            z['spend_recomputed_10k']=z['qty']*p/1e4
            if c:
                assert abs(z['price_recomputed']-p)<.1
                z['rounding_10k']=z['spend_recomputed_10k']-c[0]
            prices.append(z)
    purchase('纯碱','吨',[(42019.10,2418.13,10160.79),(55791.43,2277.27,12705.19),(77882.80,1697.86,13223.42)])
    purchase('锂云母精矿','吨',[(101050.47,6556.18),(118020.67,2633.93),(104333.20,1579.39)])
    purchase('锂辉石精矿','吨',[(None,None),(4286.42,8602.98),(46875.31,5448.75)])
    purchase('碳酸锂及粗品','吨',[(None,None),(None,None),(9280.77,71214.85)])
    purchase('电力','千瓦时',[(13610.33,.69,9414.20),(22129.42,.70,15527.16),(31738.43,.67,21377.65)],True)
    purchase('水','吨',[(135.22,2.52,341.08),(198.35,2.24,443.86),(174,1.86,324.36)],True)
    purchase('天然气','立方米',[(3260.54,3.88,12665.77),(5342.86,3.88,20732.61),(7500.79,3.44,25803.71)],True)
    purchase('蒸汽','吨',[(18.94,281,5323.03),(25.20,249.01,6275.89),(30.95,239.23,7404.28)],True)
    z=pd.DataFrame(prices)
    z['quantity_over_output']=z.qty/z.year.map(a.set_index('year').output)
    z['recomputed_gap']=z.price_recomputed-z.unit_price
    emit(z,'九岭投入与单价')
    v=z[z.expense_10k.notna()].copy()
    for nm,d in v.groupby('item',sort=False):
        for ix in (1,2):
            x=d.iloc[ix-1];y=d.iloc[ix]
            dp=(y.price_recomputed-x.price_recomputed)*(y.qty+x.qty)/2.e4
            dq=(y.qty-x.qty)*(y.price_recomputed+x.price_recomputed)/2.e4
            users.append(dict(first=x.year,year=y.year,item=nm,scope=x.scope,unit=x.unit,change_10k=y.expense_10k-x.expense_10k,
                price_10k=dp,quantity_10k=dq,error_10k=y.expense_10k-x.expense_10k-dp-dq,
                pct_price=(y.price_recomputed/x.price_recomputed-1)*100,pct_quantity=(y.qty/x.qty-1)*100))
    ch=emit(users,'九岭量价分解')
    assert ch.error_10k.abs().max()<1e-8
    # Constant 2022 quantities only. Does not include ore or sell-side costs, remains annual.
    l=v.pivot(index='year',columns='item',values='price_recomputed')
    q=v.pivot(index='year',columns='item',values='qty')
    ie=[]
    for scope,cols in [('动力与水',['电力','天然气','蒸汽','水']),('动力水及纯碱',['电力','天然气','蒸汽','水','纯碱'])]:
        for y in l.index:
            w0=q.loc[2022,cols];wt=q.loc[y,cols];p0=l.loc[2022,cols];pt=l.loc[y,cols]
            las=pt@w0/(p0@w0);pas=pt@wt/(p0@wt)
            ie.append(dict(year=y,basket=scope,L_price=las*100,P_price=pas*100,F_price=np.sqrt(las*pas)*100,
                 current_10k=pt@wt/10000,constant_price_10k=p0@wt/10000,source='SSE_MICA 226—228'))
    emit(ie,'九岭固定篮子')
    r=[]
    def add_firm(source,fm,year,scope,amt,pgs,grant=1.,units='元',bridge=''):
        if source in ('YH_AR25','JI_AR24','SSE_MICA'):
            doc={'YH_AR25':yh,'JI_AR24':w,'SSE_MICA':jl}[source]
            test(doc,pgs,[f'{z:.2f}' for z in amt if z])
        vals=np.asarray(amt,dtype=float)*grant
        total=vals[:5].sum() if not np.isfinite(vals[5]) else vals[5]
        r.append(dict(firm=fm,year=year,scope=scope,direct=vals[0],labor=vals[1],energy=vals[2],overhead=vals[3],
            freight=vals[4] if vals[4] else np.nan,denominator=total,total_type='四项加总' if not np.isfinite(vals[5]) else '披露小计',
            delta=vals[:5].sum()-total,material_share=vals[0]/total,labor_share=vals[1]/total,
            energy_share=vals[2]/total,overhead_share=vals[3]/total,freight_share=vals[4]/total if vals[4] else np.nan,
            source=source,ref_pages='—'.join(str(i) for i in pgs),limit=bridge))
    for _,x in read('firm_segment').iterrows():
        add_firm('YX_AR25','永兴材料',int(x.year),'锂电新能源业务',[x.direct_material,x.direct_labor,x.fuel_power,x.overhead,0.,x.total],[20,22],bridge='锂云母路线分部')
    for y,vv in [(2022,[105901.98,5948.03,25888.96,12304.37,903.12,150946.45]),
                 (2023,[96252.06,8630.77,35547.38,20961.02,1667.17,163058.40]),
                 (2024,[143290.10,13118.08,57586.65,42025.24,2457.58,258477.65])]:
        add_firm('SSE_MICA','九岭锂业',y,'主营业务',vv,[372],1.e4,bridge='多原料及受托加工，含运费')
    for y,vv in [(2023,[1694017019.25,23975257.02,43203690.75,69338129.37,0.,1830534096.39]),
                 (2024,[670783469.84,20590187.44,98045051.15,95862814.15,0.,885281522.58])]:
        add_firm('JI_AR24','永杉锂业',y,'锂盐业务',vv,[14,15],bridge='含氢氧化锂及加工，采用分行业成本表')
    for y,vv in [(2024,[3856699590.86,40993812.14,126306287.23,95120243.80,0.,None]),
                 (2025,[3761534690.89,62981568.74,255558086.11,154278928.39,0.,None])]:
        add_firm('YH_AR25','雅化集团',y,'锂业务',vv,[45],bridge='锂产品含氢氧化锂，燃料成本列为能源')
    tab=emit(r,'企业成本结构')
    assert (tab.delta/tab.denominator).abs().max()<1e-6
    test(w,[12,14,15],['875813108.93','4610.690','4638.355','284.491','12616.240','12626.758','118.983','1097.24','36.64','75.77'])
    test(yh,[44,45],['69493.81','68615.26','7821.45','8700'])
    flags=[dict(firm='永杉锂业',metric='锂盐主营成本与分行业成本小计（元）',reported=875813108.93,other=885281522.58,source='JI_AR24 12、14',status='范围不同，未合并'),
        dict(firm='永杉锂业',metric='材料费成本占比（%）',reported=36.64,other=670783469.84/885281522.58*100,source='JI_AR24 14、15',status='两表列示比例不同，按金额重算'),
        dict(firm='九岭锂业',metric='2024年产能与年底时点能力（吨/年）',reported=48000.,other=75000.,source='SSE_MICA 208—210',status='年度产量只除年度表分母'),
        dict(firm='雅化集团',metric='2025年锂产品库存（吨）',reported=7821.45,other=8700+68615.26-69493.81,source='YH_AR25 44—45',status='当期产销存恒等式'),
        dict(firm='永兴材料',metric='2025年碳酸锂库存（吨）',reported=225.,other=453+24823-25051,source='YX_AR25 20—22',status='当期产销存恒等式')]
    f=pd.DataFrame(flags);f['difference']=f.reported-f.other
    emit(f,'企业口径差异')
    print(a[['year','annual_capacity','util_calc','util_using_end','unit_cost_sold','revenue_gap_10k']].to_string(index=False))
    print(tab[['firm','year','material_share','labor_share','energy_share','delta']].round(5).to_string(index=False))
if __name__=='__main__':run()
