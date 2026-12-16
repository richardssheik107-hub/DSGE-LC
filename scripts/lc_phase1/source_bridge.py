"""Local provenance for all original exhibits, market pages, NBS issues and empty API replies."""
from cost_store import *
from model.dsge.parameters import Parameters
DETAIL={
'TQ_EIA':('安居碳酸锂项目环评','23,26,27,38,43,68,69','矿的干湿重量、物耗与产能'),
'JI_AR24':('永杉锂业年报','12,14,15','锂盐成本范围与重算比例'),
'YH_AR25':('雅化集团年报','44,45','锂产品口径、库存恒等式'),
'SSE_MICA':('九岭锂业招股说明书','208–210,226–228,371','年度产能与年末能力、能源和纯碱'),
'HH_EIA':('怀化环评','','品位待核，未并入系数'),
'SZ_ASK':('深交所问询回复','','回收路线，未并入系数'),
'SCINDEX':('SMM 现行精矿报价页','','当前干吨规格，未认定历年序列编码完全一致'),
'SCINDEX_V':('SMM 报价旧页','','仅留存'),
'SMM19':('SMM 历史报价说明','','仅留存'),
'SMM_LINK':('SMM 定价机制','','合同公式联动，未给出本地数据列计算式'),
'SMM_CASH':('SMM 2026 行业资料','','说明外购模式，样本期外资料不接入月表'),
'WK_2410':('五矿期货 2024年10月','6','产量旁证'),
'WK_2508':('五矿期货 2025年8月','5','产量旁证')}
def collect():
    old=pd.read_csv(REPO/'references/lc_phase1_exhibits_20261216.csv').fillna('').set_index('key')
    runs=take('开工率版本').groupby('key').first()
    entries=[]
    files=sorted([*SRC.rglob('*.pdf'),*SRC.rglob('*.html')],key=lambda f:f.as_posix())
    for f in files:
        k=f.stem
        d=json.loads(f.with_suffix('.json').read_text(encoding='utf8'))
        assert sha(f)==d['sha256'] and d['url'].startswith('http'),k
        if d.get('bytes') is not None:assert f.stat().st_size==d['bytes'],k
        use='原件指纹';group='公开原件';unit='';freq=''
        if k.startswith('issue_'):
            name,pg,tgt,group,unit,freq='统计局 '+k[6:13]+' '+'上中下'[int(k[-1])-1]+'旬','', '硫酸、烧碱，另存LNG','国家统计局旬报','元/吨','旬'
        elif k.startswith('index_'):
            name,pg,tgt,group='国家统计局发布目录','','核对日期和链接','统计局目录'
        elif re.fullmatch(r'SMM\d{4}',k):
            name,pg,tgt,group,unit,freq='SMM 20'+k[3:5]+'-'+k[-2:]+' 产量','','初发月报，部分只列环比','月度发布','吨或%','月'
        elif k in ('SMM2309M','SMM23A','SMM23B','SMM25'):
            name,pg,tgt=bs4.BeautifulSoup(f.read_text(encoding='utf8'),'lxml').title.get_text(strip=True),'','补充网页，未计入月报'
        elif k in DETAIL:
            name,pg,tgt=DETAIL[k]
            if k=='TQ_EIA':unit='见安居投入';freq='设计年'
            if k in ['SSE_MICA','YH_AR25','JI_AR24']:freq='年'
        elif k in runs.index:
            row=runs.loc[k]
            name='通惠期货 '+row.report;pg=str(int(row.q_page))+','+str(int(row.util_page))
            tgt='同报产量和开工率，保留版本';unit='吨、%';freq='月'
        else:
            row=old.loc[k];name=row.source;pg=row.pages;tgt=row.purpose;use=row.status
            assert row.sha256==d['sha256'] and row.url==d['url']
        entries.append(dict(key=k,category=group,name=name,scope=tgt,period=freq,unit=unit,
            pages=pg,pdf_n=d.get('n',''),path='来源原件/'+f.relative_to(SRC).as_posix(),url=d['url'],
            downloaded=d.get('downloaded',d.get('retrieved',d.get('retrieved_utc',''))),sha256=sha(f),status=use))
    for f in sorted(SRC.glob('*.source')):
        u,dt,h=f.read_text(encoding='utf8').strip().splitlines()
        v=f.with_suffix('.json')
        assert h==sha(v) and json.loads(v.read_text(encoding='utf8'))['count']==0
        entries.append(dict(key=f.stem,category='空响应',name='Comtrade 2025-09 '+f.stem[-1],scope='没有可用返回值',
              period='月',unit='',pages='',pdf_n='',path='来源原件/'+v.relative_to(SRC).as_posix(),url=u,downloaded=dt,sha256=h,status='不计为零贸易'))
    for k,row in old.iterrows():
        if k not in {t['key'] for t in entries}:
            assert not row.local
            entries.append(dict(key=k,category='入口',name=row.source,scope=row.purpose,period='',unit='',pages=row.pages,
                  pdf_n='',path='',url=row.url,downloaded='',sha256='',status=row.status))
    table=emit(entries,'来源索引')
    assert table.key.is_unique
    counts=table.category.value_counts().to_dict()
    assert counts['国家统计局旬报']==102 and counts['月度发布']==34
    counts.update(pdf=sum(f.suffix=='.pdf' for f in files),html=sum(f.suffix=='.html' for f in files),sha_checked=int((table.sha256!='').sum()))
    print(counts)
    return counts
def parameters():
    led=REPO/'model/calibration/parameter_ledger_20261204.json'
    lst=json.loads(led.read_text(encoding='utf8'))
    p=Parameters().validate()
    defaults=json.loads(json.dumps(p.to_dict()))
    assert {r['code_name']:r['current_value'] for r in lst['parameters']}==defaults and len(defaults)==33
    assert not lst['current_numeric_values_empirically_calibrated']
    cols=[]
    groups={'m_bar':('E02/E06','安居投入、干矿和两项辅料','工资、税及加工范围待核'),
        'al':('E06/E09','安居投入、单耗换算','设计定员不能代表同线生产工时'),
        'alpha_q':('E06/E09','开工范围','负荷分母和有效能力待分'),
        'nu_q':('E06/E09','开工率显示精度','整数发布与曲率'),
        'adjustment_q':('E06/E09','利润与排产计数','未来调产项和贴现因子'),
        'shock_persistence':('E01','投入同月比较','报价反馈和测量误差'),
        'shock_scales':('E01','模拟与历史尺度','实际创新与代理波动分开'),
        'construction_lag':('E10','项目事件','开工到首次可用的定义'),
        'ramp_weights':('E11/E12','项目事件','缺逐月新线负荷'),
        'depreciation':('E11/E12','合成单位核对','生产能力退出不等同财务折旧'),
        'pj_bar':('E02/E07','单耗换算','资源单位和固定投资边界'),
        'congestion':('E07/E15','curvature_original','工期变化下的局部曲率'),
        'alpha_c':('E03/E05','purchase_check','缺预定采购比例'),
        'inventory_survival':('E18/E19','stock_use','行业存量与生产商范围'),
        'beta':('E35','合成单位核对','期限一致的实际利率')}
    for d in lst['parameters']:
        name=d['code_name'];scope,evidence,gap=groups.get(name,('','',''))
        cols.append(dict(code=name,symbol=d['symbol'],value=json.dumps(d['current_value'],ensure_ascii=False),unit=d['unit'],
                origin=d['current_value_origin'],evidence_status=d['evidence_status'],block=scope,evidence=evidence,gap=gap,
                edited=False,calibrated_here=False))
    emit(cols,'参数对应')
    combos=[
      ('折现因子','beta',p.beta,'隐含年实际净回报',p.beta**(-12)-1,'比例'),
      ('产能退出','depreciation',p.depreciation,'成熟能力一年累计退出',1-(1-p.depreciation)**12,'比例'),
      ('库存留存','inventory_survival',p.inventory_survival,'一年累计损耗',1-p.inventory_survival**12,'比例'),
      ('成本持续性','shock_persistence[1]',p.shock_persistence[1],'冲击半衰期',np.log(.5)/np.log(p.shock_persistence[1]),'月'),
      ('经营投入','m_bar',p.m_bar,'相对锚价',p.m_bar/take('局部扰动配置').query("term=='center' and L==3").ss_P.iloc[0],'比例'),
      ('默认成本冲击','shock_scales[1]',p.shock_scales[1],'正创新对 m 的当期比例变化',np.expm1(p.shock_scales[1]),'比例'),
      ('局部试算成本冲击','sigma_m',.001,'正创新对 m 的当期比例变化',np.expm1(.001),'比例')]
    emit(pd.DataFrame(combos,columns=['item','code','monthly','target','derived','unit']),'合成单位核对')
    return dict(ledger_sha256=sha(led),parameters_sha256=sha(REPO/'model/dsge/parameters.py'),
       model_id=lst['model_id'],n_code=len(defaults),changed=0,empirical=0)
if __name__=='__main__':
    save(dict(counts=collect(),defaults=parameters()),'来源与版本')
