"""Build local workbook. Run with --out to choose a new .xlsx, no automatic overwrite."""
from book_costs import costs,calc
from book_activity import vintage,util,timing,links
from book_observation import firms,panel,equation
from book_check import separation,precision,checks,sources
from book_core import *
import argparse
def chart(d,col,src,rows,title,components,labels,percent=False):
    g=d.b.add_chart({'type':'line'})
    a,b=rows
    for label,num,line in zip(labels,components,[TEAL,'#D17A37',BLUE]):
        g.add_series({'name':label,'categories':[src,a-1,0,b-1,0],'values':[src,a-1,num-1,b-1,num-1],
            'line':{'color':line,'width':2.3},'marker':{'type':'none'}})
    font={'name':'Microsoft YaHei','size':9,'color':SLATE}
    g.set_title({'name':title,'name_font':{'name':'Microsoft YaHei','size':11.5,'color':NAVY,'bold':True}})
    g.set_x_axis({'num_font':font,'interval_unit':6,'interval_tick':6,'label_position':'low','line':{'color':'#BDCED5'},
                  'major_tick_mark':'none','minor_tick_mark':'none'})
    g.set_y_axis({'num_font':font,'num_format':'0%' if percent else '#,##0','min':0,
                  'major_gridlines':{'visible':True,'line':{'color':GRID}},'line':{'none':True},
                  'major_tick_mark':'none','minor_tick_mark':'none'})
    g.set_legend({'position':'bottom','font':font})
    g.set_plotarea({'border':{'none':True},'fill':{'color':WHITE}})
    g.set_chartarea({'border':{'color':GRID},'fill':{'color':WHITE}})
    g.set_size({'width':570,'height':256});g.show_blanks_as('gap');g.show_hidden_data()
    d.s.insert_chart(8,col,g,{'x_offset':4,'y_offset':4,'object_position':2})
def home(d):
    s=d.page(1,'碳酸锂   /   经营成本与生产决策','第一阶段    2022.11 — 2025.09       |       现货  ·  投入价格  ·  实际产量  ·  开工率       |       本地数据核对与合成检验',[14.4]*12,34,None,85,9)
    for j,(v,k,cap) in enumerate([(len(d.mo),'成本观察月','711 个矿价与汇率配对日'),(int(d.mo.Q_same.count()),'产量与开工率配对月','同时间、同来源、同范围'),
           (int(d.mo.PQUM.sum()),'四项变化齐全月','相邻可用，最长连续 11 个月'),(int(d.mo.PQUMB.sum()),'再有期现配对的月份','剩余期限按实际天数保留')]):
        tone=['navy','teal','navy','teal'][j]
        d.block(4,1+3*j,3,k,tone,sz=10.8,bold=True)
        d.block(5,1+3*j,3,v,'pale',sz=21,bold=True,col=TEAL if j%2 else NAVY)
        d.block(6,1+3*j,3,cap,'pale',sz=9.4,col=SLATE)
    s.set_row(4,32);d.blank(7)
    d.bar(8,'01    同一时期的投入与生产    /    原表保留，版本差异单列')
    for j in range(9,19):s.set_row(j-1,20.5)
    chart(d,0,'投入月价',(6,40),'锂辉石路线  ·  元 / 吨碳酸锂',[10,6],['外购冶炼成本代理','干基矿料投入'])
    chart(d,6,'产量负荷',(8,40),'分路线月度开工率  ·  %',[5,7],['锂辉石','锂云母'],True)
    d.blank(19);d.bar(20,'02    需要区分的三组数字')
    for r,(label,number,desc,where) in enumerate([
        ('计量基准','7.7299 干吨','每吨产品按干基计算。8.2233 湿吨包含水分。','单耗试算'),
        ('数据版本','−1,283 吨','2024 年 7 月产量变化。换用 6 月后报数，方向反转。','产量版本'),
        ('毛利与排产','10 / 24','锂辉石负毛利的 24 个月里，次月总产量下降 10 次。','毛利排产')],21):
        d.block(r,1,2,label,r%2,align='left',bold=True)
        d.block(r,3,2,number,'soft',bold=True,sz=12)
        d.block(r,5,6,desc,r%2,align='left',sz=9.7)
        d.url(r,11,where,where,'input',2)
        s.set_row(r-1,24.5)
    d.blank(24)
    d.bar(25,'03    工作表入口    /    先看单耗试算，再查联合样本与模型条件')
    groups=[('实物与单价',['单耗试算','安居物耗','投入月价','报价关系']),
            ('产量与负荷',['产量版本','产量负荷','毛利排产','企业口径']),
            ('观测与模型',['联合样本','成本方程','信号分离','精度检验'])]
    for r,(k,grp) in enumerate(groups,26):
        d.block(r,1,2,k,'pale',bold=True)
        for a,w,t in zip([3,5,7,10],[2,2,3,3],grp):
            d.url(r,a,t,t,1 if r%2 else 'input',w)
        s.set_row(r-1,23)
    d.blank(29)
    d.url(30,1,'核验结果','核验结果','teal',3)
    d.url(30,4,'资料与复算入口','数据入口','navy',3)
    d.local(30,7,'联合月表 CSV','经营成本核对/联合观察月表.csv',3)
    d.local(30,10,'178 项复算比对','独立复算核验.csv',3)
    s.set_row(29,24);d.blank(31)
    d.hint(32,'模型检验    合成局部一阶条件通过，原始非线性残差仍高于 10⁻⁸。未改动 33 个参数字段，未进行真实数据估计。','warm',h=23,sz=10)
    d.hint(33,'数据版本    E01—E40    /    输入提交 544ad139660d    /    主表缺值保留为空。蓝底试算单元格可编辑。',h=21,sz=9.8)
    d.blank(34)
def build(out):
    if out.suffix.lower()!='.xlsx':raise ValueError('Use .xlsx')
    from verify_book import verify_inputs
    if OUT != HOME/'计算结果' or RES != HOME/'经营成本核对':
        raise ValueError('Use a self-contained LC_PHASE1_HOME for the frozen workbook')
    verify_inputs()
    d=Desk(out)
    for fn in [costs,calc,vintage,util,timing,links,firms,panel,equation,separation,precision,checks,sources,home]:fn(d)
    d.finish()
    print(out.name,sha(out))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    build(p.parse_args().out.resolve())
