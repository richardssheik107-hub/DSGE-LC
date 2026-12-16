"""Workbook helpers. This script writes a new XLSX only; no Word process is used."""
from cost_store import *
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name as C, xl_cell_to_rowcol
from datetime import datetime
from functools import lru_cache
import math,os
TITLES=['研究台账','单耗试算','安居物耗','投入月价','产量版本','产量负荷','毛利排产','报价关系',
        '企业口径','联合样本','成本方程','信号分离','精度检验','核验结果','数据入口']
NAVY='#102D47'; NAVY2='#1A425F'; TEAL='#006F71'; MINT='#E2F4EF'; CYAN='#B5E5DB'
INK='#163449'; SLATE='#476478'; GREY='#6A818C'; BLUE='#105C9C'; ICE='#E9F3FF'
CLOUD='#F1F6F9'; WHITE='#FFFFFF'; AMBER='#985910'; CREAM='#FFF1D7'; RED='#AB3C32'; PINK='#FFEDE7'
GRID='#DFE9EE';DARK='#182F43'
formats={'i':'#,##0;[Red](#,##0);0','n':'#,##0.00;[Red](#,##0.00);0.00','t':'0.0000;[Red](0.0000);0.0000',
    'f':'0.00000;[Red](0.00000);0.00000','p':'0.0%;[Red](0.0%);0.0%','p2':'0.00%;[Red](0.00%);0.00%',
    'signed':'+#,##0;[Red]-#,##0;0','sgn':'+#,##0.00;[Red]-#,##0.00;0',
    'pc':'+0.00%;[Red]-0.00%;0.00%','s':'0.00E+00','small':'0.0000000;[Red](0.0000000);0',
    'qty':'#,##0.0000;[Red](#,##0.0000);0','fx':'0.000000','one':'#,##0.0;[Red](#,##0.0);0.0'}
BANDS={0:WHITE,1:CLOUD,'soft':MINT,'dark':NAVY,'navy':NAVY2,'teal':TEAL,'head':'#DCE9EE','warm':CREAM,
       'input':ICE,'neg':PINK,'pale':'#F0F7FA','sub':'#E8F2F4','gold':'#F3CC7C'}
FONTS={'dark':WHITE,'navy':WHITE,'teal':WHITE,'input':BLUE,'soft':TEAL,'head':NAVY,'neg':RED,'warm':AMBER}
def empty(v):return v is None or (not isinstance(v,str) and pd.isna(v))
def p(v):return v/100 if not empty(v) else None
def finite(x):return '' if empty(x) else float(x)
def a1(r,c):return C(c-1)+str(r)
def obj(v):return v.item() if isinstance(v,np.generic) else v
class Desk:
    def __init__(self,path):
        self.path=Path(path)
        if self.path.exists():raise FileExistsError(path)
        self.b=xlsxwriter.Workbook(str(self.path),{'strings_to_formulas':False,'strings_to_urls':False,'default_date_format':'yyyy-mm-dd'})
        self.b.set_properties({'title':'碳酸锂 | 经营成本、生产决策与信息精度','subject':'E02、E06、E09、E31 | 第一阶段本地计算',
           'author':'LC 研究','comments':'含许可数据生成的月度观察，仅限本地研究。','created':datetime(2026,12,16)})
        self.ss={k:self.b.add_worksheet(k) for k in TITLES}
        self.source=take('来源索引').set_index('key')
        self.mo=take('联合观察月表')
        self.ss[TITLES[0]].activate()
    @lru_cache(None)
    def fmt(self,tone=0,fmt='',align='',bold=False,sz=10.5,col=None,wrap=False,underline=False,indent=None,base=False):
        color=col or FONTS.get(tone,INK)
        align=align or ('right' if fmt else 'center')
        d=dict(font_name='Microsoft YaHei',font_size=sz,font_color=color,bold=bold,bg_color=BANDS.get(tone,tone),
               align=align,valign='vcenter',text_wrap=wrap)
        if fmt:d['num_format']=formats.get(fmt,fmt)
        if indent is None:indent=int(align in ['left','right'])
        d['indent']=indent
        if base:d.update(bottom=1,bottom_color=GRID)
        if underline:d.update(underline=1)
        return self.b.add_format(d)
    def cell(self,r,c,val,tone=0,fmt='',**kw):
        form=self.fmt(tone,fmt,**kw)
        if empty(val):self.s.write_blank(r-1,c-1,None,form)
        else:self.s.write(r-1,c-1,obj(val),form)
    def formula(self,r,c,expr,cached,tone='soft',fmt='n',**kw):
        self.s.write_formula(r-1,c-1,'='+expr,self.fmt(tone,fmt,**kw),'' if empty(cached) else obj(cached))
    def block(self,r,c,w,val,tone=0,fmt='',**kw):
        if w==1:self.cell(r,c,val,tone,fmt,**kw)
        else:self.s.merge_range(r-1,c-1,r-1,c+w-2,obj(val),self.fmt(tone,fmt,**kw))
    def url(self,r,c,label,url,tone='input',w=1,sz=10.5,col=None):
        f=self.fmt(tone,align='center',bold=True,sz=sz,underline=True,col=col or (WHITE if tone in ['teal','dark','navy'] else BLUE))
        if w>1:self.s.merge_range(r-1,c-1,r-1,c+w-2,'',f)
        if url in self.ss:url="internal:'"+url+"'!A1"
        if url.startswith('external:'):url=url.replace('/','\\')
        assert self.s.write_url(r-1,c-1,url,f,label)==0
    def local(self,r,c,label,key,w=1,tone='input',sz=10.5):
        name=Path(key)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Invalid evidence path')
        roots={'来源原件':SRC,'计算结果':OUT,'经营成本核对':RES}
        dest=HOME/name
        if name.parts[0] in roots:
            dest=roots[name.parts[0]].joinpath(*name.parts[1:])
        if key in ('设计.json','辨识设计.json'):
            if dest.is_file() and sha(dest)!=sha(HERE/key):
                raise ValueError('Local and released designs differ')
            if not dest.exists():dest=HERE/key
        rel=os.path.relpath(dest.resolve(strict=True),self.path.parent.resolve())
        self.url(r,c,label,'external:'+rel,tone,w,sz)
    def page(self,idx,title,desc,width,last,freeze=(5,1),zoom=85,paper=8,landscape=True,color=None):
        self.s=s=self.ss[TITLES[idx-1]]
        self.n=n=len(width)
        self.width=width
        s.hide_gridlines(2);s.set_zoom(zoom);s.set_default_row(19)
        s.set_tab_color(color or (NAVY if idx==1 else TEAL if idx<=4 else BLUE if idx<=10 else '#A26A2E' if idx<=13 else '#567488'))
        if landscape:s.set_landscape()
        else:s.set_portrait()
        s.set_paper(paper);s.fit_to_pages(1,1);s.center_horizontally()
        s.set_margins(.24,.24,.31,.42)
        s.set_footer('&L&"Microsoft YaHei,Regular"&8LC   /   仅限本地研究&C&"Microsoft YaHei,Regular"&8'+TITLES[idx-1]+'&R&8&P / &N',{'margin':.16})
        if freeze:s.freeze_panes(*freeze)
        s.print_area(0,0,last-1,n-1)
        for j,w in enumerate(width):s.set_column(j,j,w)
        s.set_row(0,33);s.set_row(1,24);s.set_row(2,7)
        self.block(1,1,n-2,f'{idx:02}    {title}','dark',align='left',sz=16,bold=True)
        if idx==1:self.block(1,n-1,2,'LC   /   第一阶段','teal',bold=True,sz=12)
        else:self.url(1,n-1,'返回研究台账','研究台账','teal',2,11)
        self.block(2,1,n,desc,'pale',align='left',sz=10.5,col=SLATE)
        return s
    def bar(self,row,label,start=1,span=None,tone='navy',height=23):
        self.s.set_row(row-1,height)
        self.block(row,start,span or self.n,label,tone,align='left',sz=11,bold=True)
    def hd(self,r,labels,h=31,start=1,sz=10):
        self.s.set_row(r-1,h)
        for j,v in enumerate(labels,start):self.cell(r,j,v,'head',bold=True,wrap=True,sz=sz)
    def row(self,r,vals,types=None,tone=None,bold=(),left=(),sz=10,highlight=None):
        types=types or ['']*len(vals)
        assert len(vals)==len(types)
        for j,(k,fm) in enumerate(zip(vals,types),1):
            a=(highlight or {}).get(j,tone if tone is not None else r%2)
            self.cell(r,j,k,a,fm,align='left' if j in left else '',bold=j in bold,sz=sz)
    def hint(self,r,txt,tone='pale',h=23,sz=10,col=None):
        self.s.set_row(r-1,h)
        self.block(r,1,self.n,txt,tone,sz=sz,align='left',col=col or (AMBER if tone=='warm' else SLATE))
    def filter(self,first,last):
        self.s.autofilter(first-1,0,last-1,self.n-1)
    def blank(self,r,h=7):self.s.set_row(r-1,h)
    def finish(self):
        self.b.close()
