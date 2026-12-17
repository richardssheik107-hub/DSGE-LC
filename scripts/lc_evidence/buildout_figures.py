"""Private visual review of construction scenarios and origin bounds, using checked tables."""
import argparse
from pathlib import Path

import numpy as np
from .dispatch_figures import BLUE, TEAL, ORANGE, INK, NAVY, GRAY, note, frame, plt, PdfPages, Line2D
from .record import ROOT, digest, read, require, rows
from .buildout_run import RECEIPT


def page(number,topic,title,detail,source):
    f=plt.figure(figsize=(13.8,8.2))
    note(f,.055,.943,"碳酸锂期现价格形成机制研究     /     建设与市场边界",11,TEAL,True)
    note(f,.945,.943,topic,11,INK,True,"right")
    note(f,.054,.861,title,24,NAVY,True)
    note(f,.055,.792,detail,13,INK)
    f.add_artist(Line2D([.055,.945],[.087,.087],color=GRAY,lw=1.2))
    note(f,.055,.048,source,10,INK)
    note(f,.945,.048,f"第三阶段    /    {number:02d}",10,TEAL,True,"right")
    return f


def lead(a,t):
    f=page(1,"01   建设时点","同样新增一单位产能，首年能用上多少？",
           "若以永兴项目 2021 年 3 月开工仪式为共同起点，两条线的投用时间相差数月。下图把这些时点代入建设与爬坡队列。",
           "永兴调研、投产及达产公告   /   E10—E12   /   分线服务范围.csv、单位开工服务.csv")
    d=a["project"]
    colors=[INK,BLUE,TEAL,ORANGE]
    labels=["原合成参数","第一条线","第二条线 · 季度口径","第二条线 · 安装记录"]
    keys=[None,("profile_quarters","first"),("profile_quarters","second"),("installation_then_trial","second")]
    for j,h in enumerate([12,24]):
        left=.216+.386*j
        ax=frame(f,[left,.326,.318,.34])
        note(f,left,.705,f"开工后前 {h} 个月   /   累计可用月数",13,NAVY,True)
        for i,(k,c) in enumerate(zip(keys,colors)):
            if k is None:
                lo=hi=next(v["illustration"] for v in d["synthetic"] if v["horizon"]==h)
            else:
                v,=[s for s in d["service"] if (s["yx_rule"],s["line"])==k
                    and s["exit"]=="synthetic" and s["horizon"]==h]
                lo,hi=v["infimum"],v["supremum"]
            ax.plot([lo,hi],[i,i],lw=6.5,color=c,solid_capstyle="round")
            ax.plot([lo,hi],[i,i],"o",ms=7.5,color=c)
            ax.text(hi+.56,i,f"{hi:.2f}" if hi==lo else f"{lo:.2f}–{hi:.2f}",va="center",fontsize=11,color=c)
        ax.set(xlim=(-.5,19.4),ylim=(3.55,-.55),yticks=range(4),yticklabels=labels if j==0 else [],
               xticks=[0,4,8,12,16])
        ax.yaxis.grid(False)
        ax.xaxis.grid(True,color=GRAY,lw=.65)
    note(f,.055,.227,"如何读图",13,TEAL,True)
    note(f,.168,.227,"月度退出率均按原合成值 3% 计算。每月满负荷的一单位能力记为一个能力月，起始月记为第 0 月。",12,INK)
    note(f,.055,.151,"区间含义",13,TEAL,True)
    note(f,.168,.151,"端点为单调爬坡下的上下极限。图中没有设定企业的真实爬坡权重，不能据此推算实际产量或价格。",12,INK)
    return f


def plant(a,t):
    f=page(2,"02   天齐安居","试车、首袋合格与达产，分别回答不同的问题",
           "集团产量披露包含委外加工。先假设旧线全年最多生产 34,500 吨，新线按设计年产 20,000 吨，检验自有产线是否足够。",
           "天齐 2025 募集说明书表 5-33、安居项目公告及调研   /   集团年产上限检验.csv、安居爬坡约束.csv")
    for x,tag,caption in [(.06,"2023.10.26","竣工转带料试车"),(.281,"2023.12.21","首袋通过内部检测"),
                          (.51,"2024.04.09—10","仍在爬坡"),(.743,"2024 年中或三季度","保留年报的不同表述")]:
        note(f,x,.68,tag,15,BLUE,True)
        note(f,x,.624,caption,12,INK)
    note(f,.055,.533,"2023 年自有能力上限与集团产量之差",14,NAVY,True)
    note(f,.055,.487,"按全速生产计算，正值表示尚有余量，单位为吨。",11,INK)
    ax=frame(f,[.157,.214,.33,.235])
    data=[s for s in a["project"]["annual"] if s["year"]==2023]
    vs=[v["maximum"]-36678 for v in data]
    ax.barh(range(4),vs,height=.58,color=[TEAL if v>=0 else ORANGE for v in vs])
    ax.axvline(0,lw=.85,color=NAVY)
    ax.set(yticks=range(4),yticklabels=["试车 · 整月","试车 · 按天","首袋 · 整月","首袋 · 按天"],
           xlim=(-2950,4050),xticks=[-2000,0,2000],ylim=(3.6,-.6))
    for i,v in enumerate(vs):
        ax.text(v+np.sign(v)*120,i,f"{v:+,.0f}",ha="left" if v>0 else "right",va="center",color=INK,fontsize=11)
    note(f,.56,.53,"把首袋合格当作首次投用",14,ORANGE,True)
    note(f,.56,.436,"即使把 12 月整月计满，也少约 511 吨。\n只计 12 月 21 日起的 11 天，少约 1,575 吨。",12,INK)
    note(f,.56,.323,"把试车当作首次投用",14,TEAL,True)
    note(f,.56,.224,"旧线上限不变，按天计算，新线须在剩余\n67 天平均达到设计能力的 59.3%，才足以\n覆盖集团全年披露产量。",12,INK)
    note(f,.055,.123,"差额受产能口径、委外和投产时点共同影响，无法据此识别实际委外数量。",11,INK)
    return f


def limits(a,t):
    f=page(3,"03   工艺约束","行业开工率能把单厂爬坡范围缩小多少？",
           "把锂辉石产量除以开工率作为工艺能力的假设值，检验能否容纳安居项目。以 2023 年 12 月为起点，2024 年 6 月达到满权重。",
           "同版工艺月表、安居事件记录   /   探索性极限检验   /   阶跃极限检验.csv、爬坡精度边界.csv")
    note(f,.055,.705,"假设某个月一次性释放全部能力，最多可容纳的年产规模",13,NAVY,True)
    ax=frame(f,[.096,.257,.47,.373])
    for h,c in [(.5,BLUE),(1.,TEAL)]:
        block=[s for s in t["阶跃极限检验.csv"] if s["first"]=="2023-12" and s["full"]=="2024-06"
               and s["exit"]=="no_exit" and float(s["half_pp"])==h]
        x=np.arange(len(block))
        vals=[float(s["max_annual_t"])/10000 for s in block]
        ax.plot(x,vals,"o-",lw=2.2,color=c,ms=6,label=f"开工率上下 {h:g} 个百分点")
    ax.axhline(2,color=ORANGE,ls="--",lw=1.5,label="设计年产 2 万吨")
    ax.set(yticks=range(0,8,1),ylim=(0,7.1),xticks=x,
           xticklabels=["23.12","24.01","02","03","04","05","06"])
    ax.set_ylabel("万吨 / 年",fontsize=11)
    ax.legend(frameon=False,loc="upper left",fontsize=10)
    note(f,.617,.618,"约束最紧的月份是 2024 年 3 月",13,BLUE,True)
    note(f,.617,.495,"假定没有能力退出，开工率上下各留\n0.5 个百分点，3 月只能容纳约 1.38 万吨\n年产规模的一次性释放。",12,INK)
    note(f,.617,.36,"能否锁定真实爬坡曲线？",13,TEAL,True)
    note(f,.617,.232,"不能。误差放宽至 1 个百分点后，所有\n单调爬坡形状均可容纳。其他厂可自由\n扩产，这个结果只说明信息有限。",12,INK)
    note(f,.055,.131,"横轴是假定集中释放的月份。折线连接不同情景的边界，未使用单厂的逐月生产量。",11,INK)
    return f


def inventory(a,t):
    f=page(4,"04   蓝科盐湖","固定的季度分配解释不了两年的产量",
           "宽松采用 2024 年 4 万吨、2025 年 4.1 万吨的年产能，允许各季分配不同。若两年沿用同一比例，最低需求合计超过 100%。",
           "盐湖股份定期报告和公告   /   蓝科为盐湖路线，2025 年仅计前三季度   /   蓝科年度分摊检验.csv、蓝科库存跨期约束.csv")
    note(f,.057,.69,"共用一套季度比例，至少需要多少年产能？",13,NAVY,True)
    vals=a["brine"]["nameplate"]["fixed_2024_2025"]["1"]
    x=.056
    for r,c,label in zip(vals["certificate"],[BLUE,TEAL,ORANGE],["2024 年一季度","2025 年二季度","2024 年下半年"]):
        width=.393*r["share"]
        f.add_artist(plt.Rectangle((x,.536),width,.072,transform=f.transFigure,color=c))
        note(f,x+width/2,.572,f"{100*r['share']:.2f}%",11,"white",True,"center")
        x+=width
    note(f,.055,.475,"约束分别来自 2024 年一季度、2025 年二季度、2024 年下半年。",10,INK)
    note(f,.055,.365,"101.93%",25,ORANGE,True)
    note(f,.055,.255,"两年分别安排季度比例时均可行。把显示误差界\n扩大到原来的 4 倍，固定比例下最低合计仍为\n100.07%。",12,INK)
    note(f,.548,.69,"库存变化与产量减销量能否配平？",13,NAVY,True)
    data=t["蓝科库存跨期约束.csv"]
    dates=sorted({r[k] for r in data for k in ("opening","closing")})
    ax=f.add_axes([.59,.302,.315,.307])
    for r in data:
        ax.scatter(dates.index(r["closing"]),dates.index(r["opening"]),marker="s",s=43,
                   color=ORANGE if float(r["minimum_abs_t"])>0 else GRAY)
    ax.set(xticks=[1,5,9,12],xticklabels=[dates[k] for k in (1,5,9,12)],yticks=[0,4,8,11],
           yticklabels=[dates[k] for k in (0,4,8,11)],xlim=(.25,12.75),ylim=(11.8,-.8))
    ax.tick_params(labelsize=9,length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    note(f,.544,.218,"纵轴为期初，横轴为期末。橙色的 39 个跨度均跨过\n2024 年一季度。若只调整一次，该季需增加 500 至\n800 吨才能配平，调整原因尚不明确。",11,INK)
    return f


def trade(a,t):
    f=page(5,"05   贸易与库存","全国表观耗用中，有多少必须由进口货源解释？",
           "只考察智利和阿根廷两国到货。即使优先用两国货源满足全部出口并尽量留作库存，长窗口仍有相当部分需要在境内消化。",
           "中方海关口径、通惠、UN Comtrade 镜像的单独核对   /   两国货源表观去向.csv、贸易在途相容性.csv")
    note(f,.055,.69,"两国到货占全国表观耗用的最低比例",14,NAVY,True)
    ax=frame(f,[.104,.295,.446,.32])
    for i,(k,c,label) in enumerate([(1.,BLUE,"调查库存"),(2.,TEAL,"库存上限为调查值两倍")]):
        vals=[next(s for s in a["market"]["origin_bounds"] if (s["window"],s["cap"],s["origin"])==
                  (key,k,"both"))["min_share"][0]*100 for key in ["main26","rounded27","new8","rounded9"]]
        bars=ax.bar(np.arange(4)+(-.18+.36*i),vals,color=c,width=.335,label=label)
        ax.bar_label(bars,fmt="%.2f",fontsize=10,padding=3,color=INK)
    ax.set(ylim=(0,22),yticks=[0,5,10,15,20],yticklabels=["0%","5%","10%","15%","20%"],
           xticks=range(4),xticklabels=["26 个月","27 个月","2025 前 8 月","2025 前 9 月"])
    ax.legend(frameon=False,fontsize=10,ncol=2,loc="upper center")
    note(f,.60,.622,"窗口起点会改变结论",13,BLUE,True)
    note(f,.60,.50,"26 个月从 2023 年 7 月算到 2025 年 8 月。\n只看 2025 年前 8 个月，期末库存可以吸收\n大部分到货，下界接近零。9 月数据为取整值。",11.5,INK)
    note(f,.60,.347,"如何用于模型检验",13,TEAL,True)
    note(f,.60,.222,"全国耗用需单列进口和库存。出口国离境与\n中国到货不能逐月等同。镜像数据只检验\n时间差，未重复加入全国物量账。",11.5,INK)
    note(f,.055,.167,"长窗口两组分别止于 8 月和 9 月，均从 2023 年 7 月开始。",10,INK)
    note(f,.055,.122,"柱高取各资料组合中最低的下界。受库存覆盖与统计范围限制。",10,INK)
    return f


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--inputs",type=Path,required=True)
    args.add_argument("--out",type=Path,required=True)
    p=args.parse_args()
    a=read(RECEIPT)
    require(read(p.inputs/"audit.json")==a,"Unverified output")
    t={k:rows(p.inputs/k,v) for k,v in a["local_sha256"].items()}
    require(not p.out.resolve().is_relative_to(ROOT) and p.out.suffix.lower()==".pdf","Private PDF path")
    with p.out.open("xb") as s,PdfPages(s,metadata={"Title":"碳酸锂研究｜建设与市场边界"}) as pdf:
        for fn in (lead,plant,limits,inventory,trade):
            fig=fn(a,t)
            pdf.savefig(fig)
            plt.close(fig)
    print(p.out.name,digest(p.out))


if __name__=="__main__":
    main()
