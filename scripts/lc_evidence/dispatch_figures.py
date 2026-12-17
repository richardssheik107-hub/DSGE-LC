"""Render the private phase-two report from the frozen aggregate receipt and checked CSVs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from .record import digest, read, require, rows
from .dispatch_run import RECEIPT

NAVY, BLUE, TEAL, ORANGE = "#142F46", "#215FAA", "#008174", "#BC501F"
INK, PALE, GRAY = "#466073", "#E6F0FA", "#D9E3EA"
plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei", "Noto Sans CJK SC"],
                     "axes.unicode_minus":False, "pdf.fonttype":42, "axes.edgecolor":GRAY,
                     "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
                     "font.size":12, "axes.spines.top":False, "axes.spines.right":False})


def note(f, x, y, s, size=13, col=NAVY, bold=False, ha="left"):
    f.text(x, y, s, va="center", ha=ha, fontsize=size, color=col,
           weight="bold" if bold else "normal", linespacing=1.65)


def start(page, section, headline, deck, source):
    f = plt.figure(figsize=(13.8, 8.2))
    note(f, .058, .944, "碳酸锂期现价格形成机制研究     /     成本与排产", 11, TEAL, True)
    note(f, .942, .944, section, 11, INK, True, "right")
    note(f, .056, .858, headline, 24, NAVY, True)
    note(f, .058, .787, deck, 13, INK)
    f.add_artist(Line2D([.058,.942],[.084,.084], color=GRAY, lw=1.2))
    note(f, .058, .046, source, 10, INK)
    note(f, .942, .046, f"研究复核    /    {page:02d}", 10, TEAL, True, "right")
    return f


def frame(f, rect):
    ax = f.add_axes(rect)
    ax.spines["left"].set_visible(False)
    ax.yaxis.grid(True, color=GRAY, alpha=.6, lw=.8)
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.set_axisbelow(True)
    return ax


def monthly(a, t):
    f = start(1, "01   同工艺月度变化", "锂辉石排产可核对 32 次，比较四种时滞只剩 17 次",
              "浅蓝底为当月及此前三个月均可计算投入变化的月份。这三段都在 6 月至 12 月之间。",
              "通惠工艺表、五项投入表及 CPI   /   2022.11—2025.09   /   原表 calendar.csv、windows.csv")
    data = t["calendar.csv"]
    months = [r["month"] for r in data]
    for j, (k, title, color) in enumerate([("sichuan5","五项投入",ORANGE),("Q","月产量",BLUE),("U","开工率",TEAL)]):
        y = .558-j*.181
        ax = frame(f, [.175, y, .759, .151])
        for u,v,n in a["primary"]["runs"]:
            ax.axvspan(months.index(u)-.5, months.index(v)+.5, color=PALE, zorder=-1)
        for i,r in enumerate(data):
            if r[k]:
                ax.bar(i,100*float(r[k]),width=.64,color=color)
            else:
                ax.text(i,0,"×",ha="center",va="center",color=INK,fontsize=11)
        ax.set(xlim=(-.6,len(data)-.4), ylim=(-30,30),yticks=[-20,0,20])
        ax.axhline(0, color=INK,lw=.7)
        idx = list(range(2,35,4))
        ax.set_xticks(idx, [months[i].replace("-",".") for i in idx] if j==2 else [])
        note(f,.058,y+.09,title,13,color,True)
        note(f,.058,y+.049,"对数点",10,INK)
    note(f,.058,.116,"变化取相邻月自然对数差乘 100。投入按 CPI 平减，开工率按比例取对数。× 表示缺少相邻数据，未用零填补。",11,INK)
    return f


def lag_chart(a,t):
    f = start(2, "02   时滞比较", "投入变化与排产的关系，无法锁定在两个月或三个月",
              "同一批 17 个月中，产量与两个月前的投入变化负相关最强，开工率则与三个月前的投入变化负相关最强。",
              "通惠锂辉石工艺表、四川五项投入   /   原表 contrasts.csv、deletions.csv、rank_checks.csv")
    for j,(y, title, col) in enumerate([("Q","产量变化",BLUE),("U","开工率变化",TEAL)]):
        left=.09+j*.457
        ax = frame(f,[left,.322,.386,.336])
        data = [s for s in a["primary"]["contrasts"] if s["outcome"]==y and s["signal"]=="sichuan5"]
        for off,category,c in [(-.18,"base",col),(.18,"season","#AABBC9")]:
            vals = [r["r"] for r in data if r["spec"]==category]
            bars=ax.bar(np.arange(4)+off,vals,width=.32,color=c)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=10,color=INK)
        ax.axhline(0,color=INK,lw=.8)
        ax.set(ylim=(-.52,.85),yticks=[-.4,0,.4,.8],xticks=range(4),xticklabels=["当月","前 1 月","前 2 月","前 3 月"])
        note(f,left,.707,title+"   /   相关系数",14,col,True)
        note(f,left+.386,.707,"灰色为扣除同月均值后",10,INK,False,"right")
    note(f,.058,.224,"逐个去掉一个结果月",13,NAVY,True)
    note(f,.248,.224,"产量的最强负相关在前 2 月和前 3 月分别出现 9 次和 8 次。开工率分别是 1 次和 16 次。",12,INK)
    note(f,.058,.155,"季节影响",13,NAVY,True)
    note(f,.248,.155,"按日历月扣除均值后，产量两项接近零，约为 −0.01 和 −0.05。每月只有两三次观测，无法精确季调。",12,INK)
    return f


def sensitivity(a,t):
    f=start(3,"03   逐月影响","一次原始观测，可以同时影响三次月度比较",
            "以实际现货价减去同期五项投入。上月价差变化与本月产量变化有 15 次同向，单看现货有 10 次。",
            "实价按 2020 年 1 月元计   /   价差未扣工资、天然气等费用   /   原表 source_event.csv、benchmarks.csv")
    sample=[x for x in t["calendar.csv"] if x["common"]=="True"]
    events=[x for x in t["source_event.csv"] if x["outcome"]=="Q" and x["removed"]!="none"]
    low=min(events,key=lambda x:float(x["r"]))
    require(low["removed"]=="2023-09","Updated sensitivity")
    ax=frame(f,[.094,.302,.364,.366])
    ax.axhline(0,lw=.8,color=INK)
    ax.axvline(0,lw=.8,color=INK)
    ax.set(xlim=(-5.9,6.6),ylim=(-14.5,23))
    xx,yy=[],[]
    for z in sample:
        x,y = float(z["lagged_spread"]),100*float(z["Q"])
        xx.append(x)
        yy.append(y)
        special=z["month"] in low["dropped"].split("|")
        ax.scatter(x,y,s=84,color=ORANGE if special else BLUE,edgecolor="white",lw=.9,zorder=3)
        if special:
            ax.annotate(z["month"][5:]+" 月",(x,y),xytext=(6,-13 if z['month']=='2023-10' else 7),textcoords="offset points",color=ORANGE,fontsize=11)
    line = np.polyfit(xx,yy,1)
    ax.plot([-5,5.6],np.polyval(line,[-5,5.6]),"--",color=BLUE,alpha=.6,lw=1.3)
    ax.set_xlabel("上月价差变化（万元 / 吨）",labelpad=8,fontsize=11)
    note(f,.08,.713,"本月产量变化（对数点）",13,NAVY,True)
    note(f,.46,.713,"橙色为 2023 年 9—11 月",10,ORANGE,False,"right")
    ax=frame(f,[.565,.302,.371,.366])
    yy=[float(x["r"]) for x in events]
    labels=[x["removed"] for x in events]
    ax.bar(np.arange(len(yy)),yy,color=[ORANGE if s=="2023-09" else TEAL for s in labels],width=.7)
    ax.axhline(0,color=INK,lw=.8)
    ax.axhline(float(a["primary"]["benchmark"][0]["spread_r"]),ls="--",color=BLUE,lw=1.4)
    i=labels.index(low["removed"])
    ax.scatter(i,yy[i],s=44,color=ORANGE,zorder=4)
    ax.annotate("9 月",(i,.005),xytext=(0,9),ha="center",textcoords="offset points",color=ORANGE,fontsize=10)
    ticks=[0,5,9,13,17,22]
    ax.set(xlim=(-.75,22.75),ylim=(-.06,.81),yticks=[0,.2,.4,.6,.8],
           xticks=ticks,xticklabels=[labels[i][2:].replace("-",".") for i in ticks])
    ax.set_xlabel("逐次移除的原始月份（仅列涉及的 23 个月）",labelpad=8,fontsize=11)
    note(f,.552,.713,"重新计算的相关系数",13,NAVY,True)
    note(f,.937,.713,"虚线为原值 0.451",10,BLUE,False,"right")
    note(f,.058,.169,"若只去掉 2023 年 9 月这一行，相关系数为 0.241。若拿掉 9 月的原始水平，9—11 月的三行比较都会受影响。",12,NAVY,True)
    note(f,.058,.118,"其余 14 个月的相关系数约为零，同向 12 次，恰好与始终判断增产打平。这是敏感性检查，正式样本仍保留全部月份。",11,INK)
    return f

def expanded(a,t):
    f=start(4,"04   样本覆盖","换成连续报价后，价差与增产的关系集中在原来的月份",
            "全页统一使用行业表的外购锂辉石制碳酸锂成本。只改变比较月份，检验上月实际价差变化与本月产量变化的关系。",
            "行业表月均价与通惠工艺表   /   四种时滞齐全的 31 个月，2023.03—2025.09   /   原表 扩窗对照.csv、扩窗分组.csv")
    groups=["primary17","outside17","balanced"]
    data=t["扩窗分组.csv"]
    check=a["calendar_check"]["contrasts"]
    labels=["原有 17 个月份","另外 14 个月","合计 31 个月"]
    note(f,.058,.698,"同向次数 / 组内月数（条长表示比例）",14,NAVY,True)
    note(f,.566,.698,"价差变化与产量变化的相关系数",14,NAVY,True)
    for j,g in enumerate(groups):
        row,=[s for s in check if (s["outcome"],s["signal"],s["group"],s["lag"])==("Q","spot_less_book",g,1)]
        up=sum(q[g]=="True" and float(q["Q"])>0 for q in data)
        y=.576-j*.158
        note(f,.058,y,labels[j],12,INK,True)
        ax=f.add_axes([.19,y-.05,.305,.10])
        for idx,(k,c) in enumerate([(row["same"],BLUE),(up,"#93A6B6")]):
            ax.barh(1-idx,k/row["n"],height=.65,color=c)
            ax.text(k/row["n"]+.03,1-idx,f"{k} / {row['n']}",va="center",fontsize=11,color=NAVY)
        ax.set_xlim(0,1.1)
        ax.set_ylim(-.45,1.45)
        ax.axis("off")
        note(f,.566,y,f"{row['r']:.3f}",23,TEAL if j!=1 else ORANGE,True)
        note(f,.687,y,["与五项投入口径大体一致。","13 个月落在 1—5 月。","同向次数低于始终判断增产。"][j],12,INK)
    note(f,.058,.143,"蓝色  按价差变化方向判断",11,BLUE,True)
    note(f,.30,.143,"灰色  始终判断增产",11,INK,True)
    note(f,.565,.143,"同一历史窗口内的对照，未做样本外预测。",11,INK)
    return f


def gaps(a,t):
    f=start(5,"05   成本口径","136 个配对日中，有 67 天的两种价差一正一负",
            "通惠报告与行业表都提供锂辉石路线的成本估算。按同日、同一现货价配对，9 个月共匹配 136 天。",
            "通惠成本报告及行业日表   /   原表 成本代理逐日.csv、成本代理跨月.csv、采购窗口对照.csv、static_check.csv")
    ax=frame(f,[.102,.25,.40,.432])
    data=a["proxy"]["coverage"]
    opposite=np.array([r["opposite_days"] for r in data])
    count=np.array([r["matched_days"] for r in data])
    ax.barh(np.arange(len(data)),count,color=GRAY,height=.61)
    ax.barh(np.arange(len(data)),opposite,color=ORANGE,height=.61)
    for i,(v,n) in enumerate(zip(opposite,count)):
        ax.text(n+.55,i,f"{v} / {n}",color=NAVY,fontsize=10,va="center")
    ax.set(xlim=(0,29),xticks=[0,5,10,15,20],yticks=range(len(data)),yticklabels=[r["month"] for r in data])
    ax.yaxis.grid(False)
    ax.invert_yaxis()
    note(f,.058,.714,"橙色为符号相反天数，整条为配对天数",12,ORANGE,True)
    note(f,.058,.17,"只列有配对的月份。2025 年 9 月的 22 个报价日中有 19 天反向。",10,INK)
    for y,title,desc in [
        (.71,"能否判断企业何时停产？","两套成本的五次相邻月变化方向一致，但只有\n一对覆盖两月全部报价日。价差无法直接判定盈亏。"),
        (.515,"能否用采购期确定排产期？","永杉披露的三季采购价，固定平移月均报价均\n无法同时匹配。日度报价允许当期或前一月，\n采购时间仍不能直接推成生产时间。"),
        (.287,"生产方程还需要解释什么？","26 次当期比较中有 10 次，四种五项投入口径下\n的价差都与开工率反向。需继续核对工资、调产\n和产能约束，无法单独归给某一项。")]:
        note(f,.548,y,title,14,TEAL,True)
        note(f,.548,y-(.077 if desc.count("\n")==1 else .094),desc,12,INK)
    return f


def render(inputs, out):
    require(out.suffix.lower()==".pdf" and not out.exists(), "Choose a new PDF")
    require(not out.resolve().is_relative_to(RECEIPT.parents[2]), "Save outside the repository")
    a=read(inputs/"audit.json")
    if RECEIPT.exists():
        require(a==read(RECEIPT),"Different audit version")
    t={k:rows(inputs/k,v) for k,v in a["local_sha256"].items()}
    require({k:len(v) for k,v in t.items()}==a["row_counts"],"Row counts")
    require(a["primary"]["candidate"] is None and a["proxy"]["opposite_gap"]==67 and
            a["calendar_check"]["group_sizes"]["balanced"]==31, "Refresh annotations")
    with out.open("xb") as f, PdfPages(f, metadata={"Title":"碳酸锂研究｜成本与排产"}) as pdf:
        for fn in (monthly, lag_chart, sensitivity, expanded, gaps):
            fig=fn(a,t)
            pdf.savefig(fig)
            plt.close(fig)
    print(out.name, digest(out))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    render(args.inputs,args.out)
