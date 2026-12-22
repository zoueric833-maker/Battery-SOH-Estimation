"""Generate plots for exploratory analysis from the verified files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from prepare import ROOT, OUT, BLOBS, FEATURES, read_cell, np, pd

FIG = ROOT / "figures"
COLORS = dict(zip(BLOBS, ["#006d77", "#ca5529", "#4662b3", "#975387"]))
INK = "#173448"
FONT = next((x for x in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
             if x in font_manager.get_font_names()), "DejaVu Sans")
plt.rcParams.update({"font.family":FONT,"font.size":11,"axes.unicode_minus":False,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":"#c6d2d7","text.color":INK,"axes.labelcolor":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.titleweight":"bold","axes.titlepad":12,
    "xtick.major.size":0,"ytick.major.size":0,"axes.labelpad":8,"legend.frameon":False})


def finish(fig, name):
    for ax in fig.axes:
        if not ax.images:
            ax.grid(axis="y",color="#dce6e9",lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(pad=6)
    fig.savefig(FIG / (name+".png"), dpi=160, facecolor="white", bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def draw():
    FIG.mkdir(exist_ok=True)
    a, b, cor = [pd.read_csv(OUT / (n+".csv")) for n in ("cycle_audit","features","correlations")]
    fig, axes = plt.subplots(2,2,figsize=(11,5.9),layout="constrained",sharey=True,sharex=True)
    for ax,(cell,s) in zip(axes.flat,a.groupby("cell")):
        ax.plot(s.cycle,s.soh_pct,color=COLORS[cell],lw=2)
        ax.scatter(s.cycle.iloc[-1],s.soh_pct.iloc[-1],color=COLORS[cell],s=30,zorder=3)
        ax.set_title(f"{cell}     {s.soh_pct.iloc[0]:.1f}% → {s.soh_pct.iloc[-1]:.1f}%",loc="left",color=COLORS[cell])
        ax.set(xlim=(0,172),ylim=(54,105),xticks=[1,40,80,120,160],yticks=[60,70,80,90,100])
        if ax.get_subplotspec().is_first_col(): ax.set_ylabel("SOH (%)")
        if ax.get_subplotspec().is_last_row(): ax.set_xlabel("放电序号")
    finish(fig,"01_soh")

    fig, axes = plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
    records=read_cell("B0005")
    for n,color in zip([2,80,168],["#006d77","#4662b3","#ca5529"]):
        row=a[(a.cell=="B0005") & (a.cycle==n)].iloc[0]
        for ax,key in zip(axes, ["charge_records","discharge_record"]):
            d=records[int(row[key])-1]["data"]
            use=d["Current_charge"]>=1.425 if key=="charge_records" else d["Current_measured"] < -1.8
            time=d["Time"][use]
            ax.plot((time-time[0])/60,d["Voltage_measured"][use],label=f"第 {n} 次",color=color,lw=2)
    axes[0].axhspan(3.9,4.1,color="#006d77",alpha=.07)
    for ax,title in zip(axes, ["B0005   恒流充电","B0005   带载放电"]):
        ax.set(xlabel="该阶段经过时间 (min)",ylabel="电压 (V)")
        ax.set_title(title,loc="left")
        ax.legend(fontsize=9,loc="lower right" if ax==axes[0] else "lower left")
    finish(fig,"02_voltage")

    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained",sharey=True)
    for ax,key,title in zip(axes,["cc_s","cc_delta_c"],["恒流充电时长 (min)","恒流末温 − 初温 (°C)"]):
        for cell,s in b.groupby("cell"):
            ax.scatter(s[key]/(60 if key=="cc_s" else 1),s.soh_pct,s=13,alpha=.72,
                       color=COLORS[cell],label=cell,edgecolor="none")
        ax.set_xlabel(title)
    axes[0].legend(fontsize=9,loc="upper left",markerscale=1.5)
    axes[0].set_ylabel("SOH (%)")
    axes[1].axvline(0,ls="--",lw=1,color="#93a7b0")
    finish(fig,"03_scatter")

    order=["cc_s","window_s","decay_per_h","cv_to_100ma_s","slope_mv_s","cc_delta_c","peak_temp_c"]
    r=cor[cor.method=="pearson"].pivot(index="feature",columns="cell",values="r").loc[order,[*BLOBS,"all"]]
    fig,ax=plt.subplots(figsize=(11,4.6),layout="constrained")
    cmap=LinearSegmentedColormap.from_list("r",["#ac431f","#fffefd","#00636a"])
    ax.imshow(r.to_numpy(),vmin=-1,vmax=1,cmap=cmap,aspect="auto")
    ax.set_yticks(range(len(r)),[FEATURES[x] for x in r.index])
    ax.set_xticks(range(5),[*BLOBS,"合并"])
    ax.xaxis.tick_top()
    ax.tick_params(pad=10)
    for (i,j),v in np.ndenumerate(r.to_numpy()):
        ax.text(j,i,f"{v:+.3f}",color="white" if abs(v)>.65 else INK,ha="center",va="center",weight="bold" if j==4 else "normal")
    ax.axvline(3.5,color="white",lw=3)
    finish(fig,"04_pearson")


if __name__=="__main__":
    draw()
