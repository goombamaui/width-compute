import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":7,"font.family":"DejaVu Sans"})
d=pd.read_csv(sys.argv[1]); TEAL,RUST="#006F71","#B5532E"
fig,ax0=plt.subplots(1,1,figsize=(3.2,2.0),layout="constrained"); axs=[ax0]
for ax,(loss,title) in zip(axs,[("correlation","Correlation")]):
    for meth,c in [("Population flow",RUST),("SGD",TEAL)]:
        s=d[(d.loss==loss)&(d.method==meth)].sort_values("width")
        y=s.work/s.series_minimum; lo=s.lo/s.series_minimum; hi=s.hi/s.series_minimum
        if meth=="SGD":
            fin=np.isfinite(hi)
            ax.errorbar(s.width[fin],y[fin],yerr=[y[fin]-lo[fin],hi[fin]-y[fin]],fmt="o",ms=2.5,color=c,lw=0.8,capsize=1.5,label="Fresh-example SGD")
            ax.plot(s.width[~fin],y[~fin],"^",mfc="none",color=c,ms=4)
        else:
            ax.plot(s.width,y,"-",color=c,lw=1.1,label="Population flow")
    ax.set_xscale("log",base=2); ax.set_yscale("log")
    ax.set(title=title,xlabel=r"Width $m$",ylabel="Work / series minimum")
    ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",lw=0.3,alpha=0.5)
axs[0].legend(frameon=False,fontsize=6.5)
fig.savefig(sys.argv[2])
for loss in ["correlation","mse"]:
    for meth in ["SGD","Population flow"]:
        s=d[(d.loss==loss)&(d.method==meth)]; print(loss,meth,"min width",s.loc[s.work.idxmin(),"width"],"widths",s.width.min(),s.width.max(),len(s))
