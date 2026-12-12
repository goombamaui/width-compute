"""Three-panel width/work figure for the paper, from the Dec 2 slide data (render_population.read_curves)."""
import os, sys, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(os.environ.get("WIDTH_ARCHIVE", "archive"))  # archived run data, not included
HERE = BASE / "runs/20261202-final-stretch"
sys.path.insert(0, str(HERE))
import render_population as rp

out = Path(sys.argv[1])
args = argparse.Namespace(data=HERE / "data", archive=BASE / "runs/20261201-slide-precision",
                          exact=BASE / "mathematics/width-mechanism-20261116/checks")
curves = rp.read_curves(args)
rp.style()
plt.rcParams.update({"font.size": 7})
fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.95), layout="constrained")
spec = {"correlation": ("Correlation", r"Work $mT_{95}/d$", (1.5, 3, 6, 12, 24, 48)),
        "mse": ("MSE", r"Work $mT_{95}/d^3$", (.04, .1, .3, 1., 3.)),
        "bce": ("BCE", r"Work $mT_{95}/d^3$", (1., 2., 5., 10., 20., 40.))}
for ax, (loss, (points, model)) in zip(axs, curves.items()):
    title, ylabel, yt = spec[loss]
    ax.plot(model.width, model.work, "--", color=rp.RUST, lw=1.2, label="Predicted model")
    rp.plot_points(ax, points)
    for line in ax.lines[1:]:
        line.set_markersize(3)
    rp.axes(ax, (6, 16, 64, 256, 1024, 4096), (5.4, 5020))
    ax.set_xticks((6, 16, 64, 256, 4096), ("6", "16", "64", "256", "4,096"), fontsize=6)
    ax.set(xlabel=r"Width $m$", ylabel=ylabel, title=title)
    opt, label = {"correlation": (16, r"$m^*=16$"), "mse": (157, r"$m^*\approx157$"),
                  "bce": (145, r"$m^*\approx145$")}[loss]
    ax.axvline(opt, ls=":", color=rp.INK, lw=0.9, zorder=1)
    ax.text(opt * 1.12, 0.97, label, transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=7, color=rp.INK)
    ax.set_yticks(yt, [f"{y:g}" for y in yt])
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=6.5)
fig.savefig(out)
print("wrote", out)
