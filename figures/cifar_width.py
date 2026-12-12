"""CIFAR-10 compute-to-target figure: archived Dec 8 traces plus Dec 11 runs.

Protocol traces are cut at the archived epoch cutoff (28 shallow, 20 ResNet).
Runs in raw-long/ use the same code and seeds with a longer cutoff; since the
learning rate is constant after the 3-epoch warmup, their first 28 (20) epochs
are protocol runs, and the remainder forms a separately labelled arm.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "old/before-final-paper/runs/20261208-conv-width/cifar"
TEAL, PURPLE, CUTOFF, ORANGE = "#126D73", "#795397", "#7B5753", "#C26A1B"


def three_blocks(w):
    return f"{w}x{2*w}x{4*w}"


def resnet(w):
    return "resnet18" if w == 64 else f"resnet18-{w}"


def trace(folder, model, seed):
    paths = [p for p in folder.glob(f"{model}_{seed}_*_45000.csv")
             if abs(float(p.stem.rsplit("_", 3)[2]) - 0.10) < 1e-9]
    if not paths:
        return None
    path, = paths
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def endpoint(rows, target, cutoff):
    """(training FLOPs, hit) at first epoch <= cutoff with val_acc >= target."""
    rows = rows[:cutoff]
    hit = next((r for r in rows if float(r["val_acc"]) >= target), None)
    return int((hit or rows[-1])["train_dense_flops"]), hit is not None, len(rows)


def collect(family, widths, seeds, target, cutoff, folders, need_full=True):
    out, notes = {}, []
    for w in widths:
        runs = []
        for s in seeds:
            for folder in folders:
                rows = trace(folder, family(w), s)
                if rows is None:
                    continue
                if len(rows) < cutoff and need_full:
                    notes.append(f"incomplete {family(w)} seed {s}: {len(rows)}/{cutoff} epochs in {folder.name}")
                    break
                cost, hit, n = endpoint(rows, target, cutoff)
                if not hit and n < cutoff:
                    notes.append(f"running {family(w)} seed {s}: {n}/{cutoff} epochs, no hit yet")
                    break
                runs.append((s, cost, hit, n))
                break
        if runs:
            out[w] = runs
    return out, notes


def censored_median(runs):
    # Censored costs exceed every hit at that width (the cutoff budget is the
    # largest attainable hit cost), so they sort last; inf marks them.
    vals = sorted(c / 1e12 if h else np.inf for _, c, h, _ in runs)
    m = float(np.median(vals))
    return m if np.isfinite(m) else np.nan


def draw(ax, endpoints, color, label, jitter=1.0, stops=True, marker="o", ls="-", line_only=None,
         stop_color=CUTOFF):
    widths = sorted(endpoints)
    for w in widths:
        crosses = [c / 1e12 for _, c, h, _ in endpoints[w] if h]
        cens = [c / 1e12 for _, c, h, _ in endpoints[w] if not h]
        if crosses:
            ax.scatter([w * jitter] * len(crosses), crosses, color=color, s=10, alpha=.40,
                       marker=marker)
        if cens and stops:
            b = max(cens)
            ax.scatter(w * jitter, b, marker="^", facecolors="white", edgecolors=stop_color,
                       s=29, zorder=3)
            ax.annotate("", xy=(w * jitter, b * 1.25), xytext=(w * jitter, b * 1.05),
                        arrowprops={"arrowstyle": "->", "color": stop_color, "linewidth": .85})
    # line_only: widths whose protocol runs all hit before the short cutoff, so a
    # longer cutoff leaves their endpoints unchanged; they join the line only.
    full = {**(line_only or {}), **endpoints}
    widths = sorted(full)
    med = [censored_median(full[w]) for w in widths]
    ax.plot(np.array(widths) * jitter, med, marker=marker, ls=ls, color=color,
            markersize=3.7, linewidth=1.35, label=label)


def all_hit(protocol, long):
    """Protocol widths above the long-arm widths whose runs all hit."""
    top = max(long, default=0)
    above = sorted(w for w in protocol if w > top)
    return {w: protocol[w] for w in above[:1] if all(h for _, _, h, _ in protocol[w])}


def style(ax, widths, yticks, ylim, title):
    ax.set(xscale="log", yscale="log", xlabel="Stem channels", ylabel="Training TFLOPs",
           title=title, xticks=widths, yticks=yticks, ylim=ylim)
    ax.set_xticklabels([str(w) for w in widths])
    ax.minorticks_off()
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5E7", linewidth=.6)
    ax.yaxis.set_major_formatter(ScalarFormatter())


def main(shallow_target=.61, res_target=.75, long_arm=True):
    new_raw, new_long = HERE / "raw", HERE / "raw-long"
    shallow = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32)
    residual = (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64)
    gpu_seeds, res_seeds = range(30, 36), range(130, 134)
    # Protocol arm: archived traces first, then new 28/20-epoch runs, then the
    # first 28/20 epochs of the new long runs.
    folders = [OLD / "raw", new_raw, new_long]
    sh, n1 = collect(three_blocks, shallow, gpu_seeds, shallow_target, 28, folders)
    mps, n2 = collect(three_blocks, shallow, (93, 94), shallow_target, 28, [OLD / "local"])
    rs, n3 = collect(resnet, residual, res_seeds, res_target, 20, folders)
    sh_long, n4 = collect(three_blocks, shallow, gpu_seeds, shallow_target, 80, [new_long], False)
    rs_long, n5 = collect(resnet, residual, res_seeds, res_target, 60, [new_long], False)
    notes = n1 + n2 + n3

    plt.rcParams.update({"font.size": 10, "text.color": "#18333B", "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.7, 3.03), layout="constrained")
    draw(a, sh, TEAL, "GPU cohort, 28 epochs", jitter=.986)
    draw(a, mps, PURPLE, "MPS cohort, 28 epochs", jitter=1.014, stops=False)
    draw(b, rs, TEAL, "Median, 20 epochs")
    if long_arm and sh_long:
        draw(a, sh_long, ORANGE, "80-epoch cutoff arm", jitter=.96, marker="s", ls="--",
             line_only=all_hit(sh, sh_long), stop_color=ORANGE)
    if long_arm and rs_long:
        draw(b, rs_long, ORANGE, "60-epoch cutoff arm", jitter=.96, marker="s", ls="--",
             line_only=all_hit(rs, rs_long), stop_color=ORANGE)
    style(a, shallow, [.5, 1, 2, 4, 8], (.44, 15),
          f"Three conv blocks · {shallow_target:.0%} validation accuracy")
    style(b, residual, [3, 10, 30, 100, 300], (2.5, 800),
          f"ResNet-18 · {res_target:.0%} validation accuracy")
    stopped = Line2D([], [], ls="", color=CUTOFF, marker="^", markerfacecolor="white",
                     label="Budget at cutoff (censored)")
    for ax, where in ((a, {"loc": "upper left", "bbox_to_anchor": (.36, 1.02)}),
                      (b, {"loc": "upper left"})):
        h, _ = ax.get_legend_handles_labels()
        ax.legend(handles=[*h, stopped], frameon=False, fontsize=7.5, **where)
    name = "cifar-width" if (shallow_target, res_target) == (.61, .75) else \
        f"cifar-width-{shallow_target:.2f}-{res_target:.2f}"
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=160)
    plt.close(fig)

    with (HERE / f"{name}-endpoints.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "target", "arm", "stem", "seed", "training_flops", "hit", "epochs_seen"])
        for model, tgt, arm, ep in (("three conv blocks", shallow_target, "GPU 28ep", sh),
                                    ("three conv blocks", shallow_target, "MPS 28ep", mps),
                                    ("three conv blocks", shallow_target, "long 80ep", sh_long),
                                    ("ResNet-18", res_target, "GPU 20ep", rs),
                                    ("ResNet-18", res_target, "long 60ep", rs_long)):
            for w, runs in ep.items():
                wr.writerows((model, tgt, arm, w, s, c, h, n) for s, c, h, n in runs)
    for model, ep in (("shallow 28ep", sh), ("shallow long", sh_long), ("resnet 20ep", rs),
                      ("resnet long", rs_long)):
        print(model)
        for w, runs in sorted(ep.items()):
            hits = sum(h for _, _, h, _ in runs)
            print(f"  w={w:>2} n={len(runs)} hits={hits} median={censored_median(runs):.3f} TF  "
                  + " ".join(f"{c/1e12:.2f}{'' if h else '+'}" for _, c, h, _ in runs))
    print("\n".join(notes))


if __name__ == "__main__":
    args = [float(x) for x in sys.argv[1:3]]
    main(*args) if args else main()
