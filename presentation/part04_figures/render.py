"""Render Part 04 figures from official-train pixels and saved official-test results."""
import argparse
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mamba_starter"))
from t5_preprocess import downsample, read_images

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-root", type=Path, default=ROOT / "phase2_t5/data/FashionMNIST/raw")
parser.add_argument("--results", type=Path, default=ROOT / "phase2_t5/results/mamba-final-test/combined_test.json")
parser.add_argument("--output-dir", type=Path, default=ROOT / "phase2_t5/outputs/part04-figures")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

blue, pale, gray, ink = "#315BDD", "#A6B9F2", "#708096", "#152238"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": ink,
                     "axes.labelcolor": ink, "xtick.color": gray, "ytick.color": ink})
conditions = json.loads(args.results.read_text())["conditions"]
scans = ["raster", "snake", "random", "blockwise", "spiral"]


def measure(width, scan, metric):
    values = []
    for run in sorted(conditions[str(width)][scan]["seeds"], key=lambda v: v["seed"]):
        matrix = np.asarray(run["confusion_matrix"])
        f1 = 200 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))
        values.append({"shirt": f1[6], "macro": f1.mean(), "accuracy": 100 * matrix.trace() / matrix.sum(),
                       "rms": run["relative_rms_change_pct"]}[metric])
    return np.array(values)


def canvas(height):
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=.18, right=.96, top=.93, bottom=.27 if height<2.3 else .22)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color="#E7ECF2", lw=.7)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(args.output_dir / (name + ".png"), dpi=240, facecolor="white")
    plt.close(fig)


images = read_images(args.data_root, "train")
totals = np.zeros(3)
for batch in np.array_split(images, 40):
    pixels = downsample(batch)
    snake = pixels.copy()
    snake[:, 1::2] = pixels[:, 1::2, ::-1]
    for i, dif in enumerate([np.diff(pixels, axis=2), pixels[:, 1:, 0] - pixels[:, :-1, -1],
                             snake[:, 1:, 0] - snake[:, :-1, -1]]):
        totals[i] += np.abs(dif).reshape(len(batch), -1).mean(1, dtype=np.float64).sum()
values = totals / len(images)
fig, ax = canvas(1.95)
ax.barh(range(3), values, height=.48, color=[gray, blue, pale])
for y, v in enumerate(values):
    ax.text(v+.0015, y, f"{v:.4f}", va="center", weight="bold")
ax.set(yticks=range(3), yticklabels=["Within row (both)", "Raster boundary", "Snake boundary"],
       xlim=(0,.115), xlabel="Mean absolute intensity change (0–1 scale)")
ax.invert_yaxis()
save(fig,"boundary")

fig, ax = canvas(2.55)
fig.subplots_adjust(right=.77)
for y, scan in enumerate(scans):
    v = measure(4, scan, "rms")
    ax.barh(y, v.mean(), height=.48, color=pale if scan=="random" else "#D1DBE6")
    ax.scatter(v, [y]*3, color=blue if scan=="random" else gray, s=24,zorder=3)
    ax.text(1.04, y, f"{v.mean():.1f} ± {v.std(ddof=1):.1f}%",
            transform=ax.get_yaxis_transform(), va="center", ha="left")
ax.set(xlim=(0,95), xticks=[0,20,40,60,80], yticks=range(5),yticklabels=[s.title() for s in scans],
       xlabel="Relative RMS change (%)")
ax.invert_yaxis()
save(fig,"conv_response")

fig, ax = plt.subplots(figsize=(10,3))
ax.axis("off")
data=[]
for scan in scans:
    cells=[scan.title()]
    for width in (4,1):
        for metric in ("accuracy","macro"):
            v=measure(width,scan,metric)
            cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}")
    cells.append(f"{(measure(4,scan,'macro')-measure(1,scan,'macro')).mean():.2f}")
    data.append(cells)
# Two-level heading: each kernel spans its accuracy and macro-F1 columns.
edges = np.array([0, 1.12, 2.54, 3.96, 5.38, 6.80, 7.95])
centers = (edges[:-1] + edges[1:]) / 2
fig.subplots_adjust(left=.01, right=.99, top=.98, bottom=.02)
ax.set(xlim=(edges[0], edges[-1]), ylim=(7, 0))
for left, right, title in [(1, 3, "d_conv = 4"), (3, 5, "d_conv = 1")]:
    ax.text((edges[left] + edges[right])/2, .43, title,
            ha="center", va="center", color=blue, weight="bold", fontsize=14)
headers = ["Scan", "Accuracy (%)", "Macro-F1 (%)", "Accuracy (%)", "Macro-F1 (%)", "F1 drop (pp)"]
for col, label in enumerate(headers):
    ax.text(.08 if col == 0 else centers[col], 1.44, label, va="center",
            ha="left" if col == 0 else "center", weight="bold", color="#475569", fontsize=11)
ax.axhspan(4, 5, color="#EDF2FF", zorder=0)
for row, cells in enumerate(data):
    for col, value in enumerate(cells):
        emph = row == 2 and col in (0, 5)
        ax.text(.08 if col == 0 else centers[col], row + 2.5, value,
                ha="left" if col == 0 else "center", va="center",
                color=blue if emph else ink, weight="bold" if emph else "normal", fontsize=12)
for y in range(2, 8):
    ax.hlines(y, edges[0], edges[-1], color="#BCC8DA" if y in (2, 7) else "#D9E1EC",
              linewidth=.95 if y in (2, 7) else .65, clip_on=False)
for i in range(1, 6):
    group_edge = i in (1, 3, 5)
    ax.vlines(edges[i], .15 if group_edge else 1.05, 7,
              colors="#B5C3D7" if group_edge else "#DCE3ED", linewidth=.9 if group_edge else .65)
save(fig,"test_performance")


def paired_plot(name, labels, before, after, axis_label, limits, height):
    fig,ax=canvas(height)
    for y,(a,b) in enumerate(zip(before,after)):
        ax.plot([a,b],[y,y],lw=2,color="#B4C3DC")
        ax.scatter([a,b],[y,y],s=48,color=[gray,blue],zorder=3)
        ax.annotate(f"{a:.2f}",(a,y),xytext=(-8 if a<b else 8,0),textcoords="offset points",
                    ha="right" if a<b else "left",va="center",color=gray)
        ax.annotate(f"{b:.2f}",(b,y),xytext=(8 if a<b else -8,0),textcoords="offset points",
                    ha="left" if a<b else "right",va="center",color=blue,weight="bold")
        ax.text(1.01,y,f"{b-a:+.2f} pp",transform=ax.get_yaxis_transform(),va="center",weight="bold")
    fig.subplots_adjust(right=.84,top=.77)
    ax.scatter([],[],color=gray,label="d_conv = 4");ax.scatter([],[],color=blue,label="d_conv = 1")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.03),frameon=False,ncol=2,fontsize=11)
    ax.set(xlim=limits,ylim=(len(labels)-.5,-.5),yticks=range(len(labels)),yticklabels=labels,xlabel=axis_label)
    save(fig,name)


gaps=[measure(w,"snake","macro")-measure(w,"random","macro") for w in (4,1)]
paired_plot("seed_gaps",["Seed 0","Seed 1","Seed 2"],*gaps,"Snake − Random macro-F1 (pp)",(0,6.2),2.6)
shirts=[[measure(w,s,"shirt").mean() for s in ("snake","random")] for w in (4,1)]
paired_plot("shirt_f1",["Snake","Random"],*shirts,"Shirt F1 (%)",(47,67),2.25)
