"""Draw the two result charts used in the report, from the metrics.json files the runs wrote.

    python tools/make_report_figures.py

    figures/fog_severity.(pdf|png)       AP against synthetic fog strength, all six models
    figures/synthetic_vs_real.(pdf|png)  share of clean AP kept under synthetic fog and under real fog
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Colour and marker stay with the model in every chart. Each set drawn together passes the colour-blind check.
STYLE = {
    "yolov8s": ("YOLOv8s (pretrained)", "#257de0", "o"),
    "yolo11s": ("YOLO11s (pretrained)", "#00b894", "s"),
    "fasterrcnn": ("Faster R-CNN (pretrained)", "#f2a600", "^"),
    "retinanet": ("RetinaNet (pretrained)", "#ec4647", "D"),
    "yolov8s_clean": ("YOLOv8s fine-tuned, clean (control)", "#ee7fac", "v"),
    "yolov8s_fogmix": ("YOLOv8s fine-tuned, fog-mix", "#008a17", "p"),
}
CONDITIONS = ["clean", "fog1", "fog2", "fog3", "fog4", "fog5"]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42, "savefig.dpi": 300})


def tidy(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def line(ax, xs, ys, key, **kw):
    name, color, marker = STYLE[key]
    ax.plot(xs, ys, color=color, linewidth=1.6, marker=marker, markersize=5.5, markeredgecolor="white",
            markeredgewidth=0.9, label=name, solid_capstyle="round", solid_joinstyle="round", clip_on=False, **kw)


def end_labels(ax, x, values, min_gap):
    """Write each value at the line's end, nudging neighbours apart so no two overlap."""
    order = sorted(values, key=values.get)
    ys = [values[k] for k in order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    shift = (sum(values[k] for k in order) - sum(ys)) / len(ys)  # keep the group centred on the true values
    for k, y in zip(order, ys):
        ax.text(x, y + shift, f"{values[k]:.1f}", va="center", ha="left", fontsize=7, color=INK)


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=7, handlelength=1.8, labelcolor=INK, borderaxespad=0, **kw)


def fog_severity(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)
    panels = [("Four pretrained detectors", ["yolo11s", "yolov8s", "fasterrcnn", "retinanet"]),
              ("YOLOv8s before and after fine-tuning", ["yolov8s", "yolov8s_fogmix", "yolov8s_clean"])]
    for ax, (title, keys) in zip(axes, panels):
        for k in keys:
            line(ax, range(6), [table[k][c] for c in CONDITIONS], k)
        end_labels(ax, 5.18, {k: table[k]["fog5"] for k in keys}, min_gap=1.25)
        tidy(ax)
        ax.set_title(title, fontsize=8, color=INK, loc="left", pad=30)
        ax.set_xticks(range(6), ["clean", "1", "2", "3", "4", "5"])
        ax.set_xlabel("Synthetic fog severity")
        ax.set_xlim(-0.25, 5.75)
        ax.set_ylim(28, 49)
        legend(ax, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, columnspacing=1.2)
    axes[0].set_ylabel("AP on the five shared classes")
    fig.tight_layout(w_pad=2.0)
    save(fig, out)


def synthetic_vs_real(table, real, out):
    keys = ["yolo11s", "yolov8s", "fasterrcnn", "retinanet"]
    kept = {k: (100 * table[k]["mPC"] / table[k]["clean"], 100 * real[k] / table[k]["clean"]) for k in keys}
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    for k in keys:
        line(ax, [0, 1], kept[k], k)
    end_labels(ax, -0.07, {k: kept[k][0] for k in keys}, min_gap=1.9)
    for t in ax.texts:
        t.set_ha("right")
    low, high = min(v[1] for v in kept.values()), max(v[1] for v in kept.values())
    ax.text(1.07, (low + high) / 2, f"{low:.1f} to {high:.1f}\n(all four)", va="center", ha="left", fontsize=7)
    tidy(ax)
    ax.set_xticks([0, 1], ["Synthetic fog\n(mean of severities 1 to 5)", "Real fog\n(RTTS)"])
    ax.set_xlim(-0.45, 1.6)
    ax.set_ylim(60, 96)
    ax.set_ylabel("AP as % of clean COCO AP")
    legend(ax, loc="lower left", bbox_to_anchor=(-0.12, 1.02), ncol=2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, out)
    return kept


def save(fig, out):
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    def ap(run):
        path = ROOT / "runs" / run / "metrics.json"
        if not path.exists():
            sys.exit(f"{path} is missing; run tools/sweep.py for that model first")
        return 100 * json.loads(path.read_text())["AP"]

    table = {k: {c: ap(f"{k}_{c}") for c in CONDITIONS} for k in STYLE}
    for row in table.values():
        row["mPC"] = sum(row[c] for c in CONDITIONS[1:]) / 5
    real = {k: ap(f"rtts/{k}") for k in STYLE}
    fog_severity(table, ROOT / "figures/fog_severity")
    kept = synthetic_vs_real(table, real, ROOT / "figures/synthetic_vs_real")
    for k, (synthetic, rtts) in kept.items():
        print(f"  {k:12s} keeps {synthetic:.1f}% under synthetic fog, {rtts:.1f}% on real fog")
