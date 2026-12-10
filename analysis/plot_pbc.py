"""Reproduce Figures 6 and 7 from the five-seed confusion counts in Table S5."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np

from analyze_results import CLASSES, CONDITIONS, SEEDS, load_table

DATASETS = ("Raabin-WBC", "In-house", "PBC")
HEADERS = ("Raabin-WBC Test-A", "In-house development split", "PBC test set")
METHODS = ("SwinIR-ViT", "SwinIR-ViT + BACRS")
SUPPORT = {
    "Raabin-WBC": (2660, 1034, 234, 322, 89),
    "In-house": (800, 648, 284, 92, 60),
    "PBC": (1011, 367, 445, 927, 349),
}
WIDTH, HEIGHT = 462, 258  # points at manuscript size


def read_rates(directory):
    """Return row percentages by condition, dataset, seed, method, true and predicted class."""
    data = np.full((len(CONDITIONS), len(DATASETS), len(SEEDS), 2, 5, 5), -1, dtype=int)
    for r in load_table(directory, 5):
        ix = (CONDITIONS.index(r["condition"]), DATASETS.index(r["dataset"]),
              SEEDS.index(int(r["seed"])), METHODS.index(r["method"]),
              CLASSES.index(r["true_class"]))
        if (data[ix] >= 0).any():
            raise ValueError(f"Repeated row in S5 at {ix}")
        data[ix] = [int(r["pred_" + lab]) for lab in CLASSES]
    if (data < 0).any():
        raise ValueError("Missing rows or negative counts in S5")
    for col, dataset in enumerate(DATASETS):
        if not np.all(data[:, col].sum(axis=-1) == SUPPORT[dataset]):
            raise ValueError(f"Class counts differ from Table 1 for {dataset}")
    return 100.0 * data / data.sum(axis=-1, keepdims=True)


def label(value, delta):
    # Resolve ties at the second decimal place consistently after floating-point averaging.
    value = Decimal(f"{value:.10f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if not value:
        return "0.00"
    if delta:
        return f"{value:+.2f}".replace("-", "\N{MINUS SIGN}")
    return f"{value:.2f}"


def ink(rgb):
    c = np.array(rgb[:3])
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055)**2.4)
    return "white" if c @ [0.2126, 0.7152, 0.0722] < 0.24 else "#102833"


def draw(out, num, values, formats):
    delta = num == 7
    if delta:
        palette = ["#763360", "#bd8fa9", "#faf9f8", "#75b5be", "#00546c"]
        norm = Normalize(-3, 3)
        ticks = [-3, -2, -1, 0, 1, 2, 3]
        legend = "Change\n(pp)"
        title = "BACRS minus standard training in percentage points"
    else:
        palette = ["#f8fbfc", "#add6df", "#6eacbf", "#337f96", "#104e66"]
        norm = Normalize(0, 100)
        ticks = [0, 25, 50, 75, 100]
        legend = "Rate\n(%)"
        title = "BACRS confusion matrices in row percentages"
    if values.min() < norm.vmin or values.max() > norm.vmax:
        raise ValueError("Expand the shared scale to include every matrix entry")
    cmap = LinearSegmentedColormap.from_list("cells", palette, N=1025)
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    def text(x, y, value, size, **kwargs):
        fig.text(x / WIDTH, y / HEIGHT, value, ha="center", va="center",
                 fontsize=size, color="#142c38", **kwargs)

    left, side, gap, height = 35, 125, 8.5, 94
    for j, dataset in enumerate(DATASETS):
        center = left + (side + gap) * j + side / 2
        text(center, 248, HEADERS[j], 8.7, fontweight="bold")
        text(center, 237.5, f"n = {sum(SUPPORT[dataset]):,}", 7.8)
    for i, bottom in enumerate((135, 25)):
        text(6.8, bottom + height / 2,
             ("Downsampling alone", "With Gaussian blur")[i], 8.0, rotation=90)
        for j in range(3):
            x0 = left + (side + gap) * j
            ax = fig.add_axes([x0 / WIDTH, bottom / HEIGHT, side / WIDTH, height / HEIGHT])
            ax.set(xlim=(0, 5), ylim=(5, 0))
            ax.set_xticks(np.arange(5) + 0.5, CLASSES)
            ax.set_yticks(np.arange(5) + 0.5, CLASSES if not j else [])
            ax.tick_params(axis="both", labelsize=7.4, length=0, pad=2.8, colors="#223944")
            for spine in ax.spines.values():
                spine.set(color="#81959e", linewidth=0.45)
            for (r, c), val in np.ndenumerate(values[i, j]):
                color = cmap(norm(val))
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color,
                                       edgecolor="#c6d4d9", linewidth=0.40))
                description = label(val, delta)
                t = ax.text(c + 0.5, r + 0.5, description, ha="center", va="center",
                            fontsize=7.2 if len(description) == 6 else 7.6,
                            color=ink(color), fontweight="bold" if r == c else "normal")
                t.set_gid(f"f{num}-panel{i}{j}-cell{r}{c}")
    text(left + (3 * side + 2 * gap) / 2, 5, "Predicted class", 8.0)
    text(445, 218, legend, 7.5, linespacing=1.06)
    cax = fig.add_axes([436 / WIDTH, 46 / HEIGHT, 6.2 / WIDTH, 153 / HEIGHT])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=ticks)
    cb.ax.tick_params(labelsize=7.3, pad=2.4, length=1.7, width=0.45, colors="#223944")
    cb.outline.set_edgecolor("#78909a")
    cb.outline.set_linewidth(0.45)
    if delta:
        cb.set_ticklabels(["\N{MINUS SIGN}3", "\N{MINUS SIGN}2", "\N{MINUS SIGN}1", "0", "+1", "+2", "+3"])
    info = f"Figure {num}. {title}. Raabin-WBC, in-house and PBC. Five paired seeds."
    for fmt in formats:
        meta = {"Title": info}
        if fmt == "svg":
            meta.update(Date=None, Description="Rows are annotated cell types. Columns are predicted classes. The upper panels show downsampling alone and the lower panels include Gaussian blur.")
        if fmt == "pdf":
            meta.update(CreationDate=None, ModDate=None)
        fig.savefig(out / f"fig{num}.{fmt}", format=fmt, dpi=600, metadata=meta)
    plt.close(fig)


def plot(directory, out, formats):
    rates = read_rates(directory)
    standard, bacrs = rates[:, :, :, 0], rates[:, :, :, 1]
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "svg.fonttype": "path", "svg.hashsalt": "BACRS-S5", "pdf.fonttype": 42,
                         "text.usetex": False, "axes.unicode_minus": True}):
        draw(out, 6, bacrs.mean(axis=2), formats)
        draw(out, 7, (bacrs - standard).mean(axis=2), formats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir", type=Path, default=Path("."))
    cli.add_argument("--output-dir", type=Path, default=Path("."))
    cli.add_argument("--formats", nargs="+", choices=("pdf", "svg", "png"), default=["pdf"])
    args = cli.parse_args()
    plot(args.data_dir, args.output_dir, args.formats)
