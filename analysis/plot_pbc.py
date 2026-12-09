"""Plot the five-seed PBC classification matrices (Figures 6 and 7)."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from analyze_results import CLASSES, CONDITIONS, SEEDS, load_table, matrices

def plot(directory, out, formats):
    counts = matrices(load_table(directory, 5))
    def rates(method, cond):
        m = np.stack([counts["PBC", method, seed, cond] for seed in SEEDS])
        return (100 * m / m.sum(axis=2, keepdims=True)).mean(axis=0)
    base = [rates("SwinIR-ViT", c) for c in CONDITIONS]
    bacrs = [rates("SwinIR-ViT + BACRS", c) for c in CONDITIONS]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.5, "pdf.fonttype":42,
                         "svg.fonttype":"none","axes.linewidth":0.5,"xtick.major.size":0,"ytick.major.size":0})
    seq = LinearSegmentedColormap.from_list("pbc_rate", ["#f7fafb", "#86bbca", "#15556c"])
    div = LinearSegmentedColormap.from_list("pbc_delta", ["#78406c", "#f7f6f5", "#096477"])
    out.mkdir(parents=True,exist_ok=True)
    for num, vals, cmap, norm, ticks, unit in [
        (6, bacrs, seq, Normalize(0,100), [0,25,50,75,100], "Rate (%)"),
        (7, [b-s for s,b in zip(base,bacrs)], div, Normalize(-0.5,0.5),
         [-0.5,-0.25,0,0.25,0.5], "Difference (pp)")]:
        fig=plt.figure(figsize=(7.1,3.15),facecolor="white")
        axes=[fig.add_axes([x,0.19,0.323,0.72]) for x in (0.09,0.505)]
        for j,(ax,v) in enumerate(zip(axes,vals)):
            im=ax.imshow(v,interpolation="nearest",aspect="equal",cmap=cmap,norm=norm)
            ax.set_xticks(range(5),CLASSES); ax.set_yticks(range(5),CLASSES)
            ax.tick_params(axis="both",pad=4,labelsize=8)
            ax.set_xticks(np.arange(0.5,4.5),minor=True);ax.set_yticks(np.arange(0.5,4.5),minor=True)
            ax.tick_params(which="minor",length=0)
            ax.grid(which="minor",color="#c0cbd0",lw=0.45)
            for spine in ax.spines.values(): spine.set_edgecolor("#819299")
            ax.set_title(("(a)  Downsampling alone","(b)  With Gaussian blur")[j],fontsize=9.2,pad=7)
            ax.set_xlabel("Predicted class",labelpad=5)
            if j==0:ax.set_ylabel("True class",labelpad=4)
            for (i,k),x in np.ndenumerate(v):
                if num==6:label=f"{x:.2f}"
                else:label=f"{x:+.2f}".replace("-","−") if abs(x)>=0.005 else "0.00"
                ax.text(k,i,label,ha="center",va="center",fontsize=7.8,
                        color="white" if (num==6 and x>65) or (num==7 and abs(x)>.31) else "#17292f")
        cb=fig.colorbar(im,cax=fig.add_axes([.864,.254,.016,.53]),ticks=ticks)
        cb.ax.tick_params(labelsize=7.5,pad=3);cb.outline.set_linewidth(.45)
        cb.set_label(unit,labelpad=5,fontsize=8)
        for fmt in formats:
            metadata={"Title":f"Figure {num}. PBC classification across five training seeds"} if fmt in ("pdf","svg") else {}
            if fmt=="svg": metadata["Date"]=None
            fig.savefig(out/f"fig{num}.{fmt}",format=fmt,metadata=metadata,dpi=320)
        plt.close(fig)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir",type=Path,default=Path("."))
    cli.add_argument("--output-dir",type=Path,default=Path("."))
    cli.add_argument("--formats",nargs="+",choices=("pdf","svg","png"),default=["pdf"])
    a=cli.parse_args()
    plot(a.data_dir,a.output_dir,a.formats)
