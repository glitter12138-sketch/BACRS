"""Compute BACRS study estimates from the supplementary CSVs (Python 3.10+, NumPy)."""
import argparse
import csv
from collections import defaultdict
from itertools import product
import json
from math import comb, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

DATASETS = ("Raabin-WBC", "In-house", "PBC")
SEEDS = (42, 437, 20261021, 3407, 20261121)
CONDITIONS = ("clean", "blur")
CLASSES = ("NEU", "LYM", "MON", "EOS", "BAS")
BASE, FULL = "SwinIR-ViT (S)", "S + BACRS"


def load_table(directory, n):
    with (directory / f"Supplementary_Table_S{n}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def describe(x):
    x = list(x)
    return {"n": len(x), "mean": mean(x), "sd": stdev(x)}


def paired(x):
    """Two-sided paired t statistics for the five training seeds (four degrees of freedom)."""
    x = list(x)
    stats = describe(x)
    se = stats["sd"] / sqrt(5)
    t = stats["mean"] / se
    z = abs(t) / sqrt(4 + t*t)
    n = sum(a != 0 for a in x)
    positive = sum(a > 0 for a in x)
    sign = min(1.0, 2 * sum(comb(n, k) for k in range(min(positive, n-positive)+1))/2**n)
    return dict(stats, ci=[stats["mean"]-2.776445105198*se, stats["mean"]+2.776445105198*se],
                t=t, p=1-1.5*z+0.5*z**3, positive=positive, sign_p=sign)


def adjust_holm(records):
    running = 0.0
    for rank, row in enumerate(sorted(records, key=lambda r: r["p"])):
        running = max(running, min(1.0, (len(records)-rank)*row["p"]))
        row["holm_p"] = running


def matrices(rows):
    out = defaultdict(lambda: np.zeros((5, 5), dtype=np.int64))
    for r in rows:
        key = r["dataset"],r["method"],int(r["seed"]),r["condition"]
        out[key][CLASSES.index(r["true_class"])] = [int(r["pred_"+c]) for c in CLASSES]
    return out


def cell_metrics(m):
    tp = np.diag(m)
    f = 200*tp/(m.sum(0)+m.sum(1))
    return {"macro_f1": float(f.mean()), "errors": int(m.sum()-tp.sum()),
            "recall": (100*tp/m.sum(1)).tolist(), "class_f1": f.tolist()}


def study(directory):
    s = {n: load_table(directory,n) for n in (1,3,5,6,7,8,9,10,11,13)}
    main = {(r["dataset"],r["training_objective"],int(r["seed"])):float(r["macro_F1_percent"]) for r in s[3]}
    prim = {(r["dataset"],int(r["seed"])):(float(r["SwinIR_ViT_macro_F1_percent"]),float(r["BACRS_macro_F1_percent"])) for r in s[1]}
    for (d, seed), (ordinary, bacrs) in prim.items():
        main[d,BASE,seed]=ordinary
        main[d,FULL,seed]=bacrs
    controls = {(r["dataset"],r["method"],int(r["seed"])):float(r["mean_macro_F1_percent"]) for r in s[8]}
    by_method = defaultdict(list)
    for (d,m,_),v in (main | controls).items():
        by_method[d,m].append(v)
    results = {"objectives":[dict(dataset=d,method=m,**describe(v)) for (d,m),v in by_method.items()]}
    p1=[]; p4=[]; interaction=[]; control_differences=[]
    for d in DATASETS:
        p1.append(dict(dataset=d,**paired([prim[d,i][1]-prim[d,i][0] for i in SEEDS])))
        for m in ("S + independent DS","S + adapted DTS","S + PAR","S + SER"):
            p4.append(dict(dataset=d,comparator=m,**paired([main[d,FULL,i]-main[d,m,i] for i in SEEDS])))
        ix = paired([(main[d,FULL,i]-main[d,"S + PAR",i]) -
                     (main[d,"S + SER",i]-main[d,"S + independent DS",i]) for i in SEEDS])
        interaction.append(dict(dataset=d,mean=ix["mean"],sd=ix["sd"],ci=ix["ci"]))
        for m in ("Clark-style fusion","Focal DS"):
            delta=[main[d,FULL,i]-controls[d,m,i] for i in SEEDS]
            control_differences.append(dict(dataset=d,comparator=m,seeds=SEEDS,difference=delta,**describe(delta)))
    adjust_holm(p1); adjust_holm(p4)
    results.update(primary=p1,components=p4,interaction=interaction,control_differences=control_differences)

    ms=matrices(s[5]); cell_summary=[]
    for d,m,c in product(DATASETS,("SwinIR-ViT","SwinIR-ViT + BACRS"),CONDITIONS):
        fit=[cell_metrics(mat) for (ds,method,seed,cond),mat in ms.items() if (ds,method,cond)==(d,m,c)]
        cell_summary.append(dict(dataset=d,method=m,condition=c,errors=describe(v["errors"] for v in fit),
                                 macro_f1=describe(v["macro_f1"] for v in fit),
                                 recall={cl:describe(v["recall"][i] for v in fit) for i,cl in enumerate(CLASSES)}))
    results["classifications"]=cell_summary
    result_front=[]; costs=[]; profiles=[]
    for d in DATASETS:
        rs=[r for r in s[7] if r["dataset"]==d]
        bic=[float(r["bicubic_flexivit_macro_f1_percent"]) for r in rs]
        baseline=[prim[d,int(r["seed"])][0] for r in rs]
        bacrs=[prim[d,int(r["seed"])][1] for r in rs]
        result_front.append(dict(dataset=d,bicubic=describe(bic),ordinary=describe(baseline),bacrs=describe(bacrs),
            restoration=describe(z-x for z,x in zip(baseline,bic)),supervision=describe(z-x for z,x in zip(bacrs,baseline))))
        rs=[r for r in s[6] if r["dataset"]==d]
        fields=("baseline_total_gpu_h","bacrs_main_gpu_h","reference_fitting_gpu_h","cache_generation_gpu_h",
                "bacrs_total_gpu_h","bacrs_minus_baseline_gpu_h")
        costs.append(dict(dataset=d,**{k:describe(float(x[k]) for x in rs) for k in fields}))
        for m in ("bicubic","swinir","bacrs"):
            op=[float(x[m+"_supported_flops_per_image"])/1e9 for x in rs if x[m+"_supported_flops_per_image"]]
            mem=[float(x[m+"_peak_inference_allocated_mib"]) for x in rs]
            profiles.append(dict(dataset=d,model=m,ms_per_image=describe(float(x[m+"_ms_per_image"]) for x in rs),
                memory_mib=[min(mem),max(mem)],parameters=int(rs[0][m+"_active_parameters"]),
                gflops=(mean(op) if op else None),profile_n=len(op)))
    results.update(front_ends=result_front,training_cost=costs,inference=profiles)
    more=[]
    for n in (8,9,10):
        groups=defaultdict(list)
        for r in s[n]: groups[r["dataset"],r["method"]].append(r)
        for (d,m),rs in groups.items():
            row=dict(table=n,dataset=d,method=m)
            for cond in ("clean","blur","mean"):
                col=cond+"_macro_F1_percent"
                row[cond]=describe(float(r[col]) for r in rs if r[col]!="")
            more.append(row)
    results["additional_scores"]=more
    configurations = defaultdict(dict)
    for r in s[9]:
        configurations[r["method"]][int(r["seed"])] = float(r["mean_macro_F1_percent"])
    sensitivity = []
    for name, scores in configurations.items():
        diffs = [scores[i] - prim["In-house", i][1] for i in SEEDS]
        sensitivity.append(dict(setting=name, difference=diffs, **paired(diffs)))
    adjust_holm(sensitivity)
    results["sensitivity_contrasts"] = sensitivity
    pairs=[]
    for n,m1,m0 in [(8,"Focal DS","Clark-style fusion"),(10,"Frozen SwinIR + BACRS","Bicubic + BACRS")]:
        vals={(r["dataset"],r["method"],int(r["seed"])):float(r["mean_macro_F1_percent"]) for r in s[n]}
        for d in DATASETS:
            v=paired([vals[d,m1,i]-vals[d,m0,i] for i in SEEDS])
            pairs.append(dict(table=n,dataset=d,contrast=m1+" minus "+m0,mean=v["mean"],sd=v["sd"],ci=v["ci"]))
    results["additional_pairs"]=pairs
    confusion = matrices(s[11])
    control_recall = []
    for method, condition in product(("Clark-style fusion", "Focal DS"), CONDITIONS):
        fitted = [confusion["In-house", method, seed, condition] for seed in SEEDS]
        for i, label in enumerate(CLASSES):
            correct = [int(m[i, i]) for m in fitted]
            support = [int(m[i].sum()) for m in fitted]
            control_recall.append(dict(method=method, condition=condition, true_class=label,
                n_seeds=len(fitted), cells_per_seed=support[0], correct_across_seeds=sum(correct),
                mean_recall_percent=mean(100*n/d for n,d in zip(correct, support))))
    results["inhouse_control_recall"] = control_recall
    results["pbc_cell_pairs"]=pbc_cell_outcomes(s[13])
    return results


def pbc_cell_outcomes(rows):
    truth=np.array([CLASSES.index(r["true_class"]) for r in rows])
    counts=np.array([int(r["n_cells"]) for r in rows])
    n=int(counts.sum())
    weights=np.random.default_rng(1208).multinomial(n,counts/n,size=10000)
    diffs=[]; points=[]; outcomes=[]
    for seed,cond in product((42,437),CONDITIONS):
        score={}; observed={}; pred={}
        for label in ("S","BACRS"):
            pred[label]=np.array([CLASSES.index(r[f"s{seed}_{cond}_{label}"]) for r in rows])
            hit=np.array([(truth==i)&(pred[label]==i) for i in range(5)],dtype=float)
            den=np.array([(truth==i).astype(float)+(pred[label]==i) for i in range(5)])
            score[label]=(200*(weights@hit.T)/(weights@den.T)).mean(axis=1)
            observed[label]=float(np.mean(200*(counts@hit.T)/(counts@den.T)))
        a=pred["S"]!=truth; b=pred["BACRS"]!=truth
        outcomes.append(dict(seed=seed,condition=cond,both_wrong=int(counts[a&b].sum()),
            corrected=int(counts[a&~b].sum()),new_errors=int(counts[~a&b].sum()),both_correct=int(counts[~a&~b].sum())))
        diffs.append(score["BACRS"]-score["S"]);points.append(observed["BACRS"]-observed["S"])
    lo,hi=np.quantile(np.mean(diffs,axis=0),[.025,.975])
    return dict(cells=n,outcomes=outcomes,mean_difference_pp=mean(points),cell_ci_pp=[float(lo),float(hi)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("."),help="Directory containing Supplementary_Table_S1.csv through S13.csv")
    parser.add_argument("--section",default="all",help="all, primary, components, interaction, control_differences, sensitivity_contrasts, pbc_cell_pairs, or another output group")
    args=parser.parse_args()
    data=study(args.data_dir)
    print(json.dumps(data if args.section=="all" else data[args.section],indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
