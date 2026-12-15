"""Extended post-training analysis."""
import argparse, csv, json, math, statistics
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACTS = ["relu", "sigmoid", "tanh", "gated_tanh", "gated_erf"]
LABEL = dict(zip(ACTS, ["ReLU", "Sigmoid", "Tanh", "Gated tanh", "Gated erf"]))
COL = dict(zip(ACTS, plt.get_cmap("tab10").colors))

def read(p):
    with p.open() as f: return list(csv.DictReader(f))

def save_csv(p, rows):
    if not rows: return
    with p.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def mean(v): return statistics.mean(v)
def sd(v): return statistics.stdev(v) if len(v)>1 else 0

def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / (name+"."+ext), dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/runs"))
    p.add_argument("--output", type=Path, default=Path("results/analysis"))
    p.add_argument("--accuracy-scale", type=float, default=None, help="Accuracy multiplier; default detects fractions or percentages")
    a=p.parse_args(); out=a.output; out.mkdir(parents=True,exist_ok=True)
    if a.accuracy_scale is None:
        observed=[]
        for f in a.root.glob("*/*/*/seed_*/summary.json"):
            c=json.loads((f.parent/"config.json").read_text()); summary=json.loads(f.read_text())
            if not c["debug"] and summary["completed_epochs"]==c["epochs"] and (f.parent/"test.json").exists():
                observed.append(float(json.loads((f.parent/"test.json").read_text())["test_accuracy"]))
        a.accuracy_scale=100 if observed and max(observed)<=1 else 1
    groups=defaultdict(list); runs=[]; original_runs=[]; histories=defaultdict(list); gradients=defaultdict(list)
    for sfile in sorted(a.root.glob("*/*/*/seed_*/summary.json")):
        r=sfile.parent; c=json.loads((r/"config.json").read_text()); s=json.loads(sfile.read_text())
        if c["debug"] or s["completed_epochs"] != c["epochs"]: continue
        t=json.loads((r/"test.json").read_text())
        if t["epoch"] != s["best_epoch"]: raise ValueError(f"Checkpoint mismatch: {r}")
        h=sorted(read(r/"history.csv"),key=lambda x:int(x["epoch"]))
        if len(h)!=c["epochs"]: raise ValueError(f"Incomplete history: {r}")
        key=(c["dataset"],c["architecture"],c["activation"])
        vals=[float(x["val_accuracy"])*a.accuracy_scale for x in h]
        times=[float(x["seconds"]) for x in h]; gpu=[float(x["gpu_compute_seconds"]) for x in h]
        if not all(math.isfinite(x) and x>=0 for x in times+gpu): raise ValueError(f"Invalid timing: {r}")
        idx=next(i for i,v in enumerate(vals) if v>=.95*max(vals))
        b=next(x for x in h if int(x["epoch"])==s["best_epoch"])
        row=dict(dataset=key[0],architecture=key[1],activation=key[2],seed=c["seed"],test_accuracy=float(t["test_accuracy"])*a.accuracy_scale,gpu_minutes=sum(gpu)/60,epoch_minutes=sum(times)/60,best_epoch=s["best_epoch"],epoch95=int(h[idx]["epoch"]),minutes95=sum(times[:idx+1])/60,mean_val_accuracy=mean(vals),generalization_gap=float(b["generalization_gap"])*a.accuracy_scale)
        original_runs.append(dict(dataset=key[0], architecture=key[1], activation=key[2], seed=c["seed"], best_epoch=s["best_epoch"], val_accuracy=s["best_val_accuracy"], generalization_gap=float(b["generalization_gap"]), test_accuracy=t["test_accuracy"], test_loss=t.get("test_loss"), training_hours=s["training_seconds"]/3600))
        groups[key].append(row); runs.append(row); histories[key].append(h); gradients[key].append(read(r/"gradients.csv"))
    if not runs: raise ValueError("No runs")
    if max(r["test_accuracy"] for r in runs)<=1: raise ValueError("Accuracy appears fractional; rerun with --accuracy-scale 100")
    if any(not 0<=r["test_accuracy"]<=100 for r in runs): raise ValueError("Invalid accuracy scale")
    # Preserve original CSV outputs and their recorded accuracy units.
    save_csv(out/"per_run.csv", original_runs)
    original_groups=defaultdict(list)
    for r in original_runs:
        original_groups[r["dataset"],r["architecture"],r["activation"]].append(r)
    original_summary=[]
    for k,rs in sorted(original_groups.items()):
        z=dict(dataset=k[0],architecture=k[1],activation=k[2],n_runs=len(rs),n_tested=len(rs),seeds=";".join(str(r["seed"]) for r in rs))
        for m in ("val_accuracy","test_accuracy","test_loss","generalization_gap","best_epoch","training_hours"):
            v=[r[m] for r in rs if r[m] is not None]
            z[m+"_mean"]=mean(v) if v else None
            z[m+"_sd"]=statistics.stdev(v) if len(v)>1 else None
        original_summary.append(z)
    save_csv(out/"summary.csv",original_summary)
    metrics=list(runs[0])[4:]; summary=[]; lookup={}
    for k,rs in sorted(groups.items()):
        if len({r["seed"] for r in rs})!=len(rs): raise ValueError(f"Duplicate seeds: {k}")
        z=dict(dataset=k[0],architecture=k[1],activation=k[2],n=len(rs))
        for m in metrics:
            v=[r[m] for r in rs]; z[m+"_mean"]=mean(v); z[m+"_sd"]=sd(v)
        summary.append(z); lookup[k]=z
    save_csv(out/"extended_per_run.csv",runs); save_csv(out/"extended_summary.csv",summary)
    configs=sorted({k[:2] for k in groups}); datasets=sorted({k[0] for k in groups})
    for k,z in lookup.items():
        base=lookup[k[:2]+("relu",)]["gpu_minutes_mean"]
        z["gpu_overhead_pct"]=100*(z["gpu_minutes_mean"]/base-1)
    save_csv(out/"computational_efficiency.csv",summary)
    save_csv(out/"convergence.csv",[{k:v for k,v in z.items() if k in ("dataset","architecture","activation","n") or k.startswith(("epoch95","minutes95","best_epoch","mean_val_accuracy"))} for z in summary])
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    def panels(): return plt.subplots(1,len(configs),figsize=(3.1*len(configs),3.2),squeeze=False)
    def bars(metric,name,ylabel,acts=ACTS):
        fig,axs=panels()
        for ax,k in zip(axs.flat,configs):
            aa=[x for x in acts if k+(x,) in lookup]; zz=[lookup[k+(x,)] for x in aa]
            ax.bar(range(len(aa)),[z[metric+"_mean"] for z in zz],yerr=[z[metric+"_sd"] for z in zz],color=[COL[x] for x in aa],capsize=3)
            ax.set_xticks(range(len(aa)),[LABEL[x] for x in aa],rotation=45,ha="right"); ax.set_title(" / ".join(k)); ax.set_ylabel(ylabel); ax.grid(axis="y",alpha=.2)
        save(fig,out,name)
    for m,n,l in [("test_accuracy","test_accuracy","Test accuracy (%)"),("gpu_minutes","gpu_compute_time","CUDA-event time (min)"),("epoch_minutes","training_time","Total epoch duration (min)"),("epoch95","convergence_speed","Epoch to 95% of own peak"),("minutes95","convergence_time","Minutes to 95% of own peak"),("generalization_gap","generalization_gap","Accuracy gap (pp)")]: bars(m,n,l)
    bars("test_accuracy","ablation_study","Test accuracy (%)",["sigmoid","tanh","gated_tanh","gated_erf"])
    fig,axs=panels()
    for ax,k in zip(axs.flat,configs):
        for act in ACTS:
            if k+(act,) not in lookup: continue
            z=lookup[k+(act,)]; ax.errorbar(z["gpu_minutes_mean"],z["test_accuracy_mean"],xerr=z["gpu_minutes_sd"],yerr=z["test_accuracy_sd"],fmt="o",color=COL[act],label=LABEL[act],capsize=2)
        ax.set(title=" / ".join(k),xlabel="CUDA-event time (min)",ylabel="Test accuracy (%)"); ax.grid(alpha=.2)
    axs.flat[0].legend(fontsize=7); save(fig,out,"accuracy_efficiency")
    fig,axs=plt.subplots(1,len(datasets),figsize=(4*len(datasets),3.4),squeeze=False); depth=[]
    for ax,ds in zip(axs.flat,datasets):
        for act in ACTS:
            kk=sorted([k for k in lookup if k[0]==ds and k[2]==act],key=lambda k:int(k[1].replace("resnet","")))
            x=[int(k[1].replace("resnet","")) for k in kk]; y=[lookup[k]["test_accuracy_mean"] for k in kk]
            ax.errorbar(x,y,yerr=[lookup[k]["test_accuracy_sd"] for k in kk],marker="o",color=COL[act],label=LABEL[act],capsize=3)
            if len(x)==2: depth.append(dict(dataset=ds,activation=act,from_depth=x[0],to_depth=x[1],accuracy_change_pp=y[1]-y[0]))
        ax.set(title=ds,xlabel="Network depth",ylabel="Test accuracy (%)"); ax.set_xticks(sorted({int(k[1].replace("resnet","")) for k in lookup if k[0]==ds})); ax.grid(alpha=.2)
    axs.flat[0].legend(fontsize=7); save(fig,out,"depth_sensitivity"); save_csv(out/"depth_sensitivity.csv",depth)
    paired=[]; ablation=[]
    for k in configs:
        for left,right in [("gated_tanh","gated_erf"),("gated_tanh","tanh"),("gated_tanh","sigmoid"),("gated_erf","sigmoid")]:
            l={r["seed"]:r for r in groups[k+(left,)]}; rr={r["seed"]:r for r in groups[k+(right,)]}; seeds=sorted(l.keys() & rr.keys())
            if not seeds: continue
            d=[l[i]["test_accuracy"]-rr[i]["test_accuracy"] for i in seeds]; g=[l[i]["gpu_minutes"]-rr[i]["gpu_minutes"] for i in seeds]
            z=dict(dataset=k[0],architecture=k[1],left=left,right=right,n_pairs=len(seeds),seeds=";".join(map(str,seeds)),accuracy_difference_pp_mean=mean(d),accuracy_difference_pp_sd=sd(d),gpu_difference_min_mean=mean(g),gpu_difference_min_sd=sd(g))
            (paired if right=="gated_erf" else ablation).append(z)
    save_csv(out/"paired_comparison.csv",paired); save_csv(out/"ablation.csv",ablation)
    # Original six-panel learning curves, with consistent colors and PDF export.
    for k in configs:
        fig,axs=plt.subplots(2,3,figsize=(12,7))
        for ax,m in zip(axs.flat,("train_loss","val_loss","train_accuracy","val_accuracy","clean_train_accuracy","generalization_gap")):
            scale=a.accuracy_scale if "accuracy" in m or m=="generalization_gap" else 1
            for act in ACTS:
                by=defaultdict(list)
                for h in histories.get(k+(act,),[]):
                    for r in h: by[int(r["epoch"])].append(float(r[m])*scale)
                x=sorted(by); y=[mean(by[e]) for e in x]; d=[sd(by[e]) for e in x]
                if not x: continue
                ax.plot(x,y,color=COL[act],label=LABEL[act])
                ax.fill_between(x,[v-w for v,w in zip(y,d)],[v+w for v,w in zip(y,d)],color=COL[act],alpha=.12)
            ax.set(xlabel="Epoch",ylabel=m.replace("_"," ")); ax.grid(alpha=.2)
        axs[0,0].legend(fontsize=7); fig.suptitle(" / ".join(k)+": mean ± sample SD")
        save(fig,out,"_".join(k)+"_curves")
    # Gradient profiles: aggregate repeated observations within each run first.
    for k in configs:
        keys=[k+(act,) for act in ACTS if k+(act,) in gradients]; allg=[g for key in keys for g in gradients[key]]
        common=set.intersection(*(set(int(r["epoch"]) for r in g) for g in allg)) if allg else set()
        if not common: continue
        ep=sorted(common); chosen=sorted({ep[0],ep[len(ep)//2],ep[-1]})
        fig,axs=plt.subplots(len(chosen),2,figsize=(8,2.7*len(chosen)),squeeze=False)
        for i,e in enumerate(chosen):
            for j,m in enumerate(("frobenius","normalized")):
                ax=axs[i,j]
                for key in keys:
                    by=defaultdict(list)
                    for g in gradients[key]:
                        local=defaultdict(list)
                        for r in g:
                            if int(r["epoch"])==e: local[int(r["layer_index"])].append(float(r[m]))
                        for layer,v in local.items(): by[layer].append(mean(v))
                    x=sorted(by); y=[mean(by[l]) for l in x]; d=[sd(by[l]) for l in x]; act=key[2]
                    ax.plot(x,[max(v,1e-30) for v in y],color=COL[act],label=LABEL[act]); ax.fill_between(x,[max(v-w,1e-30) for v,w in zip(y,d)],[max(v+w,1e-30) for v,w in zip(y,d)],color=COL[act],alpha=.12)
                ax.set(yscale="log",xlabel="Conv/linear layer index",ylabel=m,title=f"Epoch {e}")
        axs[0,0].legend(fontsize=7); save(fig,out,"_".join(k)+"_gradients")
        fig,axs=plt.subplots(1,2,figsize=(8,3),squeeze=False)
        for j,m in enumerate(("frobenius","normalized")):
            ax=axs[0,j]
            for key in keys:
                by=defaultdict(list)
                for g in gradients[key]:
                    local=defaultdict(lambda:defaultdict(list))
                    for r in g: local[int(r["epoch"])][int(r["layer_index"])].append(float(r[m]))
                    for e,layers in local.items():
                        if e in common: by[e].append(mean([mean(v) for v in layers.values()]))
                x=sorted(by); y=[mean(by[e]) for e in x]; d=[sd(by[e]) for e in x]; act=key[2]
                ax.plot(x,[max(v,1e-30) for v in y],color=COL[act],label=LABEL[act]); ax.fill_between(x,[max(v-w,1e-30) for v,w in zip(y,d)],[max(v+w,1e-30) for v,w in zip(y,d)],color=COL[act],alpha=.12)
            ax.set(yscale="log",xlabel="Epoch",ylabel="Mean across layers: "+m)
        axs[0,0].legend(fontsize=7); save(fig,out,"_".join(k)+"_gradient_evolution")
    x=[-6+i*.02 for i in range(601)]; sig=[1/(1+math.exp(-v)) for v in x]; th=[math.tanh(v) for v in x]; er=[math.erf(v) for v in x]
    funcs=[ [max(0,v) for v in x],sig,th,[s*t for s,t in zip(sig,th)],[s*t for s,t in zip(sig,er)]]
    deriv=[[float(v>0) if v!=0 else float("nan") for v in x],[s*(1-s) for s in sig],[1-t*t for t in th],[s*(1-s)*t+s*(1-t*t) for s,t in zip(sig,th)],[s*(1-s)*t+s*2/math.sqrt(math.pi)*math.exp(-v*v) for s,t,v in zip(sig,er,x)]]
    for name,ys in [("activation_functions",funcs),("activation_derivatives",deriv)]:
        fig,ax=plt.subplots(figsize=(5,3.2))
        for act,y in zip(ACTS,ys): ax.plot(x,y,label=LABEL[act],color=COL[act])
        ax.set(xlabel="x",ylabel="f(x)" if name.endswith("functions") else "f'(x)"); ax.axhline(0,color="gray",lw=.5); ax.grid(alpha=.2); ax.legend(fontsize=7); save(fig,out,name)
    print(f"Extended analysis: {len(runs)} runs, {len(groups)} configurations. Output: {out}")
    if len(runs)!=60 or len(groups)!=20 or any(len(v)!=3 for v in groups.values()): print("WARNING: expected 60 runs, 20 configurations and 3 seeds each")

if __name__=="__main__": main()
