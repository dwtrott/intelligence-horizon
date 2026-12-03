"""Render the published figures from checked-in data and report tables only."""
from pathlib import Path
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, GOLD, GREEN, INK = "#175a98", "#ae5016", "#007d70", "#192b3b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
 "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
 "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
 "axes.spines.bottom": False, "grid.color": "#dce4eb", "axes.axisbelow": True,
 "svg.fonttype": "none", "svg.hashsalt": "intelligence-horizon-2026-12-03"})

def read(name):
    return json.loads((ROOT / name).read_text())

def table(name, col, wanted):
    found = {}
    for line in (ROOT / name).read_text().splitlines():
        if line.startswith("|"):
            v = [x.strip() for x in line.strip("|").split("|")]
            if v[0] in wanted and v[0] not in found:
                found[v[0]] = float(v[col])
    assert set(found) == set(wanted), (name, found, wanted)
    return [found[k] for k in wanted]

def header(fig, title, subtitle):
    fig.suptitle(title, x=.055, y=.97, ha="left", weight="bold", fontsize=17)
    fig.text(.055, .91, subtitle, fontsize=9.5, va="top")

def save(fig, name):
    fig.savefig(OUT / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)

def titled(ax, title):
    ax.set_title(title, loc="left", weight="bold", pad=8)
    ax.tick_params(length=0, pad=5)

OUT.mkdir(exist_ok=True)
arms = read("results/llama_format_trajectory.json")["arms"]
ident = read("results/llama_format_identification.json")["arms"]
names = [("inverted", "Inverted-label run"), ("wronglabel", "Wrong-label run")]

fig, axx = plt.subplots(1, 2, sharey=True, figsize=(9.7, 4.4))
fig.subplots_adjust(left=.095, right=.97, bottom=.24, top=.74, wspace=.14)
header(fig, "Answer format changes what MATH-500 measures",
       "Llama 3.2 1B · 500 questions at each of 13 checkpoints per run")
for ax, (key, label) in zip(axx, names):
    ck = arms[key]["checkpoints"]
    assert [r["step"] for r in ck] == list(range(0,301,25))
    x = [r["step"] for r in ck]
    low, high = np.array([r["bounds"] for r in ck]).T
    ax.fill_between(x, low, high, color=BLUE, alpha=.14, label="Format-neutral bounds")
    for k, lab, c, sym, ls in [("y","Strict accuracy",BLUE,"o","-"), ("c","Marker coverage",GOLD,"s","--"), ("q","Accuracy among marked",GREEN,"^",":")]:
        ax.plot(x, [r[k] for r in ck], label=lab, color=c, marker=sym, ls=ls, ms=4, lw=1.8)
    titled(ax,label); ax.grid(axis="y"); ax.set(ylim=(0,1),xticks=range(0,301,50),xlabel="Training step")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
axx[0].set_ylabel("Share of responses")
fig.legend(*axx[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.085),ncols=4,frameon=False,fontsize=9)
fig.text(.055,.047,"The shaded range leaves unboxed correctness unknown and takes publisher grades for marked answers as valid.",fontsize=8.8)
save(fig,"01-llama-format")

fig, axx = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(9.7, 6.1))
fig.subplots_adjust(left=.12, right=.97, bottom=.18, top=.81, wspace=.14, hspace=.45)
header(fig,"No derivative sign is identified in the Llama audit",
       "Each dot is a strict-score derivative; bars are identification ranges, not confidence intervals.")
for j,(key,label) in enumerate(names):
    ck=ident[key]["windows"]; assert len(ck)==9
    for i,(kind,unit) in enumerate([("v","Velocity (pp / 25 steps)"),("a","Acceleration (pp / (25 steps)²)")]):
        ax=axx[i,j]; x=[r["step"] for r in ck]
        lo,hi = np.array([r[kind]["bounds"] for r in ck]).T*100
        y=np.array([r[kind]["strict"] for r in ck])*100
        assert np.all((lo <= 0) & (hi >= 0) & (lo <= y) & (y <= hi))
        ax.axhline(0,color=INK,lw=1,ls="--"); ax.vlines(x,lo,hi,color=BLUE,alpha=.55,lw=2)
        ax.scatter(x,y,s=20,color=BLUE,zorder=3); ax.grid(axis="y")
        titled(ax,label if i==0 else ("Acceleration" if j==0 else "Acceleration"))
        if j==0: ax.set_ylabel(unit)
        if i==1: ax.set(xlabel="Training step",xticks=range(100,301,50))
fig.text(.055,.051,"Five trailing checkpoints per estimate. Dates in evaluation prompts changed late in each run; no causal inference.",fontsize=8.8)
save(fig,"02-llama-derivatives")

fig, axs=plt.subplots(1,2,figsize=(9.7,3.7),sharey=True)
fig.subplots_adjust(left=.15,right=.97,top=.72,bottom=.25,wspace=.24)
header(fig,"How much of the strict-score rise tracks answer format?",
       "Endpoint decomposition (step 0 to 300), alongside the range for the format-neutral change.")
for ax,(key,label) in zip(axs,names):
    v=arms[key]["endpoint"]; width=v["coverage"]*100; other=v["conditional"]*100
    lo,hi=np.array(v["change_bounds"])*100
    ax.barh([1],[width],color=GOLD,height=.34,label="Marker coverage term")
    ax.barh([1],[other],left=[width],color=GREEN,height=.34,label="Conditional term")
    ax.hlines(0,lo,hi,lw=3,color=BLUE);ax.scatter([lo,hi],[0,0],color=BLUE,s=15)
    ax.axvline(0,color=INK,ls="--",lw=1);ax.set(xlim=(-47,52),yticks=[0,1],yticklabels=["Format-neutral","Strict score"],xlabel="Change (percentage points)")
    ax.text(width+other+2,1,f"+{width+other:.1f}",va="center",fontsize=9)
    if key=="inverted":ax.text(width/2,1,f"{width:.2f}",ha="center",va="center",color="white",fontsize=8)
    ax.grid(axis="x");titled(ax,label)
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.063),ncols=2,frameon=False)
save(fig,"03-llama-score-decomposition")

py=read("results/ci_full_panel.json")["scores"]
ol=read("results/ci_olmo_proxy_backtest.json")["overall"]
sm=read("results/smol_attention_verified.json")["test"]
def series(src,col,keys):return table(src,col,keys)
fo=[
 ("Pythia · ARC-Challenge",["Persistence","Loss + compute","Add precursors"],[py[x+"_logloss"] for x in ["persistence","B","C"]]),
 ("Open-Sci · college math",["History mean","Loss proxy","Velocity","Curvature"],series("results/open_sci_v02_math_forecast_notes.md",3,["Five-checkpoint history mean","Loss proxy","Velocity","Curvature"])),
 ("OLMo · proxy forecast",["Persistence","Static","Velocity","Curvature"],[ol[k]["log_loss"] for k in ["persistence","E_static","F_velocity","G_curvature"]]),
 ("Reinforce-Ada · raw scores",["Step","Static","Velocity","Derivative energy"],series("results/ada_raw_heldout_verified.md",1,["step","static","velocity","energy_acceleration"])),
 ("DAPO · cross-task AIME",["Persistence","Target only","Velocity","Curvature"],series("results/dapo_math_forecast_notes.md",1,["Persistence","Target only","Velocity","Curvature"])),
 ("Smol · attention transfer",["Persistence","Static","Velocity","Acceleration"],[sm[k]["log_loss"] for k in ["persistence","static_precursor","velocity","acceleration"]]),
 ("ZGCM · held-out checkpoint",["Persistence","Static","Velocity","Curvature"],series("results/zgcm_verified_replication.md",1,["persistence","level static","level velocity","level curvature"])),
 ("CrystalCoder · frozen pilot",["Persistence","Static","Velocity","Acceleration"],series("reports/crystal_rounded_pilot_findings.md",1,["Persistence","Static precursor","Velocity","Acceleration"])),
 ("PreMem · exploratory transfer",["Persistence","Static","Velocity","Acceleration"],series("reports/premem_three_point_findings.md",1,["persistence","static train-score proxy","velocity","acceleration"])),
]
fig,axs=plt.subplots(3,3,figsize=(13.1,8.5))
fig.subplots_adjust(left=.135,right=.94,top=.83,bottom=.10,wspace=.84,hspace=.72)
header(fig,"Forecast gains depend on the model and benchmark",
       "Selected archived models · difference from the first row in each panel · lower log loss is better")
for ax,(title,labels,v) in zip(axs.flat,fo):
    y=np.arange(len(v)); d=(np.array(v)-v[0])*1e3
    ax.axvline(0,color=INK,lw=1);ax.hlines(y,0,d,color="#9eb5c7",lw=2)
    ax.scatter(d,y,color=[BLUE if x<=0 else GOLD for x in d],s=30,zorder=3)
    margin=max(np.ptp(d)*.13,1e-4)
    ax.set(xlim=(min(d)-margin,max(d)+margin),yticks=y,yticklabels=labels)
    ax.invert_yaxis();ax.grid(axis="x");ax.xaxis.set_major_locator(MaxNLocator(4));titled(ax,title)
fig.supxlabel("Change in log loss × 1,000 (panel-specific scale)",y=.027,fontsize=10)
save(fig,"04-forecast-benchmarks")

kd=read("results/ci_k2v2_stage_feasibility.json")
fig,ax=plt.subplots(figsize=(8.7,4.1))
fig.subplots_adjust(left=.105,right=.97,top=.75,bottom=.25)
header(fig,"K2-V2’s published benchmark scores dip at mid-4","Published stage scores; this is one retrospective trajectory, not a forecast.")
for name,c,ls,m in [("MATH",BLUE,"-","o"),("AIME2025",GOLD,"--","s"),("GSM8K",GREEN,":","^")]:
    ax.plot(kd["stages"],kd["percent_scores"][name],c=c,ls=ls,marker=m,label=name,lw=2)
ax.set(ylim=(0,100),ylabel="Accuracy (%)");ax.grid(axis="y");ax.tick_params(length=0)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncols=3,frameon=False)
save(fig,"05-k2-stage-scores")

lines=(ROOT/"results/paired_noise_robustness_notes.md").read_text().splitlines()
q={}
for line in lines:
    if re.match(r"^\| (pooled|base-only) (velocity|acceleration) \|",line):
        label,nom,_,k,interval,witness=[s.strip() for s in line.strip("|").split("|")]
        parse=lambda v:[float(x) for x in v.strip("[]").split(",")]
        q.setdefault(label,[]).append((int(k),float(nom),parse(interval),parse(witness)))
assert len(q)==4 and all(len(v)==3 for v in q.values())
fig,axs=plt.subplots(2,2,figsize=(9.7,6.4),sharex=True)
fig.subplots_adjust(left=.12,right=.965,top=.79,bottom=.18,hspace=.44,wspace=.28)
header(fig,"The Qwen forecast edge is sensitive to scoring shifts",
       "Squares bound the entire perturbation set; short orange bars join two attainable scenarios.")
for ax,(label,rows) in zip(axs.flat,q.items()):
    k,nom,b,w=zip(*sorted(rows));b=np.array(b); w=np.array(w); k=np.array(k)
    ax.axhline(0,c=INK,lw=1,ls="--");ax.axhline(nom[0],c=BLUE,lw=1,ls=":")
    ax.vlines(k-.15,b[:,0],b[:,1],color=BLUE,lw=2);ax.scatter(np.tile(k-.15,(2,1)).T,b,marker="s",s=17,color=BLUE)
    ax.vlines(k+.18,w[:,0],w[:,1],color=GOLD,lw=3); ax.set(xticks=[1,5,10]);ax.grid(axis="y")
    titled(ax,label.capitalize())
fig.supxlabel("Maximum hypothetical score changes per 500-question checkpoint",y=.08,fontsize=10)
fig.supylabel("Log-loss improvement × 1,000,000",x=.032,fontsize=10)
save(fig,"06-qwen-scoring-sensitivity")

dd=read("results/ci_datadecide_emergence.json")["thresholds"]
one=read("results/one_shot_event_gate.json")["summary"]
fig,axs=plt.subplots(1,3,figsize=(10.5,4.0))
fig.subplots_adjust(left=.08,right=.985,top=.71,bottom=.23,wspace=.29)
header(fig,"Threshold forecasting needs examples of the target event",
       "Train/test trajectory counts, not the number of overlapping windows.")
counts=[]
for threshold in ["0.4","0.5"]:
    c=dd[threshold]["class_trajectory_counts"]
    counts.append(("DataDecide · "+str(round(100*float(threshold)))+"%", [[c[i][j] for i in ["train","test"]] for j in ["0","1"]]))
counts.append(("Qwen One-Shot · 25%",[[one[s][c] for s in ["train","test"]] for c in ["negative_runs","positive_runs"]]))
for ax,(title,(neg,pos)) in zip(axs,counts):
    x=np.arange(2)
    ax.bar(x-.18,neg,.34,color=BLUE,label="Without event")
    ax.bar(x+.18,pos,.34,color=GOLD,label="With event")
    ax.set(xticks=x,xticklabels=["Train","Test"]);ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
    for group in ax.containers:ax.bar_label(group,padding=2,fontsize=9)
    ax.grid(axis="y"); ax.set_ylim(0, max(neg+pos)*1.23);titled(ax,title)
axs[0].set_ylabel("Trajectories")
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.05),ncols=2,frameon=False)
save(fig,"07-sustained-event-support")

print("Rendered", len(list(OUT.glob("*.svg"))), "SVG figures from archived inputs.")
