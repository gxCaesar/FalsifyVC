"""Margin/threshold/aggregation sensitivity from bundled per-target scores (no retraining)."""
import json, statistics as st, sys
from math import comb
from pathlib import Path
if len(sys.argv) < 2:
    sys.exit("Usage: python3 rebuttal_followups/sensitivity.py <results_dir>")
S = Path(sys.argv[1])
DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
CELLS = [("GEARS","K562","full"),("GEARS","RPE1","full"),("STATE","K562","log"),
         ("STATE","RPE1","log"),("CPA","K562","log"),("CPA","RPE1","log")]

def upper(k,R,rho): return sum(comb(R,j)*rho**j*(1-rho)**(R-j) for j in range(k,R+1))
def lower(k,R,rho): return sum(comb(R,j)*rho**j*(1-rho)**(R-j) for j in range(0,k+1))
def verdict(k,R,rho=RHO,a=ALPHA):
    if upper(k,R,rho)<=a: return "supported"
    if lower(k,R,rho)<=a: return "refuted"
    return "inconclusive"
def trimmed(xs,p=0.1):
    xs=sorted(xs); n=len(xs); k=int(n*p); return st.mean(xs[k:n-k])

def load(model,scr,var):
    pt=json.loads((S / f"per_target_scores/{model}_{scr}_{var}.json").read_text())["per_environment"][scr]
    sel=json.loads((S / f"selections/{scr}_{var}.json").read_text())["selections"]
    return pt,sel

out={}
for model,scr,var in CELLS:
    pt,sel=load(model,scr,var)
    T=pt["primary_targets"]; cs=pt["comparator_scores"]; fam=list(cs)
    comps={"A1":{t:cs["pseudobulk_delta"][t] for t in T},
           "ridge":{t:cs[sel["strong_fixed"][t]][t] for t in T},
           "A2":{t:cs[sel["original_a2"][t]][t] for t in T},
           "A3":{t:max(cs[b][t] for b in fam) for t in T}}
    res={}
    for name,c in comps.items():
        per_run={}
        for s,ms in pt["model_scores"].items():
            ex=[ms[t]-c[t] for t in T]
            per_run[s]=dict(mean=st.mean(ex),median=st.median(ex),trim10=trimmed(ex))
        res[name]=per_run
    out[f"{model}_{scr}"]=dict(n=len(T),res=res)

print("== Reproduction check + margin profile (mean aggregation, primary arm) ==")
for cell,d in out.items():
    row=[]
    for name in ["A1","ridge","A2","A3"]:
        W=[v["mean"] for v in d["res"][name].values()]
        row.append(f"{name}: meanW={st.mean(W):+.4f} maxW={max(W):+.5f} K@δ={sum(w>DELTA for w in W)} K@0={sum(w>0 for w in W)}")
    print(cell, f"(n={d['n']})"); print("   "+"\n   ".join(row))

print("\n== Alternative target aggregations, K/10 clearing δ and verdict at ρ=0.75 ==")
for cell,d in out.items():
    for name in ["A1","ridge","A2","A3"]:
        parts=[]
        for agg in ["mean","median","trim10"]:
            W=[v[agg] for v in d["res"][name].values()]
            k=sum(w>DELTA for w in W)
            parts.append(f"{agg}: K={k:2d} {verdict(k,10)[:5]} (meanW {st.mean(W):+.4f}, max {max(W):+.4f})")
        print(f"{cell:12s} {name:5s} | "+" | ".join(parts))

print("\n== Environment aggregation for joint K562+RPE1 endpoint (seed-paired) ==")
for model in ["GEARS","STATE","CPA"]:
    for name in ["A1","ridge","A2","A3"]:
        a=out[f"{model}_K562"]["res"][name]; b=out[f"{model}_RPE1"]["res"][name]
        seeds=sorted(set(a)&set(b),key=int)
        vk=[a[s]["mean"] for s in seeds]; vr=[b[s]["mean"] for s in seeds]
        mins=[min(x,y) for x,y in zip(vk,vr)]; means=[(x+y)/2 for x,y in zip(vk,vr)]; maxs=[max(x,y) for x,y in zip(vk,vr)]
        ks=[sum(w>DELTA for w in z) for z in (mins,means,maxs)]
        print(f"{model:5s} {name:5s} K(min)={ks[0]:2d} {verdict(ks[0],10)[:5]} | K(mean)={ks[1]:2d} {verdict(ks[1],10)[:5]} | K(max)={ks[2]:2d} {verdict(ks[2],10)[:5]}")

print("\n== Reliability-threshold profile (individual α=0.0125) ==")
import numpy as np
for R in (10,12,30):
    rhos=np.round(np.arange(0.01,1.0,0.001),3)
    ref0=[r for r in rhos if lower(0,R,r)<=ALPHA]
    print(f"R={R}: K=0 refutes for all ρ ≥ {min(ref0):.3f}")
supp10=[r for r in np.round(np.arange(0.01,1.0,0.001),3) if upper(10,10,r)<=ALPHA]
print(f"R=10: K=10 supports iff ρ ≤ {max(supp10):.3f}")
for k in (6,):
    s=[r for r in np.round(np.arange(0.001,1.0,0.001),3) if upper(k,10,r)<=ALPHA]
    f=[r for r in np.round(np.arange(0.001,1.0,0.001),3) if lower(k,10,r)<=ALPHA]
    print(f"R=10: K={k} supports iff ρ ≤ {max(s):.3f}; refutes iff ρ ≥ {min(f):.3f}")
for R,K in ((30,30),(30,28)):
    s=[r for r in np.round(np.arange(0.001,1.0,0.001),3) if upper(K,R,r)<=ALPHA]
    print(f"R={R}: K={K} supports iff ρ ≤ {max(s):.3f}")
