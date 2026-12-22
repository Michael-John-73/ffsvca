"""We recounted the matched decisions from the stored scores using the standard library."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import hashlib, math, json, sys

def expect(ok, why):
    if not ok:
        raise ValueError(why)

def records(f):
    with f.open(encoding="utf8",newline="") as stream:
        yield from csv.DictReader(stream)

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def recount(scores, results):
    plan={}
    for row in records(scores/'plan.csv'):
        key=int(row["seed"]),int(row["prompt_id"])
        expect(key not in plan and row["split"] in ("cal","test"),"Plan")
        plan[key]=row["split"]
    expect(len(plan)==5000 and all(plan[s,i]==plan[0,i] for s in range(5) for i in range(1000)),
           "Prompt split across seeds")
    expect(sum(plan[0,i]=='test' for i in range(1000))==500,"Test partition size")
    methods={"ROBIN": "main.csv","Tree-Ring": "tree.csv",
             "DWT-DCT-SVD":"matched/dwt.csv","WAM-MIT":"matched/wam.csv"}
    by_seed, means, thresholds={}, {}, {}
    for path, book, keys in [('by_seed',by_seed,['detector','alpha','attack_id','metric','seed']),
                            ('means',means,['detector','alpha','attack_id','metric']),
                            ('thresholds',thresholds,['detector','alpha','seed'])]:
        for r in records(results/(path+'.csv')):
            key=tuple(r[k] for k in keys)
            expect(key not in book,"Duplicate output row")
            book[key]=r
    expect((len(by_seed),len(means),len(thresholds))==(1224,408,36),"Output shape")
    totals=Counter()
    attacks=None
    for name, source in methods.items():
        cells=defaultdict(dict)
        for r in records(scores/source):
            s,i,y,a=int(r["seed"]),int(r["prompt_id"]),int(r["label"]),r["attack_id"]
            z=float(r["score_z"])
            expect((s,i) in plan and (name=="ROBIN" or s<=2) and y in (0,1) and math.isfinite(z),"Unexpected row")
            if s>2:
                continue
            cell=cells[s,a,y]
            expect(i not in cell,"Duplicate measurement")
            cell[i]=z
        aset={a for s,a,y in cells}
        if attacks is None: attacks=aset
        expect(aset==attacks and len(aset)==17 and len(cells)==102 and
               all(len(c)==1000 for c in cells.values()),"Condition grid")
        for s in range(3):
            neg=sorted(z for i,z in cells[s,'none',0].items() if plan[s,i]=='cal')
            expect(len(neg)==500,"Calibration set")
            for alpha,idx in [('0.05',476),('0.01',496),('0.1',451)]:
                tau=neg[idx-1]
                rule=thresholds.pop((name,alpha,str(s)))
                expect(float(rule["tau"])==tau and int(rule["rank"])==idx,"Calibration rank")
                for a in aset:
                    for y,metric in enumerate(('fpr','tpr')):
                        key=name,alpha,a,metric
                        row=by_seed.pop((*key,str(s)))
                        z,original=cells[s,a,y],cells[s,'none',y]
                        decisions=[(z[i]>tau,original[i]>tau) for i in z if plan[s,i]=="test"]
                        n=len(decisions)
                        k=sum(x for x,_ in decisions)
                        k0=sum(x for _,x in decisions)
                        gains=sum(x and not u for x,u in decisions)
                        losses=sum(u and not x for x,u in decisions)
                        expect(n==500 and [k,k0,gains,losses,n]==
                            [int(row[f]) for f in ("k","none_k","gain","loss","n")] and
                            float(row['rate'])==k/n and float(row['delta_none'])==(k-k0)/n,
                            "Mismatch "+repr(key))
                        totals[key]+=k
    for key,k in totals.items():
        row=means.pop(key)
        expect(k==int(row["k"]) and int(row["n"])==1500 and float(row["rate"])==k/1500,"Mean rate")
    expect(not by_seed and not means and not thresholds,"Unused outputs")
    print("Verified 36 cutoffs, 1,224 per-seed rows, 408 mean rates and all paired counts.")

if __name__=="__main__":
    base=Path(__file__).resolve().parent
    for line in (base/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        sha,name=line.split("  ",1)
        f=(base/name).resolve()
        expect(f.is_relative_to(base) and f.is_file() and digest(f)==sha,"Checksum mismatch "+name)
    recount(base/'scores',base/'matched')
