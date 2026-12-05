"""Diagnostic budget switching, not independent accuracy or live queue validation."""
import argparse,json,time,math
from pathlib import Path
from torchvision.datasets import CIFAR10
from .frozen_handlers import load_handlers
from .width_precision import ACTIONS
from .representation_policy import select

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads((a.validation/"summary.json").read_text())
    handlers=load_handlers(include_representations=True)
    train=CIFAR10("data",train=True)
    test=CIFAR10("data",train=False)
    prior=json.loads(Path("runs/compact-encoder/lock.json").read_text())
    profile={}
    for name in ACTIONS:
        times=[]
        for i in prior["calibration_indices"][:30]:
            start=time.perf_counter_ns();handlers[name](train[i][0])
            times.append((time.perf_counter_ns()-start)/1e6)
        times=sorted(times[6:])
        profile[name]=times[math.ceil(.95*len(times))-1]
    panel=json.loads((a.validation/"predictions.json").read_text())[:96]
    rows=[]
    for budget in (256,516,2048):
        for i,r in enumerate(panel):
            image,label=test[r["image_id"]]
            order=list(ACTIONS)+["adaptive"]
            order=order[i%5:]+order[:i%5]
            for mode in order:
                action=select(report,profile,budget,100.) if mode=="adaptive" else mode
                size=report["quality"][action]["payload_bytes"] if action else 0
                start=time.perf_counter_ns()
                pred=handlers[action](image) if action and size<=budget else None
                elapsed=(time.perf_counter_ns()-start)/1e6
                if pred is not None and pred!=r["predictions"][action]: raise ValueError("Parity mismatch")
                rows.append(dict(budget=budget,mode=mode,action=action,image_id=r["image_id"],correct=pred==label,completed=pred is not None,payload_bytes=size if pred is not None else 0,elapsed_ms=elapsed,deadline_met=pred is not None and elapsed<=100))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"rows.json").write_text(json.dumps(rows,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps({"profile_p95_ms":profile,"sessions":[dict(budget=b,mode=m,requests=len(s),completed=sum(r["completed"] for r in s),correct=sum(r["correct"] for r in s),deadline_met=sum(r["deadline_met"] for r in s),payload_bytes=sum(r["payload_bytes"] for r in s)) for b in (256,516,2048) for m in (*ACTIONS,"adaptive") for s in [[r for r in rows if r["budget"]==b and r["mode"]==m]]],"promotion_authorized":False},indent=2))
if __name__=="__main__":main()
