"""Historical panel validation only; never authorizes production switching."""
import argparse,json,math
from pathlib import Path
from scipy.stats import beta
from .frozen_handlers import load_handlers
from .width_precision import ACTIONS

def lower_bound(candidate, reference, labels, alpha):
    n=len(labels)
    if not n or len(candidate)!=n or len(reference)!=n: raise ValueError("Panel mismatch")
    wins=sum(a==y and b!=y for a,b,y in zip(candidate,reference,labels))
    losses=sum(a!=y and b==y for a,b,y in zip(candidate,reference,labels))
    lo=0. if wins==0 else float(beta.ppf(alpha,wins,n-wins+1))
    hi=1. if losses==n else float(beta.ppf(1-alpha,losses+1,n-losses))
    return {"wins":wins,"losses":losses,"delta_pp":100*(wins-losses)/n,"lower_pp":100*(lo-hi)}

def main():
    from torchvision.datasets import CIFAR10
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    root=Path("runs/width-precision")
    lock=json.loads((root/"lock.json").read_text())
    historical=json.loads((root/"held-out-predictions.json").read_text())
    ids=[r["image_id"] for r in historical]
    if len(set(ids))!=len(ids) or set(ids)!=set(lock["held_out_indices"]): raise ValueError("Historical panel mismatch")
    handlers=load_handlers(include_representations=True)
    dataset=CIFAR10("data",train=False)
    rows=[]
    for r in historical:
        image,label=dataset[r["image_id"]]
        if label!=r["label"]: raise ValueError("Label mismatch")
        predictions={name:handlers[name](image) for name in ACTIONS}
        if predictions!=r["predictions"]: raise ValueError("Prediction parity failure")
        rows.append(dict(image_id=r["image_id"],label=label,predictions=predictions))
    labels=[r["label"] for r in rows]
    ref=[r["predictions"]["full_fp32"] for r in rows]
    alpha=.05/(2*(len(ACTIONS)-1))
    quality={}
    for name in ACTIONS:
        pred=[r["predictions"][name] for r in rows]
        bound={"delta_pp":0.,"lower_pp":0.} if name=="full_fp32" else lower_bound(pred,ref,labels,alpha)
        width=lock["selected_width"] if name.startswith("reduced") else 512
        quality[name]={**bound,"accuracy_pct":100*sum(x==y for x,y in zip(pred,labels))/len(labels),"payload_bytes":width+4 if "int8" in name else width*4,"historical_gate_passed":bound["lower_pp"]>=-1}
    (a.output/"predictions.json").write_text(json.dumps(rows,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps({"parity_passed":True,"panel_size":len(rows),"quality":quality,"promotion_authorized":False,"limitations":["Previously exposed panel; not independent confirmation.","Reference full FP32 only; no latency or energy gate.","Payload is theoretical storage, not process memory."]},indent=2,allow_nan=False))
if __name__=="__main__": main()
