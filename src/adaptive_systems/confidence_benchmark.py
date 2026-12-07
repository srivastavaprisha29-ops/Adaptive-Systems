"""Exploratory training-fit thresholds; historical evaluation is not independent."""
import argparse,json,math,time
from pathlib import Path
from torchvision.datasets import CIFAR10
from .frozen_handlers import load_handlers
from .width_precision import ACTIONS
from .confidence_policy import cascade

def fit(samples):
    # Choose lowest observed margin with >=90% empirical precision and >=20 accepts.
    for t in sorted({0.,*(m for m,c in samples)}):
        accepted=[c for m,c in samples if m>=t]
        if len(accepted)>=20 and sum(accepted)/len(accepted)>=.9:
            return t
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads((a.validation/"summary.json").read_text())
    if report["parity_passed"] is not True: raise ValueError("Parity required")
    _,encode,classify=load_handlers(shared_features=True)
    train=CIFAR10("data",train=True)
    test=CIFAR10("data",train=False)
    lock=json.loads(Path("runs/live-pca/calibration.json").read_text())
    ids=lock["calibration_indices"][:256]
    if len(set(ids))<20: raise ValueError("Insufficient calibration samples")
    samples={n:[] for n in ACTIONS}
    timings={n:[] for n in ACTIONS}
    for i in ids:
        image,label=train[i]
        z=encode(image)
        for n in ACTIONS:
            start=time.perf_counter_ns()
            r=classify(z,n)
            timings[n].append((time.perf_counter_ns()-start)/1e6)
            samples[n].append((r.margin,r.prediction==label))
    thresholds={n:fit(samples[n]) for n in ACTIONS}
    profiles={n:sorted(timings[n])[math.ceil(.95*len(ids))-1] for n in ACTIONS}
    quality=report["quality"]
    actions=sorted((n for n in ACTIONS if thresholds[n] is not None),key=lambda n:(quality[n]["payload_bytes"],n))
    panel=json.loads((a.validation/"predictions.json").read_text())[:96]
    rows=[]
    for budget in (516,2048,4096):
        for i,r in enumerate(panel):
            image,label=test[r["image_id"]]
            modes=list(ACTIONS)+["cascade"]
            for mode in modes[i%5:]+modes[:i%5]:
                start=time.perf_counter_ns()
                z=encode(image)
                remaining=max(0,100-(time.perf_counter_ns()-start)/1e6)
                if mode=="cascade":
                    result=cascade(z,classify,actions,quality,profiles,thresholds,budget,remaining)
                else:
                    result={"prediction":None,"payload_bytes":0,"attempts":[]}
                    if quality[mode]["payload_bytes"]<=budget:
                        v=classify(z,mode)
                        if v.prediction!=r["predictions"][mode]: raise ValueError("Parity failure")
                        result.update(prediction=v.prediction,payload_bytes=v.payload_bytes+v.scale_bytes)
                elapsed=(time.perf_counter_ns()-start)/1e6
                rows.append({**result,"cascade_elapsed_ms":result.get("elapsed_ms"),"budget":budget,"mode":mode,"image_id":r["image_id"],"label":label,"elapsed_ms":elapsed,"deadline_met":result["prediction"] is not None and elapsed<=100})
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"rows.json").write_text(json.dumps(rows,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps({"thresholds":thresholds,"calibration_ids":ids,"profiles_ms":profiles,"actions":actions,"sessions":[dict(budget=b,mode=m,requests=len(s),completed=sum(r["prediction"] is not None for r in s),correct=sum(r["prediction"]==r["label"] for r in s),deadline_met=sum(r["deadline_met"] for r in s),payload_bytes=sum(r["payload_bytes"] for r in s)) for b in (516,2048,4096) for m in (*ACTIONS,"cascade") for s in [[r for r in rows if r["budget"]==b and r["mode"]==m]]],"promotion_authorized":False,"limitations":["Training calibration may overlap model fitting; empirical thresholds not calibrated probabilities.","Historical evaluation only; no independent cascade quality gate.","Payload accounting is not process memory."]},indent=2,allow_nan=False))
if __name__=="__main__":main()
