"""Diagnostic benchmark on previously exposed images; never a promotion gate."""
import argparse,json,statistics,time,resource
from pathlib import Path
from .frozen_handlers import load_handlers
from .resource_controller import Candidate
from .controller_runtime import execute
from .resource_telemetry import capture,observation

def p95(values):
    return sorted(values)[max(0, __import__("math").ceil(.95*len(values))-1)]

def main():
    from torchvision.datasets import CIFAR10
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    handlers=load_handlers()
    test=CIFAR10("data",train=False)
    train=CIFAR10("data",train=True)
    prior=json.loads(Path("runs/compact-encoder/lock.json").read_text())
    historical=json.loads(Path("runs/compact-low-load/predictions.json").read_text())
    ids=[r["image_id"] for r in historical[:48]]
    if len(set(ids))!=48: raise ValueError("Expected 48 unique diagnostic IDs")
    profile={}
    for name,handler in handlers.items():
        images=[train[i][0] for i in prior["calibration_indices"][:24]]
        for img in images[:6]: handler(img)
        times=[]
        for img in images:
            start=time.perf_counter_ns();handler(img)
            times.append((time.perf_counter_ns()-start)/1e6)
        profile[name]=p95(times)
    # Linux ru_maxrss is KiB; shared resident model footprint, not per-model memory.
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    candidates=[Candidate(n,ms,peak*1.048576,0 if n=="resnet18" else -5.09 if n=="compact" else -100) for n,ms in profile.items()]
    rows=[]
    for i,r in enumerate(historical[:48]):
        image,label=test[r["image_id"]]
        if label!=r["label"]: raise ValueError("Historical label mismatch")
        fixed={}
        for name,handler in handlers.items():
            start=time.perf_counter_ns();pred=handler(image)
            fixed[name]={"prediction":pred,"elapsed_ms":(time.perf_counter_ns()-start)/1e6}
            if pred!=r["predictions"][name]: raise ValueError("Frozen prediction parity failure: "+name)
        # Sequential diagnostic: no simulated queue depth is presented as real load.
        for deadline in (20.,100.,250.):
            pred,trace=execute(observation(capture(),0,deadline),candidates,handlers,image,experimental=True)
            rows.append({"image_id":r["image_id"],"label":label,"deadline_ms":deadline,"prediction":pred,"trace":trace,"fixed":fixed})
    summaries={}
    for deadline in (20.,100.,250.):
        subset=[r for r in rows if r["deadline_ms"]==deadline]
        completed=[r for r in subset if r["trace"]["executed"]]
        summaries[str(deadline)]={"requests":len(subset),"completed":len(completed),"correct_all_requests":sum(r["prediction"]==r["label"] for r in subset),"deadline_met":sum(r["trace"]["deadline_met"] is True for r in subset),"actions":{n:sum(r["trace"]["decision"]["action"]==n for r in completed) for n in handlers}}
    report={"profile_p95_ms":profile,"shared_peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"parity_passed":True,"summaries":summaries,"promotion_authorized":False,"limitations":["Sequential diagnostic on historical images; no independent accuracy or live queue claim.","Shared process peak RSS, not per-model memory.","Unvalidated alternatives excluded; grid quality bound is conservative sentinel."]}
    (a.output/"rows.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__": main()
