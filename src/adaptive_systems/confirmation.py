"""External-panel evaluation. Dataset provenance requires independent review."""
import argparse, hashlib, json, subprocess, sys, resource, time, math
from pathlib import Path

MODES=("resnet18","grid_fixed","compact","group128_512","group128_256")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def worker(panel, mode):
    import numpy as np
    import torch
    from PIL import Image
    from .frozen_handlers import load_handlers
    from .width_precision import projected
    from .quantization_pilot import roundtrip
    handlers,encode,_=load_handlers(shared_features=True)
    states=torch.load("runs/live-pca/heads.pt",weights_only=True,map_location="cpu")
    images=np.load(panel/"images.npy",allow_pickle=False)
    if images.dtype!=np.uint8 or images.ndim!=4 or images.shape[1:]!=(32,32,3):
        raise ValueError("Invalid image panel")
    @torch.inference_mode()
    def predict(image):
        if mode in handlers:return handlers[mode](image)
        width=int(mode.split("_")[-1])
        state=states[width]
        z,_=roundtrip(projected(encode(image),state),128)
        return int((z@state["weight"]+state["bias"]).argmax())
    for i in range(min(10,len(images))):predict(Image.fromarray(images[i]))
    rows=[]
    for i,x in enumerate(images):
        t=time.perf_counter_ns()
        pred=predict(Image.fromarray(x))
        rows.append({"id":i,"prediction":pred,"ms":(time.perf_counter_ns()-t)/1e6})
    return {"rows":rows,"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--worker",choices=MODES)
    a=p.parse_args()
    m=json.loads(a.manifest.read_text())
    for name in ("images.npy","labels.npy"):
        if digest(a.panel/name)!=m["sha256"][name]:raise ValueError("Panel hash mismatch")
    if a.worker:
        print(json.dumps(worker(a.panel,a.worker),allow_nan=False));return
    import numpy as np
    from .representation_validation import lower_bound
    labels=np.load(a.panel/"labels.npy",allow_pickle=False)
    images=np.load(a.panel/"images.npy",allow_pickle=False)
    if labels.ndim!=1 or labels.dtype.kind not in "iu" or len(labels)!=len(images) or len(labels)!=m["sample_size"] or not len(labels) or not np.all((labels>=0)&(labels<10)):
        raise ValueError("Invalid labels or sample size")
    if a.output is None:raise ValueError("Output required")
    a.output.mkdir(parents=True,exist_ok=False)
    results={}
    for mode in MODES:
        raw=subprocess.check_output([sys.executable,"-m","adaptive_systems.confirmation","--panel",str(a.panel),"--manifest",str(a.manifest),"--worker",mode],text=True)
        results[mode]=json.loads(raw)
        (a.output/(mode+".json")).write_text(raw)
    ref=[r["prediction"] for r in results["resnet18"]["rows"]]
    summary={}
    for mode,r in results.items():
        pred=[x["prediction"] for x in r["rows"]]
        times=sorted(x["ms"] for x in r["rows"])
        summary[mode]={"accuracy_pct":100*sum(x==y for x,y in zip(pred,labels))/len(labels),"p95_ms":times[math.ceil(.95*len(times))-1],"process_peak_rss_kib":r["process_peak_rss_kib"],**(lower_bound(pred,ref,labels,.05/8) if mode!="resnet18" else {"delta_pp":0,"lower_pp":0})}
    (a.output/"summary.json").write_text(json.dumps({"metrics":summary,"manifest_sha256":digest(a.manifest),"promotion_authorized":False,"limitations":["Dataset independence not established by hashes","Single session; timing exploratory","Linux peak RSS includes all loaded models and panel; not model-specific memory","No energy measurement"]},indent=2,allow_nan=False))
if __name__=="__main__":main()
