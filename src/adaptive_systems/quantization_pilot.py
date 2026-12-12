"""Development-only quantization pilot; no test-panel tuning or promotion."""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from .frozen_handlers import load_handlers
from .representation_validation import lower_bound

def roundtrip(z, group):
    if z.ndim!=2 or z.shape[0]!=1 or type(group) is not int or group<=0 or z.shape[1]%group:
        raise ValueError("Invalid group shape")
    if not torch.isfinite(z).all(): raise ValueError("Nonfinite features")
    blocks=z.reshape(-1,group)
    scales=(blocks.abs().amax(dim=1,keepdim=True)/127).clamp_min(1e-8)
    q=(blocks/scales).round().clamp(-127,127).to(torch.int8)
    return (q.float()*scales).reshape_as(z),q.numel()+scales.numel()*4

def main():
    from torchvision.datasets import CIFAR10
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=Path("runs/live-pca")
    raw=(root/"calibration.json").read_bytes()
    lock=json.loads((root/"lock.json").read_text())
    if hashlib.sha256(raw).hexdigest()!=lock["calibration_sha256"]: raise ValueError("Calibration hash mismatch")
    manifest=json.loads(raw)
    ids=manifest["calibration_indices"]
    if len(ids)!=1000 or len(set(ids))!=1000 or set(ids)&set(manifest["training_indices"]): raise ValueError("Invalid calibration split")
    # Fixed candidates, no threshold fitting or test-set access.
    _,encode,_=load_handlers(shared_features=True)
    state=torch.load(root/"heads.pt",weights_only=True,map_location="cpu")[512]
    data=CIFAR10("data",train=True)
    grid=json.loads(Path("runs/width-precision/lock.json").read_text())
    scale=float(grid["scales"]["512"])
    rows=[]
    modes=("fp32","global_int8","group512","group128","group32")
    with torch.inference_mode():
        for index,i in enumerate(ids):
            image,label=data[i]
            t=time.perf_counter_ns()
            z=encode(image)
            encoder_ms=(time.perf_counter_ns()-t)/1e6
            row={"id":i,"label":label,"encoder_ms":encoder_ms,"modes":{}}
            for mode in modes[index%5:]+modes[:index%5]:
                t=time.perf_counter_ns()
                if mode=="fp32": decoded,size=z,2048
                elif mode=="global_int8":
                    decoded=(z/scale).round().clamp(-127,127).to(torch.int8).float()*scale
                    size=516
                else: decoded,size=roundtrip(z,int(mode[5:]))
                logits=decoded@state["weight"]+state["bias"]
                pred=int(logits.argmax(1).item())
                row["modes"][mode]={"prediction":pred,"payload_bytes":size,"head_ms":(time.perf_counter_ns()-t)/1e6}
            rows.append(row)
    labels=[r["label"] for r in rows]
    ref=[r["modes"]["fp32"]["prediction"] for r in rows]
    summary={}
    for mode in modes:
        pred=[r["modes"][mode]["prediction"] for r in rows]
        times=sorted(r["modes"][mode]["head_ms"] for r in rows)
        summary[mode]={"accuracy_pct":100*sum(x==y for x,y in zip(pred,labels))/len(rows),"payload_bytes":rows[0]["modes"][mode]["payload_bytes"],"head_p95_ms":times[949],**(lower_bound(pred,ref,labels,.05/8) if mode!="fp32" else {"delta_pp":0,"lower_pp":0})}
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"rows.json").write_text(json.dumps(rows,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps({"quality":summary,"panel":"previously used training calibration; exploratory only","promotion_authorized":False,"limitations":["FP32 encoder and classifier unchanged","Shared encoder timing is not independent end-to-end timing","Scale metadata included; no energy or peak memory claim"]},indent=2,allow_nan=False))
if __name__=="__main__": main()
