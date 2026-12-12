"""Exploratory factorial inference; no joint pathway is promoted by this pilot."""
import argparse,json,time,itertools
from pathlib import Path
import torch
from . import experiment,early_exit
from .quantization_pilot import roundtrip
from .width_precision import projected
from .representation_validation import lower_bound

@torch.inference_mode()
def main():
    from torchvision.datasets import CIFAR10
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--live-output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prepared=Path("../repro-package/frozen/prepared")
    frozen=json.loads(Path("runs/compact-load-sweep/lock.json").read_text())
    if experiment.digest(prepared/"encoder.pt")!=frozen["checkpoint_sha256"]["encoder"]: raise ValueError("Frozen encoder mismatch")
    root=Path("runs/live-pca")
    lock=json.loads(Path("runs/compact-load-sweep/lock.json").read_text())
    if experiment.digest(root/"heads.pt")!=lock["checkpoint_sha256"]["heads"]: raise ValueError("Head mismatch")
    states=torch.load(root/"heads.pt",weights_only=True,map_location="cpu")
    grid=json.loads(Path("runs/width-precision/lock.json").read_text())
    reduced=grid["selected_width"]
    head=torch.load(a.depth/"head.pt",weights_only=True,map_location="cpu")
    report=json.loads((a.depth/"summary.json").read_text())
    ids=report["evaluation_ids"]
    if len(ids)!=500 or len(set(ids))!=500 or set(ids)&(set(report["training_ids"])|set(report["tuning_ids"])): raise ValueError("Invalid panel")
    full,_,transform=early_exit.load_models(prepared)
    data=CIFAR10("data",train=True)
    modes=list(itertools.product(("full","conditional"),(512,reduced),("fp32","int8_storage")))
    @torch.inference_mode()
    def infer(image,mode):
        depth,width,precision=mode
        x=transform(image).unsqueeze(0)
        z=full.layer3(full.layer2(full.layer1(full.maxpool(full.relu(full.bn1(full.conv1(x)))))))
        payload=0
        if depth=="conditional":
            e=full.avgpool(z).flatten(1)
            logits=e@head["weight"]+head["bias"]
            top=logits.topk(2,dim=1).values
            payload=e.numel()*e.element_size()
            if head["threshold"] is not None and float(top[0,0]-top[0,1])>=head["threshold"]:
                return int(logits.argmax()),payload,True,256,"fp32"
        f=full.avgpool(full.layer4(z)).flatten(1)
        state=states[width]
        f=projected(f,state)
        if precision=="int8_storage":
            f,size=roundtrip(f,128)
        else: size=f.numel()*f.element_size()
        return int((f@state["weight"]+state["bias"]).argmax()),payload+size,False,width,precision
    def name(m):return "_".join(map(str,m))
    rows=[]
    for j,i in enumerate(ids):
        image,label=data[i]
        row={"id":i,"label":label,"actions":{}}
        for mode in modes[j%8:]+modes[:j%8]:
            t=time.perf_counter_ns()
            pred,payload,exit,width,precision=infer(image,mode)
            row["actions"][name(mode)]={"prediction":pred,"payload_bytes":payload,"early_exit":exit,"actual_width":width,"actual_precision":precision,"ms":(time.perf_counter_ns()-t)/1e6}
        rows.append(row)
    labels=[r["label"] for r in rows]
    baseline=name(modes[0])
    ref=[r["actions"][baseline]["prediction"] for r in rows]
    summary={}
    for mode in modes:
        key=name(mode);v=[r["actions"][key] for r in rows]
        pred=[r["prediction"] for r in v]
        summary[key]={"accuracy_pct":100*sum(x==y for x,y in zip(pred,labels))/len(rows),"p95_ms":sorted(r["ms"] for r in v)[474],"mean_payload_bytes":sum(r["payload_bytes"] for r in v)/len(v),"early_exit_fraction":sum(r["early_exit"] for r in v)/len(v),**(lower_bound(pred,ref,labels,.05/14) if key!=baseline else {"delta_pp":0,"lower_pp":0})}
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"rows.json").write_text(json.dumps(rows,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps({"metrics":summary,"baseline":baseline,"head_sha256":experiment.digest(a.depth/"head.pt"),"promotion_authorized":False,"limitations":["Previously exposed development panel","Width and precision apply only to full-depth fallback","Payload counts attempted pooled representations, not peak memory","Single-session timing; no energy or FIFO comparison"]},indent=2,allow_nan=False))
    if a.live_output is not None:
        from .joint_live import benchmark
        benchmark(a.live_output, data, ids, modes, infer, summary, rows, baseline)
if __name__=="__main__":main()
