"""Development pilot: frozen backbone, distilled stage-three head, full fallback."""
import argparse,json,time,random
from pathlib import Path
import torch
from . import experiment,early_exit
from .representation_validation import lower_bound

@torch.inference_mode()
def main():
    from torchvision.datasets import CIFAR10
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prepared=Path("../repro-package/frozen/prepared")
    frozen=json.loads(Path("runs/compact-load-sweep/lock.json").read_text())
    if experiment.digest(prepared/"encoder.pt")!=frozen["checkpoint_sha256"]["encoder"]: raise ValueError("Frozen encoder mismatch")
    root=Path("runs/live-pca")
    manifest=json.loads((root/"calibration.json").read_text())
    lock=json.loads((root/"lock.json").read_text())
    if experiment.digest(root/"calibration.json")!=lock["calibration_sha256"] or experiment.digest(root/"heads.pt")!=frozen["checkpoint_sha256"]["heads"]: raise ValueError("Evidence mismatch")
    train=list(manifest["training_indices"])
    cal=list(manifest["calibration_indices"])
    if len(set(cal))!=1000 or set(train)&set(cal): raise ValueError("Split overlap")
    random.Random(20261207).shuffle(train)
    random.Random(20261208).shuffle(cal)
    train=train[:4000]; tune=cal[:500]; evaluate=cal[500:]
    full,early,transform=early_exit.load_models(prepared)
    state=torch.load(root/"heads.pt",weights_only=True,map_location="cpu")[512]
    data=CIFAR10("data",train=True)
    def prefix(x):
        return full.layer3(full.layer2(full.layer1(full.maxpool(full.relu(full.bn1(full.conv1(x)))))))
    def pool(x): return full.avgpool(x).flatten(1)
    def teacher(x): return pool(full.layer4(x))@state["weight"]+state["bias"]
    xs=[]; ys=[]
    for start in range(0,len(train),32):
        ids=train[start:start+32]
        x=prefix(torch.stack([transform(data[i][0]) for i in ids]))
        xs.append(pool(x).double())
        target=torch.nn.functional.one_hot(torch.tensor([data.targets[i] for i in ids]),10).double()
        ys.append(.5*target+.5*teacher(x).double())
    x=torch.cat(xs); y=torch.cat(ys)
    x=torch.cat((x,torch.ones(len(x),1,dtype=x.dtype)),1)
    penalty=torch.eye(x.shape[1],dtype=x.dtype)*1.;penalty[-1,-1]=0
    w=torch.linalg.solve(x.T@x+penalty,x.T@y).float()
    def logits(z): return pool(z)@w[:-1]+w[-1]
    def margin(v):
        top=v.topk(2,dim=1).values
        return float((top[0,0]-top[0,1]).item())
    def collect(ids):
        rows=[]
        for i in ids:
            z=prefix(transform(data[i][0]).unsqueeze(0))
            e=logits(z); f=teacher(z)
            rows.append(dict(id=i,label=data.targets[i],early=int(e.argmax()),full=int(f.argmax()),margin=margin(e)))
        return rows
    tuning=collect(tune)
    # Choose maximum coverage with no observed accuracy loss on tuning only.
    thresholds=sorted({r["margin"] for r in tuning})
    threshold=None
    for t in thresholds:
        delta=sum(int((r["early"] if r["margin"]>=t else r["full"])==r["label"])-int(r["full"]==r["label"]) for r in tuning)
        if delta>=0:
            threshold=t;break
    rows=[]
    for j,i in enumerate(evaluate):
        image,label=data[i]
        row={"id":i,"label":label}
        modes=["full","adaptive","early"]
        for mode in modes[j%3:]+modes[:j%3]:
            start=time.perf_counter_ns()
            z=prefix(transform(image).unsqueeze(0))
            if mode=="full":
                pred=int(teacher(z).argmax());exited=False
            else:
                e=logits(z)
                exited=mode=="early" or (threshold is not None and margin(e)>=threshold)
                pred=int((e if exited else teacher(z)).argmax())
            row[mode]={"prediction":pred,"early_exit":exited,"ms":(time.perf_counter_ns()-start)/1e6}
        rows.append(row)
    labels=[r["label"] for r in rows];ref=[r["full"]["prediction"] for r in rows]
    summary={}
    for mode in ("full","adaptive","early"):
        pred=[r[mode]["prediction"] for r in rows]
        summary[mode]={"accuracy_pct":100*sum(x==y for x,y in zip(pred,labels))/len(rows),"p95_ms":sorted(r[mode]["ms"] for r in rows)[474],"exit_fraction":sum(r[mode]["early_exit"] for r in rows)/len(rows),**(lower_bound(pred,ref,labels,.05/4) if mode!="full" else {"delta_pp":0,"lower_pp":0})}
    a.output.mkdir(parents=True,exist_ok=False)
    torch.save({"weight":w[:-1],"bias":w[-1],"threshold":threshold},a.output/"head.pt")
    (a.output/"rows.json").write_text(json.dumps(rows,allow_nan=False))
    (a.output/"summary.json").write_text(json.dumps({"threshold":threshold,"training_ids":train,"tuning_ids":tune,"evaluation_ids":evaluate,"metrics":summary,"promotion_authorized":False,"limitations":["Previously used training-side data; exploratory","Single session p95; no latency confidence interval","No energy measurement","Full fallback retains coverage"]},indent=2,allow_nan=False))
if __name__=="__main__":main()
