"""Historical-image workload diagnostic, not independent scientific validation."""
import argparse,json,random
from pathlib import Path
from torchvision.datasets import CIFAR10
from .frozen_handlers import load_handlers
from .resource_controller import Candidate
from .controller_fifo import run_fifo,summarize

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostic",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads((a.diagnostic/"summary.json").read_text())
    if report["parity_passed"] is not True: raise ValueError("Parity required")
    a.output.mkdir(parents=True,exist_ok=False)
    handlers=load_handlers()
    test=CIFAR10("data",train=False)
    historical=json.loads(Path("runs/compact-low-load/predictions.json").read_text())[:48]
    images=[test[r["image_id"]][0] for r in historical]
    labels=[r["label"] for r in historical]
    peak=report["shared_peak_rss_mib"]*1.048576
    candidates=[Candidate(n,v,peak,0 if n=="resnet18" else -100) for n,v in report["profile_p95_ms"].items()]
    modes=["resnet18","grid_fixed","compact","adaptive"]
    rng=random.Random(20261205)
    rng.shuffle(modes)
    results=[]
    for gap in (20.,60.,250.):
        for repeat in range(4):
            order=modes[repeat:]+modes[:repeat]
            for mode in order:
                rows=run_fifo(images,labels,gap,100.,candidates,handlers,fixed=None if mode=="adaptive" else mode)
                path=a.output/f"gap-{int(gap)}-repeat-{repeat}-{mode}.json"
                path.write_text(json.dumps(rows,allow_nan=False))
                results.append(dict(gap_ms=gap,repeat=repeat,mode=mode,**summarize(rows)))
    (a.output/"summary.json").write_text(json.dumps({"sessions":results,"promotion_authorized":False,"limitations":["Historical repeated images; no independent quality inference.","Only reference eligible for adaptive routing; admission control diagnostic.","Single worker, shared resident models; profile transferred from prior process."]},indent=2,allow_nan=False))
if __name__=="__main__": main()
