"""Development-only live workload comparison; no promotion or independent quality claims."""
import json,random,math
import psutil
from .controller_fifo import run_fifo,summarize
from .joint_policy import Pathway

def benchmark(output,data,ids,modes,infer,metrics,pilot_rows,baseline):
    output.mkdir(parents=True,exist_ok=False)
    # Shared resident RSS is a lower bound, not a measured per-path peak.
    rss=psutil.Process().memory_info().rss/1e6
    names=["_".join(map(str,m)) for m in modes]
    pathways=[]
    handlers={}
    details=[]
    def make_handler(mode):
        def handler(image):
            pred,payload,early,width,precision=infer(image,mode)
            details.append(dict(payload_bytes=payload,early_exit=early,width=width,precision=precision))
            return pred
        return handler
    for name,mode in zip(names,modes):
        handlers[name]=make_handler(mode)
        depth,width,precision=mode
        payload=width*4 if precision=="fp32" else width+4*math.ceil(width/128)
        if depth=="conditional":payload+=1024
        # Historical development results cannot authorize alternative pathways.
        pathways.append(Pathway(name,depth,width,precision,payload,metrics[name]["p95_ms"],rss,metrics[name]["lower_pp"],name==baseline))
    panel=list(ids)
    random.Random(20261209).shuffle(panel)
    panel=panel[:24]
    images=[data[i][0] for i in panel]
    labels=[data[i][1] for i in panel]
    results=[]
    order=names+["adaptive","quality_first"]
    quality={name:metrics[name]["accuracy_pct"] for name in names}
    random.Random(20261210).shuffle(order)
    for gap in (20.,60.,250.):
        for repeat in range(2):
            for mode in order[repeat:]+order[:repeat]:
                details.clear()
                kwargs={"joint_pathways":pathways,"payload_budget":4096} if mode in ("adaptive","quality_first") else {"fixed":mode}
                if mode=="quality_first":kwargs["quality_profiles"]=quality
                rows=run_fifo(images,labels,gap,100.,[],handlers,**kwargs)
                completed=[r for r in rows if r["trace"]["executed"]]
                if len(completed)!=len(details):raise ValueError("Execution accounting mismatch")
                for row,detail in zip(completed,details):row["actual_representation"]=detail
                stats=summarize(rows)
                stats["p95_all_response_ms"]=sorted(r["response_ms"] for r in rows)[math.ceil(.95*len(rows))-1]
                stats["correct_on_time"]=sum(r["deadline_met"] and r["prediction"]==r["label"] for r in rows)
                stats["total_payload_bytes"]=sum(d["payload_bytes"] for d in details)
                stats["early_exits"]=sum(d["early_exit"] for d in details)
                (output/f"gap-{int(gap)}-{repeat}-{mode}.json").write_text(json.dumps(rows,allow_nan=False))
                results.append(dict(gap_ms=gap,repeat=repeat,mode=mode,**stats))
    (output/"summary.json").write_text(json.dumps({"sessions":results,"panel_ids":panel,"promotion_authorized":False,"eligible":[baseline],"limitations":["Development panel reused","Only baseline eligible; both adaptive policies are admission-control diagnostics","Shared RSS is not peak memory","Two repeats on one runner","No energy measurement"]},indent=2,allow_nan=False))
