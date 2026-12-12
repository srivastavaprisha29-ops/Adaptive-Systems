"""Single-worker live FIFO diagnostic with independent producer."""
from queue import Queue
from threading import Thread
from time import monotonic_ns, sleep
from .controller_runtime import execute, execute_joint, execute_decision
from .resource_telemetry import capture, observation

def run_fifo(images, labels, gap_ms, deadline_ms, candidates, handlers, *, fixed=None, joint_pathways=None, payload_budget=None, quality_profiles=None):
    if len(images)!=len(labels) or not images or gap_ms<=0 or deadline_ms<=0:
        raise ValueError("Invalid workload")
    if joint_pathways is not None and (fixed is not None or type(payload_budget) is not int or payload_budget<0):
        raise ValueError('Invalid joint workload configuration')
    if quality_profiles is not None and joint_pathways is None:
        raise ValueError('Quality comparator requires joint pathways')
    q=Queue()
    origin=monotonic_ns()
    def produce():
        for i,image in enumerate(images):
            scheduled=origin+round(i*gap_ms*1e6)
            sleep(max(0,(scheduled-monotonic_ns())/1e9))
            q.put((i,image,scheduled,monotonic_ns()))
        q.put(None)
    producer=Thread(target=produce)
    producer.start()
    rows=[]
    while True:
        item=q.get()
        if item is None: break
        i,image,scheduled,arrival=item
        start=monotonic_ns()
        remaining=max(0,deadline_ms-(start-scheduled)/1e6)
        # FIFO backlog behind this request does not delay its own service.
        depth=max(0,q.qsize()-int(not producer.is_alive()))
        if quality_profiles is not None:
            from .quality_scheduler import choose_quality
            obs=observation(capture(),0,remaining)
            pred,trace=execute_decision(obs,choose_quality(obs,joint_pathways,quality_profiles,payload_budget),handlers,image)
        elif joint_pathways is not None:
            pred,trace=execute_joint(observation(capture(),0,remaining),joint_pathways,handlers,image,payload_budget)
        elif fixed is None:
            pred,trace=execute(observation(capture(),0,remaining),candidates,handlers,image,experimental=True)
        else:
            pred=handlers[fixed](image)
            trace={"executed":True,"status":"complete","decision":{"action":fixed}}
        end=monotonic_ns()
        response=(end-scheduled)/1e6
        rows.append({"request_id":i,"label":labels[i],"prediction":pred,
                     "arrival_lateness_ms":(arrival-scheduled)/1e6,
                     "wait_ms":(start-arrival)/1e6,"backlog_estimate":depth,
                     "response_ms":response,"deadline_met":trace["executed"] and response<=deadline_ms,
                     "trace":trace})
    producer.join()
    return rows

def summarize(rows):
    from math import ceil
    completed=[r for r in rows if r["trace"]["executed"]]
    times=sorted(r["response_ms"] for r in completed)
    return {"requests":len(rows),"completed":len(completed),
            "correct_all":sum(r["trace"]["executed"] and r["prediction"]==r["label"] for r in rows),
            "deadline_met":sum(r["deadline_met"] for r in rows),
            "p95_completed_ms":times[ceil(.95*len(times))-1] if times else None,
            "coverage":len(completed)/len(rows)}
