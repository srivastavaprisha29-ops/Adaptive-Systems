"""Synthetic integration controls, not empirical benchmark evidence."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_reserved_quality import evaluate as quality
from evaluate_paired_latency import evaluate as latency
from aggregate_encoder_replays import aggregate
from research_decision import evaluate as decision, LEVELS, REFS

class PipelineTests(unittest.TestCase):
    def run_pipeline(self, compact_correct=True, compact_ms=10, missing_replay=False):
        ids=list(range(1000))
        predictions=[dict(image_id=i,label=i%10,predictions={
            "compact":i%10 if compact_correct else (i+1)%10,
            "resnet18":i%10,"grid_fixed":i%10}) for i in ids]
        q=quality(predictions,ids,[])
        l=latency([dict(level=level,session_id=i,p95_ms={
            "compact":compact_ms,"resnet18":20,"grid_fixed":20})
            for level in sorted(LEVELS) for i in range(6)])
        sessions=[dict(action=a,missing=0,measured=48,total=48,
            flagged_count=0,flagged=[],median_gap_ms=.1)
            for a in sorted(REFS|{"compact"})]
        a=aggregate(dict(repeats_requested=6,runs=[
            dict(index=i,status="failed" if missing_replay and i==0 else "complete",
                 audit=dict(thresholds=dict(min_gap_ms=5,min_gap_fraction=.5),sessions=sessions))
            for i in range(6)]))
        p=dict(ready_for_further_validation=True,missing=[],errors=[],
            verified_checkpoints={k:"synthetic" for k in ("compact","heads","encoder")})
        result=decision(p,q,l,a)
        self.assertFalse(result["promotion_authorized"])
        return result

    def test_positive_control(self):
        self.assertTrue(self.run_pipeline()["reported_gates_passed"])

    def test_accuracy_failure(self):
        self.assertFalse(self.run_pipeline(compact_correct=False)["gates"]["reserved_quality"])

    def test_latency_failure(self):
        self.assertFalse(self.run_pipeline(compact_ms=21)["gates"]["latency"])

    def test_missing_replay(self):
        self.assertFalse(self.run_pipeline(missing_replay=True)["gates"]["diagnostic_replay_coverage"])

if __name__=="__main__":
    unittest.main()
