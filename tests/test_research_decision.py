import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from research_decision import evaluate, LEVELS, REFS
from evaluate_paired_latency import evaluate as latency_evaluate

class ResearchDecisionTests(unittest.TestCase):
    def setUp(self):
        self.p = dict(ready_for_further_validation=True, missing=[], errors=[],
                      verified_checkpoints={k:"synthetic" for k in ("compact","heads","encoder")})
        self.q = dict(family_alpha=.05,tolerance_pp=1,quality_passed=True,
                      comparisons={r:dict(passed=True,simultaneous_lower_pp=-1) for r in REFS})
        self.l = dict(comparisons=[dict(level=l,reference=r,latency_gate_passed=True,
                      lower_bound_pct=5,sessions=6,tail_alpha=.05/12)
                      for l in sorted(LEVELS) for r in sorted(REFS)])
        self.a = dict(requested=6,actions={r:dict(eligible_processes=6,
                      missing_or_failed_processes=0) for r in REFS|{"compact"}})

    def decision(self):
        result=evaluate(self.p,self.q,self.l,self.a)
        self.assertFalse(result["promotion_authorized"])
        self.assertTrue(result["manual_review_required"])
        return result

    def test_boundary_pass_requires_manual_review(self):
        self.assertTrue(self.decision()["reported_gates_passed"])

    def test_missing_artifact(self):
        self.p["missing"]=["checkpoint"]
        self.assertFalse(self.decision()["reported_gates_passed"])

    def test_corruption_report(self):
        self.p["errors"]=["hash mismatch"]
        self.assertFalse(self.decision()["reported_gates_passed"])

    def test_quality_below_limit(self):
        self.q["comparisons"]["grid_fixed"]["simultaneous_lower_pp"]=-1.001
        self.assertFalse(self.decision()["gates"]["reserved_quality"])

    def test_latency_below_limit(self):
        self.l["comparisons"][0]["lower_bound_pct"]=4.999
        self.assertFalse(self.decision()["gates"]["latency"])

    def test_missing_workload(self):
        self.l["comparisons"].pop()
        self.assertFalse(self.decision()["gates"]["complete_workload_coverage"])

    def test_duplicate_workload(self):
        self.l["comparisons"].append(copy.deepcopy(self.l["comparisons"][0]))
        self.assertFalse(self.decision()["gates"]["complete_workload_coverage"])

    def test_incomplete_replay(self):
        self.a["actions"]["compact"]["eligible_processes"]=5
        self.assertFalse(self.decision()["gates"]["diagnostic_replay_coverage"])

    def test_nan_bound(self):
        self.l["comparisons"][0]["lower_bound_pct"]=float("nan")
        self.assertFalse(self.decision()["gates"]["latency"])

    def test_duplicate_session(self):
        row=dict(level="verified_low",session_id=0,
                 p95_ms=dict(compact=10,resnet18=20,grid_fixed=20))
        with self.assertRaises(ValueError):
            latency_evaluate([row,row])

    def test_insufficient_sessions(self):
        row=dict(level="verified_low",session_id=0,
                 p95_ms=dict(compact=10,resnet18=20,grid_fixed=20))
        result=latency_evaluate([row])
        self.assertFalse(result["all_supplied_latency_gates_passed"])
        self.assertFalse(result["promotion_authorized"])

if __name__=="__main__":
    unittest.main()
