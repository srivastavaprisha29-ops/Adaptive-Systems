import unittest
from types import SimpleNamespace
from adaptive_systems.confidence_policy import cascade

class ConfidenceTests(unittest.TestCase):
    def run_case(self,budget=30,deadline=1000,lower=0):
        quality={n:dict(payload_bytes=s,lower_pp=lower,historical_gate_passed=True) for n,s in [('small',10),('large',20)]}
        def classify(_,n):
            return SimpleNamespace(payload_bytes=quality[n]['payload_bytes'],scale_bytes=0,margin=0.1 if n=='small' else 2.,prediction=3)
        return cascade(None,classify,['small','large'],quality,{'small':1,'large':1},{'small':1,'large':1},budget,deadline)
    def test_escalation(self):
        r=self.run_case()
        self.assertEqual(r['prediction'],3)
        self.assertEqual(r['payload_bytes'],30)
        self.assertEqual(len(r['attempts']),2)
    def test_budget(self):
        r=self.run_case(budget=29)
        self.assertIsNone(r['prediction'])
        self.assertEqual(r['payload_bytes'],10)
    def test_deadline(self):
        self.assertEqual(self.run_case(deadline=0)['attempts'],[])
    def test_quality(self):
        self.assertEqual(self.run_case(lower=-1.01)['attempts'],[])
    def test_invalid(self):
        with self.assertRaises(ValueError): self.run_case(budget=float('nan'))
