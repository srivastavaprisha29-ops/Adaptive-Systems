import unittest
from dataclasses import replace
from adaptive_systems.joint_policy import Pathway,select
from adaptive_systems.resource_controller import Observation

class JointTests(unittest.TestCase):
    def setUp(self):
        self.full=Pathway("resnet18","full",512,"fp32",2048,60,700,0,True)
        self.fast=Pathway("joint","conditional",256,"int8_storage",260,20,500,-.5,True)
        self.obs=Observation(0,100,800,0)
    def test_eligible(self):
        self.assertEqual(select(self.obs,[self.full,self.fast],2048).action,"joint")
    def test_unvalidated(self):
        self.assertEqual(select(self.obs,[self.full,replace(self.fast,joint_evidence_passed=False)],2048).action,"resnet18")
    def test_budget(self):
        self.assertFalse(select(self.obs,[self.full,self.fast],259).constraints_met)
    def test_quality(self):
        self.assertEqual(select(self.obs,[self.full,replace(self.fast,quality_lower_pp=-1.01)],2048).action,"resnet18")
    def test_stale(self):
        self.assertFalse(select(replace(self.obs,telemetry_age_ms=1001),[self.fast],260).constraints_met)
    def test_queue(self):
        self.assertFalse(select(replace(self.obs,queue_depth=5),[self.fast],260).constraints_met)
