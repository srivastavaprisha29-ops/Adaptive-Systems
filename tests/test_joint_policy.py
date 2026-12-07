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

    def test_execution(self):
        from adaptive_systems.controller_runtime import execute_joint
        pred,trace=execute_joint(self.obs,[self.full,self.fast],{"joint":lambda image: 7},None,260)
        self.assertEqual(pred,7)
        self.assertTrue(trace["executed"])
        self.assertEqual(trace["pathway"]["width"],256)
    def test_no_execution_when_ineligible(self):
        from adaptive_systems.controller_runtime import execute_joint
        def forbidden(image):
            self.fail("Ineligible handler executed")
        pred,trace=execute_joint(self.obs,[replace(self.fast,joint_evidence_passed=False)],{"joint":forbidden},None,260)
        self.assertIsNone(pred)
        self.assertFalse(trace["executed"])
    def test_missing_handler(self):
        from adaptive_systems.controller_runtime import execute_joint
        pred,trace=execute_joint(self.obs,[self.fast],{},None,260)
        self.assertIsNone(pred)
        self.assertEqual(trace["status"],"missing_handler")
