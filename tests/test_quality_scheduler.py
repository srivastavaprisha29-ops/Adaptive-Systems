import unittest
from dataclasses import replace
from adaptive_systems.resource_controller import Observation
from adaptive_systems.joint_policy import Pathway, select
from adaptive_systems.quality_scheduler import choose_quality

class QualitySchedulerTests(unittest.TestCase):
    def setUp(self):
        self.obs=Observation(0,100,1000,0)
        self.fast=Pathway("fast","conditional",256,"fp32",1024,10,100,0,True)
        self.slow=Pathway("slow","full",512,"fp32",2048,40,200,0,True)
        self.quality={"fast":80,"slow":90}
    def test_distinct_objectives(self):
        paths=[self.fast,self.slow]
        self.assertEqual(select(self.obs,paths,4096).action,"fast")
        self.assertEqual(choose_quality(self.obs,paths,self.quality,4096).action,"slow")
    def test_deadline(self):
        self.assertEqual(choose_quality(replace(self.obs,deadline_ms=20),[self.fast,self.slow],self.quality,4096).action,"fast")
    def test_budget(self):
        self.assertEqual(choose_quality(self.obs,[self.fast,self.slow],self.quality,1024).action,"fast")
    def test_unvalidated(self):
        self.assertFalse(choose_quality(self.obs,[replace(self.slow,joint_evidence_passed=False)],self.quality,4096).constraints_met)
    def test_stale(self):
        self.assertFalse(choose_quality(replace(self.obs,telemetry_age_ms=1001),[self.fast],self.quality,4096).constraints_met)
    def test_memory(self):
        self.assertEqual(choose_quality(replace(self.obs,available_mb=150),[self.fast,self.slow],self.quality,4096).action,"fast")
