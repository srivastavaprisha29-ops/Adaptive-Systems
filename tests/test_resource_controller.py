import unittest
from adaptive_systems.resource_controller import Candidate, Observation, choose
from adaptive_systems.controller_runtime import execute

class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.o = Observation(0, 100, 500, 0)
        self.base = Candidate("resnet18", 50, 100, 0)
        self.fast = Candidate("compact", 10, 50, -0.5)

    def test_default_isolation(self):
        self.assertEqual(choose(self.o,[self.base,self.fast]).action,"resnet18")

    def test_experimental_selection(self):
        self.assertEqual(choose(self.o,[self.base,self.fast],experimental=True).action,"compact")

    def test_quality_rejection(self):
        bad = Candidate("compact",10,50,-5.09)
        self.assertEqual(choose(self.o,[self.base,bad],experimental=True).action,"resnet18")

    def test_stale(self):
        self.assertFalse(choose(Observation(0,100,500,1001),[self.base]).constraints_met)

    def test_memory(self):
        self.assertFalse(choose(Observation(0,100,10,0),[self.base]).constraints_met)

    def test_queue(self):
        self.assertFalse(choose(Observation(2,100,500,0),[self.base]).constraints_met)

    def test_duplicate(self):
        self.assertFalse(choose(self.o,[self.base,self.base]).constraints_met)

    def test_nan(self):
        self.assertFalse(choose(self.o,[Candidate("resnet18",float("nan"),100,0)]).constraints_met)

    def test_execute(self):
        pred,trace=execute(self.o,[self.base],{"resnet18":lambda x:x+1},2)
        self.assertEqual(pred,3)
        self.assertTrue(trace["executed"])

    def test_abstain(self):
        pred,trace=execute(Observation(0,1,500,0),[self.base],{"resnet18":lambda x:self.fail("executed")},2)
        self.assertIsNone(pred)
        self.assertEqual(trace["status"],"abstained")

    def test_missing_handler(self):
        self.assertEqual(execute(self.o,[self.base],{},2)[1]["status"],"missing_handler")

    def test_error(self):
        self.assertEqual(execute(self.o,[self.base],{"resnet18":lambda x:1/0},2)[1]["status"],"inference_error")

if __name__=="__main__":
    unittest.main()
