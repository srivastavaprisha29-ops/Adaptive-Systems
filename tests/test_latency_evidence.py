import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from verify_paired_latency_evidence import reconstruct

class LatencyEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)
        self.lock=self.run/"lock.json"
        self.lock.write_text(json.dumps(dict(fresh_ids=[1,2],plans=[])))
        for name in ("summary.json","sessions.json","predictions.json"):
            (self.run/name).write_text("{}")
        mock=patch("verify_paired_latency_evidence.verify")
        self.verifier=mock.start()
        self.addCleanup(mock.stop)

    def test_duplicate_run(self):
        with self.assertRaisesRegex(ValueError,"Duplicate run"):
            reconstruct([self.run,self.run])

    def test_diagnostic_replay(self):
        self.lock.write_text(json.dumps(dict(diagnostic_anomaly_replay=True)))
        with self.assertRaisesRegex(ValueError,"Diagnostic replays"):
            reconstruct([self.run])

    def test_duplicate_images(self):
        self.lock.write_text(json.dumps(dict(fresh_ids=[1,1])))
        with self.assertRaisesRegex(ValueError,"Repeated evaluation images"):
            reconstruct([self.run])

    def test_missing_workloads(self):
        with self.assertRaisesRegex(ValueError,"Workload coverage"):
            reconstruct([self.run])

    def test_underlying_verifier_failure(self):
        self.verifier.side_effect=ValueError("Evidence hash mismatch")
        with self.assertRaisesRegex(ValueError,"Evidence hash mismatch"):
            reconstruct([self.run])

if __name__=="__main__":
    unittest.main()
