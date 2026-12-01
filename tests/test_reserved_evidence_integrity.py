import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from lock_reserved_quality import reserve, REQUIRED
from evaluate_reserved_quality import evaluate
from verify_reserved_evidence import verify

class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.runs=self.root/"runs"
        for name in REQUIRED:
            p=self.runs/name/"lock.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"fresh_ids":[0,1]}))
        self.lock=self.root/"panel.json"
        self.pred=self.root/"predictions.json"
        self.report=self.root/"quality.json"
        lock=reserve(self.runs,1000)
        self.lock.write_text(json.dumps(lock))
        rows=[dict(image_id=i,label=i%10,predictions={a:i%10 for a in ("compact","resnet18","grid_fixed")}) for i in lock["reserved_ids"]]
        self.pred.write_text(json.dumps(rows))
        self.refresh_report()

    def refresh_report(self):
        lock=json.loads(self.lock.read_text())
        report=evaluate(json.loads(self.pred.read_text()),lock["reserved_ids"],lock["excluded_ids"])
        report.update(lock_sha256=hashlib.sha256(self.lock.read_bytes()).hexdigest(),
                      predictions_sha256=hashlib.sha256(self.pred.read_bytes()).hexdigest())
        self.report.write_text(json.dumps(report))

    def verify(self):
        return verify(self.runs,self.lock,self.pred,self.report)

    def test_valid_control(self):
        result=self.verify()
        self.assertTrue(result["integrity_verified"])
        self.assertFalse(result["promotion_authorized"])

    def test_modified_history(self):
        (self.runs/REQUIRED[0]/"lock.json").write_text('{"fresh_ids":[0,1,2]}')
        with self.assertRaises(ValueError):
            self.verify()

    def test_modified_prediction_bytes(self):
        self.pred.write_text(self.pred.read_text()+" ")
        with self.assertRaises(ValueError):
            self.verify()

    def test_fabricated_statistics(self):
        report=json.loads(self.report.read_text())
        report["comparisons"]["grid_fixed"]["delta_pp"]=99
        self.report.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            self.verify()

    def test_rehashed_substituted_panel(self):
        lock=json.loads(self.lock.read_text())
        replacement=next(i for i in range(2,10000) if i not in lock["reserved_ids"])
        lock["reserved_ids"][0]=replacement
        self.lock.write_text(json.dumps(lock))
        rows=json.loads(self.pred.read_text())
        rows[0]["image_id"]=replacement
        self.pred.write_text(json.dumps(rows))
        self.refresh_report()
        with self.assertRaises(ValueError):
            self.verify()

    def test_duplicate_prediction_with_updated_hash(self):
        rows=json.loads(self.pred.read_text())
        rows[0]=rows[1]
        self.pred.write_text(json.dumps(rows))
        report=json.loads(self.report.read_text())
        report["predictions_sha256"]=hashlib.sha256(self.pred.read_bytes()).hexdigest()
        self.report.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            self.verify()

if __name__=="__main__":
    unittest.main()
