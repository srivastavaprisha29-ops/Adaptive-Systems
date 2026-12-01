import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import preflight_reserved_validation as preflight

class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.runs=self.root/"runs"
        self.paths={k:self.root/(k+".pt") for k in ("compact","heads","encoder")}
        for k,p in self.paths.items():
            p.write_bytes(k.encode())
        hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in self.paths.items()}
        self.required=[]
        for name in ("compact-encoder","live-pca","width-precision","load-sweep","channel-narrow","compact-load-sweep","compact-low-load"):
            p=self.runs/name/"lock.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(dict(checkpoint_sha256=hashes,grid_action="full",
                compact_checkpoint_sha256=hashes["compact"],reference_checkpoint_sha256=hashes["heads"],grid_fixed_action="full")))
            self.required.append(p)
        dataset=self.root/"data/cifar-10-batches-py"
        dataset.mkdir(parents=True)
        for name in ("test_batch","batches.meta"):
            (dataset/name).touch()
        ctx=patch.multiple(preflight,ROOT=self.root,RUNS=self.runs,REQUIRED=self.required,CHECKPOINTS=self.paths)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_valid_control(self):
        self.assertTrue(preflight.check()["ready_for_further_validation"])

    def test_checkpoint_substitution(self):
        self.paths["compact"].write_bytes(b"substituted")
        self.assertFalse(preflight.check()["ready_for_further_validation"])

    def test_missing_checkpoint(self):
        self.paths["encoder"].unlink()
        self.assertFalse(preflight.check()["ready_for_further_validation"])

    def test_supplemental_grid_mismatch(self):
        p=self.runs/"compact-low-load/lock.json"
        lock=json.loads(p.read_text())
        lock["grid_action"]="different"
        p.write_text(json.dumps(lock))
        self.assertFalse(preflight.check()["ready_for_further_validation"])

    def test_historical_head_mismatch(self):
        p=self.runs/"compact-encoder/lock.json"
        lock=json.loads(p.read_text())
        lock["reference_checkpoint_sha256"]="0"*64
        p.write_text(json.dumps(lock))
        self.assertFalse(preflight.check()["ready_for_further_validation"])

if __name__=="__main__":
    unittest.main()
