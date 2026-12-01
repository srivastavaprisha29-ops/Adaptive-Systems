import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("audit", Path(__file__).resolve().parents[1] / "scripts/audit_encoder_stalls.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class EncoderStallAuditTests(unittest.TestCase):
    def test_gap_and_missing(self):
        rows = [
            dict(image_id=1, stages=dict(encoder_ns=20_000_000, encoder_thread_cpu_ns=2_000_000)),
            dict(image_id=2, stages=dict(encoder_ns=10_000_000, encoder_thread_cpu_ns=9_000_000)),
            dict(image_id=3, stages=dict(encoder_ns=10_000_000)),
        ]
        result = audit.audit_rows(rows)
        self.assertEqual(result["flagged_count"], 1)
        self.assertEqual(result["flagged"][0]["image_id"], 1)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["measured"], 2)

    def test_zero_wall(self):
        result = audit.audit_rows([dict(image_id=1, stages=dict(encoder_ns=0, encoder_thread_cpu_ns=0))])
        self.assertEqual(result["flagged_count"], 0)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            audit.audit_rows([], min_gap_fraction=1.1)

    def test_invalid_timing(self):
        with self.assertRaises(ValueError):
            audit.audit_rows([dict(image_id=1, stages=dict(encoder_ns=-1, encoder_thread_cpu_ns=0))])
