import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_near_duplicates import difference_hash, screen


class NearDuplicateAuditTests(unittest.TestCase):
    def setUp(self):
        self.black = np.zeros((32, 32, 3), dtype=np.uint8)
        self.gradient = np.repeat(np.arange(32, dtype=np.uint8)[None, :, None], 32, axis=0)
        self.gradient = np.repeat(self.gradient, 3, axis=2)

    def test_identical_images_are_reported(self):
        result = screen(np.stack([self.black]), {"reference": np.stack([self.black])})
        self.assertEqual(result["reference_panels"]["reference"]["candidate_pairs"], 1)
        self.assertEqual(result["reference_panels"]["reference"]["examples"][0]["hamming_distance"], 0)
        self.assertFalse(result["confirmation_authorized"] if "confirmation_authorized" in result else False)

    def test_hash_is_deterministic_and_sensitive_to_gradient(self):
        self.assertEqual(difference_hash(self.black), difference_hash(self.black.copy()))
        self.assertNotEqual(difference_hash(self.black), difference_hash(self.gradient))

    def test_threshold_and_example_cap(self):
        result = screen(np.stack([self.black, self.black]),
                        {"reference": np.stack([self.black, self.black])}, max_distance=0, max_examples=1)
        matched = result["reference_panels"]["reference"]
        self.assertEqual(matched["candidate_pairs"], 4)
        self.assertEqual(len(matched["examples"]), 1)
        self.assertTrue(matched["examples_truncated"])

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            difference_hash(np.zeros((31, 32, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            screen(np.stack([self.black]), {}, max_distance=-1)
        with self.assertRaises(ValueError):
            screen(np.stack([self.black]), {}, max_examples=-1)


if __name__ == "__main__":
    unittest.main()
