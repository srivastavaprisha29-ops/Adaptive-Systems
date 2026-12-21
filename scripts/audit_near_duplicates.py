"""Deterministic perceptual-hash triage for externally supplied image panels.

This is a screening aid, not a proof of duplicate status. No model inference occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def difference_hash(image):
    """64-bit horizontal dHash, computed on a deterministic 9x8 luminance grid."""
    if image.shape != (32, 32, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 32x32 RGB uint8 image")
    # A fixed integer luminance approximation avoids platform-dependent floats.
    gray = (299 * image[:, :, 0].astype(np.uint32)
            + 587 * image[:, :, 1].astype(np.uint32)
            + 114 * image[:, :, 2].astype(np.uint32))
    # Deterministic nearest-neighbour grid (not a learned embedding).
    y = (np.arange(8) * 31 // 7).astype(int)
    x = (np.arange(9) * 31 // 8).astype(int)
    grid = gray[np.ix_(y, x)]
    bits = (grid[:, 1:] > grid[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def screen(panel, references, *, max_distance=4, max_examples=50):
    """Find candidate image pairs using a 64-bit dHash Hamming threshold.

    Report counts and limited examples; full image pairs remain with the data owner.
    Exhaustive comparisons favor audit transparency over speed for CIFAR-sized panels.
    """
    if not isinstance(max_distance, int) or not 0 <= max_distance <= 64:
        raise ValueError("max_distance must be between 0 and 64")
    if not isinstance(max_examples, int) or max_examples < 0:
        raise ValueError("max_examples must be nonnegative")
    panel_hashes = [difference_hash(image) for image in panel]
    output = {"method": "64-bit horizontal dHash; deterministic RGB luminance nearest-neighbor 9x8",
              "threshold_hamming": max_distance, "screening_only": True,
              "reference_panels": {}, "review_required": True,
              "limitations": "Perceptual hash matches are candidates, not confirmed duplicates; "
                             "non-matches do not exclude near-duplicates, transformed versions, "
                             "semantic overlap or model pretraining contamination."}
    for name, images in references.items():
        candidates = []
        total = 0
        # Stable order across all runs and no mutation of source arrays.
        hashes = [difference_hash(image) for image in images]
        for i, value in enumerate(panel_hashes):
            for j, other in enumerate(hashes):
                distance = (value ^ other).bit_count()
                if distance <= max_distance:
                    total += 1
                    if len(candidates) < max_examples:
                        candidates.append({"panel_index": i, "reference_index": j,
                                           "hamming_distance": distance})
        output["reference_panels"][name] = {
            "candidate_pairs": total, "examples": candidates,
            "examples_truncated": total > len(candidates)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cifar-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=50)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must not already exist")
    # Must pass the original cryptographic source check before screening.
    from audit_external_panel import FILES, git_blob
    from torchvision.datasets import CIFAR10
    for name, expected in FILES.items():
        if git_blob((args.source / name).read_bytes()) != expected:
            raise ValueError("Source blob mismatch: " + name)
    images = np.load(args.source / "cifar10.1_v6_data.npy", allow_pickle=False)
    if images.shape != (2000, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected external image shape or dtype")
    train = CIFAR10(args.cifar_root, train=True, download=False).data
    test = CIFAR10(args.cifar_root, train=False, download=False).data
    result = screen(images, {"cifar10_train": train, "cifar10_test": test},
                    max_distance=args.threshold, max_examples=args.max_examples)
    result.update(source_sha256=hashlib.sha256((args.source / "cifar10.1_v6_data.npy").read_bytes()).hexdigest(),
                  external_image_count=len(images),
                  confirmation_authorized=False,
                  review_outcome="pending_human_visual_review")
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"candidate_pairs": {key: v["candidate_pairs"]
                                         for key, v in result["reference_panels"].items()},
                      "screening_only": True}))


if __name__ == "__main__":
    main()
