# External panel acceptance checklist
Candidate source: https://github.com/modestyachts/CIFAR-10.1 (not yet acquired or audited).
Before inference: record immutable source revision, version, license and original file digests; verify image shape, label mapping, class counts and exact duplicate hashes within panel and against original CIFAR10 train/test; document near-duplicate and pretraining contamination limitations. Freeze model hashes, source revision, candidate modes, comparator family and sample size before predictions. Four fixed comparisons against ResNet18 require .05/8 component alpha; recompute power with --comparisons 4. This is a fixed-path external evaluation, not the adaptive-policy confirmation protocol. If underpowered, report exploratory external validation only. No post hoc threshold tuning, sample-size changes based on observed outcomes, or automatic promotion. Dataset approval and actual acquisition outstanding.


## Reproducible near-duplicate screening (triage only)

After acquiring the candidate dataset **and** reviewing its licensing, run the pinned-source exact-overlap audit first. Then generate a separate perceptual-hash triage report (no inference is performed):

```bash
python scripts/audit_external_panel.py --source /path/to/CIFAR-10.1 --cifar-root data --output exact-overlap.json
python scripts/audit_near_duplicates.py --source /path/to/CIFAR-10.1 --cifar-root data --output near-duplicate-screen.json --threshold 4
python -m unittest tests/test_near_duplicate_audit.py -v
```

The perceptual screening uses deterministic horizontal 64-bit difference hashes over a 9x8 integer-luminance grid, comparing each external image with CIFAR-10 train and test images. Report candidate pair counts and up to 50 indexed examples per reference split. **An indexed hit is not a verified duplicate**; a non-hit does not establish independence. A human must review flagged image pairs and document false positives/negatives, near-duplicate risk, source licensing, and potential pretraining contamination. The threshold of 4 Hamming bits is a screening configuration, **not** a validated recall/precision guarantee. The tool intentionally never authorizes confirmation. It is an optional prerequisite aid, not evidence that CIFAR-10.1 has been downloaded or approved.

At most 2000 x 60000 comparisons are performed and may require substantial CPU; do not run in latency benchmark sessions. Store generated outputs separately from any held-out inference results.
