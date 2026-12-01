"""Check required historical inputs before reserved validation."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REQUIRED = [RUNS / name / "lock.json" for name in (
    "compact-encoder", "live-pca", "width-precision", "load-sweep",
    "channel-narrow", "compact-load-sweep", "compact-low-load")]
CHECKPOINTS = {
    "compact": RUNS / "compact-encoder/compact.pt",
    "heads": RUNS / "live-pca/heads.pt",
    "encoder": ROOT.parent / "repro-package/frozen/prepared/encoder.pt",
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def check():
    missing = [str(p) for p in [*REQUIRED, *CHECKPOINTS.values()] if not p.is_file()]
    dataset = ROOT / "data/cifar-10-batches-py"
    missing.extend(str(dataset / name) for name in ("test_batch", "batches.meta")
                   if not (dataset / name).is_file())
    errors = []
    verified = {}
    if not missing:
        try:
            lock = json.loads((RUNS / "compact-load-sweep/lock.json").read_text())
            prior = json.loads((RUNS / "compact-encoder/lock.json").read_text())
            supplemental = json.loads((RUNS / "compact-low-load/lock.json").read_text())
            if supplemental["checkpoint_sha256"] != lock["checkpoint_sha256"]:
                raise ValueError("Original and supplemental checkpoint identities differ")
            if prior["compact_checkpoint_sha256"] != lock["checkpoint_sha256"]["compact"] or prior["reference_checkpoint_sha256"] != lock["checkpoint_sha256"]["heads"]:
                raise ValueError("Historical checkpoint identity mismatch")
            if prior["grid_fixed_action"] != lock["grid_action"] or supplemental["grid_action"] != lock["grid_action"]:
                raise ValueError("Frozen grid action mismatch")
            for name, path in CHECKPOINTS.items():
                actual = digest(path)
                if actual != lock["checkpoint_sha256"][name]:
                    errors.append("Checkpoint hash mismatch: " + name)
                else:
                    verified[name] = actual
            for path in REQUIRED:
                json.loads(path.read_text())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
    ready = not missing and not errors
    return dict(ready_for_further_validation=ready, missing=missing,
                errors=errors, verified_checkpoints=verified, promotion_authorized=False)

def main():
    report = check()
    print(json.dumps(report, indent=2))
    return 0 if report["ready_for_further_validation"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
