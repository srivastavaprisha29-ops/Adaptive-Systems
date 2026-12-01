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

def main():
    missing = [str(p) for p in [*REQUIRED, *CHECKPOINTS.values()] if not p.is_file()]
    dataset = ROOT / "data/cifar-10-batches-py"
    missing.extend(str(dataset / name) for name in ("test_batch", "batches.meta")
                   if not (dataset / name).is_file())
    errors = []
    verified = {}
    if not missing:
        try:
            lock = json.loads((RUNS / "compact-load-sweep/lock.json").read_text())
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
    print(json.dumps(dict(ready_for_further_validation=ready, missing=missing,
                          errors=errors, verified_checkpoints=verified,
                          promotion_authorized=False), indent=2))
    return 0 if ready else 1

if __name__ == "__main__":
    raise SystemExit(main())
