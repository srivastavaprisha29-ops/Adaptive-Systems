"""Check reserved evidence consistency against current historical locks."""
import argparse
import hashlib
import json
from pathlib import Path
from lock_reserved_quality import reserve
from evaluate_reserved_quality import evaluate

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(runs, lock_path, predictions_path, quality_path):
    lock = json.loads(lock_path.read_text())
    predictions = json.loads(predictions_path.read_text())
    quality = json.loads(quality_path.read_text())
    rebuilt = reserve(runs, len(lock["reserved_ids"]), lock["seed"])
    if lock != rebuilt:
        raise ValueError("Reserved lock differs from reconstructed historical evidence")
    if quality.get("lock_sha256") != digest(lock_path):
        raise ValueError("Quality report lock hash mismatch")
    if quality.get("predictions_sha256") != digest(predictions_path):
        raise ValueError("Quality report prediction hash mismatch")
    expected = evaluate(predictions, rebuilt["reserved_ids"], rebuilt["excluded_ids"],
                        rebuilt["family_alpha"], rebuilt["tolerance_pp"])
    expected.update(lock_sha256=digest(lock_path), predictions_sha256=digest(predictions_path))
    if quality != expected:
        raise ValueError("Quality report differs from recomputed statistics")
    return dict(integrity_verified=True, quality_passed=expected["quality_passed"],
                panel_size=expected["panel_size"], lock_sha256=digest(lock_path),
                predictions_sha256=digest(predictions_path), quality_sha256=digest(quality_path),
                promotion_authorized=False,
                limitation="Consistency against available historical locks only; does not authenticate model execution, dataset labels, original lock authorship or undocumented exposure.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","lock","predictions","quality","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    result=verify(a.runs,a.lock,a.predictions,a.quality)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
