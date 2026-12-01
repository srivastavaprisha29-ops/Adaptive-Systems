"""Run reserved quality validation from repository root; never promote a model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--size", required=True, type=int)
    p.add_argument("--timeout", type=int, default=7200)
    a = p.parse_args()
    if a.size < 1 or a.timeout < 1:
        p.error("Positive size and timeout required")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    lock, preds, report = [out / name for name in ("lock.json", "predictions.json", "quality.json")]
    manifest = dict(status="running", promotion_authorized=False, stages=[], evidence={})
    def save():
        temp = out / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2))
        temp.replace(out / "manifest.json")
    save()
    stages = [
        ("reserve", "lock_reserved_quality.py", ["--size", str(a.size), "--output", str(lock)], lock),
        ("predict", "collect_reserved_predictions.py", ["--lock", str(lock), "--output", str(preds)], preds),
        ("evaluate", "evaluate_reserved_quality.py", ["--lock", str(lock), "--predictions", str(preds), "--output", str(report)], report),
    ]
    try:
        for name, script, flags, artifact in stages:
            entry = dict(name=name, status="running")
            manifest["stages"].append(entry)
            save()
            for filename, expected in manifest["evidence"].items():
                if digest(out / filename) != expected:
                    raise ValueError("Evidence changed: " + filename)
            with (out / (name + ".log")).open("w") as log:
                subprocess.run([sys.executable, str(ROOT / "scripts" / script), *flags],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               timeout=a.timeout, check=True)
            manifest["evidence"][artifact.name] = digest(artifact)
            entry["status"] = "complete"
            save()
        quality = json.loads(report.read_text())
        if quality["lock_sha256"] != digest(lock) or quality["predictions_sha256"] != digest(preds):
            raise ValueError("Quality report provenance mismatch")
        manifest["quality_passed"] = quality["quality_passed"] is True
        manifest["status"] = "complete"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        if manifest["stages"]:
            manifest["stages"][-1]["status"] = "failed"
    save()
    return 0 if manifest["status"] == "complete" else 1

if __name__ == "__main__":
    raise SystemExit(main())
