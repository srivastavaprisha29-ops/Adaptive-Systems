"""Repeat the frozen diagnostic replay in independent Python processes."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from audit_encoder_stalls import audit_run
from capture_benchmark_environment import capture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()
    if args.repeats < 2 or args.timeout < 1:
        p.error("Require at least two repeats and a positive timeout")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    report = dict(host=platform.platform(), python=sys.version,
                  diagnostic_only=True, independent_processes=True,
                  independent_hosts=False, repeats_requested=args.repeats, runs=[])
    for i in range(args.repeats):
        run = (args.output / f"replay-{i:02d}").resolve()
        command = [sys.executable, "-m", "adaptive_systems.compact_load_sweep",
                   "--low-load-check", "--replay-low-anomaly", "--output", str(run)]
        entry = dict(index=i, started_ns=time.time_ns(), status="failed")
        with (args.output / f"replay-{i:02d}.log").open("w") as log:
            try:
                entry["environment_before"] = capture()
                entry["child_thread_environment"] = {k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
                result = subprocess.run(command, cwd=root, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=args.timeout)
                entry["returncode"] = result.returncode
                if result.returncode == 0:
                    entry["audit"] = audit_run(run)
                    entry["status"] = "complete"
            except (subprocess.TimeoutExpired, OSError, ValueError, KeyError, RuntimeError) as exc:
                entry["error"] = str(exc)
        entry["finished_ns"] = time.time_ns()
        try:
            entry["environment_after"] = capture()
        except Exception as exc:
            entry["environment_error"] = str(exc)
            entry["status"] = "failed"
        report["runs"].append(entry)
        report["complete_count"] = sum(r["status"] == "complete" for r in report["runs"])
        report["all_completed"] = report["complete_count"] == args.repeats
        temporary = args.output / "replay-report.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(args.output / "replay-report.json")
    return 0 if report["all_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
