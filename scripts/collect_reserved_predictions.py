"""Collect frozen predictions on the reserved CIFAR10 quality panel."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adaptive_systems import experiment, early_exit
from adaptive_systems.width_precision import projected, quantize_storage, reconstruct


def main():
    import torch
    from torchvision import models
    from torchvision.datasets import CIFAR10
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output file")
    lock = json.loads(args.lock.read_text())
    ids = lock["reserved_ids"]
    if not ids or len(ids) != len(set(ids)) or set(ids) & set(lock["excluded_ids"]):
        raise ValueError("Invalid reserved panel")
    if any(type(i) is not int or not 0 <= i < 10000 for i in ids):
        raise ValueError("Invalid image ID")
    root = Path("runs")
    for name, digest in lock["source_sha256"].items():
        if experiment.digest(root / name) != digest:
            raise ValueError("Prior evidence changed: " + name)
    prior = json.loads((root / "compact-encoder/lock.json").read_text())
    grid = json.loads((root / "width-precision/lock.json").read_text())
    paths = dict(compact=root / "compact-encoder/compact.pt",
                 heads=root / "live-pca/heads.pt",
                 encoder=Path("../repro-package/frozen/prepared/encoder.pt"))
    if experiment.digest(paths["compact"]) != prior["compact_checkpoint_sha256"] or experiment.digest(paths["heads"]) != prior["reference_checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint mismatch")
    sweep = json.loads((root / "compact-load-sweep/lock.json").read_text())
    for name, path in paths.items():
        if experiment.digest(path) != sweep["checkpoint_sha256"][name]:
            raise ValueError("Checkpoint differs from validated sweep: " + name)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    full, _, transform = early_exit.load_models(paths["encoder"].parent)
    full.eval()
    saved = torch.load(paths["compact"], weights_only=True)
    compact = models.mobilenet_v3_small(weights=None)
    compact.classifier = torch.nn.Identity()
    compact.load_state_dict(saved["encoder"])
    compact.eval()
    heads = torch.load(paths["heads"], weights_only=True)
    action = prior["grid_fixed_action"]
    state = heads[grid["selected_width"] if action.startswith("reduced") else 512]
    test = CIFAR10("data", train=False, download=False)
    rows = []
    with torch.inference_mode():
        for i in ids:
            image, label = test[i]
            x = transform(image).unsqueeze(0)
            z = full(x)
            c = compact(x)
            g = projected(z, state)
            if "int8" in action:
                scale = grid["scales"][str(state["width"])]
                g = reconstruct(quantize_storage(g, scale), scale)
            def pred(features, head):
                return int((features @ head["weight"] + head["bias"]).argmax(1).item())
            rows.append(dict(image_id=i, label=int(label), predictions=dict(
                resnet18=pred(z, heads[512]), grid_fixed=pred(g, state), compact=pred(c, saved))))
    with args.output.open("x") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps(dict(images=len(rows), lock_sha256=experiment.digest(args.lock),
                          predictions_sha256=experiment.digest(args.output),
                          checkpoint_sha256={k:experiment.digest(v) for k,v in paths.items()})))


if __name__ == "__main__":
    main()
