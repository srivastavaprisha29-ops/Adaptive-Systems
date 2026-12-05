"""Frozen inference adapters; loading does not authorize model promotion."""
import json
from pathlib import Path

def load_handlers(root=Path("runs"), prepared=Path("../repro-package/frozen/prepared"), *, include_representations=False, shared_features=False):
    import torch
    from torchvision import models
    from . import experiment, early_exit
    from .width_precision import projected, quantize_storage, reconstruct
    prior=json.loads((root/"compact-encoder/lock.json").read_text())
    grid=json.loads((root/"width-precision/lock.json").read_text())
    lock=json.loads((root/"compact-load-sweep/lock.json").read_text())
    paths={"compact":root/"compact-encoder/compact.pt",
           "heads":root/"live-pca/heads.pt","encoder":prepared/"encoder.pt"}
    for name,path in paths.items():
        if experiment.digest(path)!=lock["checkpoint_sha256"][name]:
            raise ValueError("Frozen checkpoint mismatch: "+name)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    full,_,transform=early_exit.load_models(prepared)
    full.eval()
    compact=models.mobilenet_v3_small(weights=None)
    compact.classifier=torch.nn.Identity()
    saved=torch.load(paths["compact"],map_location="cpu",weights_only=True)
    compact.load_state_dict(saved["encoder"])
    compact.eval()
    heads=torch.load(paths["heads"],map_location="cpu",weights_only=True)
    action=prior["grid_fixed_action"]
    if action!=lock["grid_action"]:
        raise ValueError("Grid configuration mismatch")
    @torch.inference_mode()
    def predict(image,which):
        x=transform(image).unsqueeze(0)
        z=(compact if which=="compact" else full)(x)
        if which=="grid_fixed":
            state=heads[grid["selected_width"] if action.startswith("reduced") else 512]
            z=projected(z,state)
            if "int8" in action:
                z=reconstruct(quantize_storage(z,grid["scales"][str(state["width"])]),grid["scales"][str(state["width"])])
            w,b=state["weight"],state["bias"]
        elif which=="compact":
            w,b=saved["weight"],saved["bias"]
        else:
            w,b=heads[512]["weight"],heads[512]["bias"]
        return int((z@w+b).argmax(1).item())
    from .feature_actions import classify, ACTIONS
    @torch.inference_mode()
    def representation(image,which):
        return classify(full(transform(image).unsqueeze(0)),heads,grid,which)
    handlers={name:(lambda image,n=name:predict(image,n)) for name in ("resnet18","grid_fixed","compact")}
    if include_representations:
        handlers.update({name:(lambda image,n=name:representation(image,n).prediction) for name in ACTIONS})
    if shared_features:
        @torch.inference_mode()
        def encode(image):
            return full(transform(image).unsqueeze(0))
        @torch.inference_mode()
        def classify_shared(features, action):
            return classify(features,heads,grid,action)
        return handlers,encode,classify_shared
    return handlers
