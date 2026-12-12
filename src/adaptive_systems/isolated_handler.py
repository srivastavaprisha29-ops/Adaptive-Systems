"""Single-path loader for Linux process-memory experiments."""
import json
from pathlib import Path

def load(mode):
    import torch
    from torchvision import models
    from . import experiment, early_exit
    from .width_precision import projected, quantize_storage, reconstruct
    from .quantization_pilot import roundtrip
    root=Path("runs")
    prepared=Path("../repro-package/frozen/prepared")
    lock=json.loads((root/"compact-load-sweep/lock.json").read_text())
    grid=json.loads((root/"width-precision/lock.json").read_text())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Same transform as the frozen reference, without loading its encoder.
    if mode=="compact":
        path=root/"compact-encoder/compact.pt"
        if experiment.digest(path)!=lock["checkpoint_sha256"]["compact"]:raise ValueError("Compact hash mismatch")
        saved=torch.load(path,map_location="cpu",weights_only=True)
        encoder=models.mobilenet_v3_small(weights=None)
        encoder.classifier=torch.nn.Identity()
        encoder.load_state_dict(saved["encoder"])
        # Transform is defined by the frozen ResNet18 weights recipe.
        transform=models.ResNet18_Weights.IMAGENET1K_V1.transforms()
        w,b=saved["weight"],saved["bias"]
        del saved
        encoder.eval()
        @torch.inference_mode()
        def predict(image):
            return int((encoder(transform(image).unsqueeze(0))@w+b).argmax())
        return predict
    if mode not in ("resnet18","grid_fixed","group128_512","group128_256"):raise ValueError("Unknown mode")
    path=root/"live-pca/heads.pt"
    if experiment.digest(path)!=lock["checkpoint_sha256"]["heads"] or experiment.digest(prepared/"encoder.pt")!=lock["checkpoint_sha256"]["encoder"]:raise ValueError("Frozen hash mismatch")
    encoder,_,transform=early_exit.load_models(prepared)
    encoder.eval()
    action=lock["grid_action"] if mode=="grid_fixed" else ""
    width=grid["selected_width"] if action.startswith("reduced") else (256 if mode=="group128_256" else 512)
    state=torch.load(path,map_location="cpu",weights_only=True)[width]
    @torch.inference_mode()
    def predict(image):
        z=encoder(transform(image).unsqueeze(0))
        if mode!="resnet18":z=projected(z,state)
        if mode.startswith("group128"):z,_=roundtrip(z,128)
        elif "int8" in action:
            scale=grid["scales"][str(width)]
            z=reconstruct(quantize_storage(z,scale),scale)
        return int((z@state["weight"]+state["bias"]).argmax())
    return predict
