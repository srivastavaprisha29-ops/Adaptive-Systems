"""Development-only isolation diagnostic; never independent confirmation."""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
from torchvision.datasets import CIFAR10
from .confirmation import MODES
from .frozen_handlers import load_handlers
from .width_precision import projected
from .quantization_pilot import roundtrip
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    panel=a.output/"panel"
    panel.mkdir()
    root=Path("runs/live-pca")
    raw=(root/"calibration.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=json.loads((root/"lock.json").read_text())["calibration_sha256"]:raise ValueError("Calibration hash mismatch")
    ids=json.loads(raw)["calibration_indices"][:48]
    if len(set(ids))!=48:raise ValueError("Invalid panel")
    data=CIFAR10("data",train=True)
    images=[data[i][0] for i in ids]
    np.save(panel/"images.npy",np.stack([np.asarray(x) for x in images]))
    np.save(panel/"labels.npy",np.array([data[i][1] for i in ids]))
    manifest=a.output/"manifest.json"
    manifest.write_text(json.dumps({"sample_size":48,"source":"previously exposed training calibration","ids":ids,"sha256":{name:hashlib.sha256((panel/name).read_bytes()).hexdigest() for name in ("images.npy","labels.npy")}}))
    result=a.output/"evaluation"
    subprocess.run([sys.executable,"-m","adaptive_systems.confirmation","--panel",str(panel),"--manifest",str(manifest),"--output",str(result)],check=True)
    handlers,encode,_=load_handlers(shared_features=True)
    states=torch.load(root/"heads.pt",weights_only=True,map_location="cpu")
    with torch.inference_mode():
        for mode in MODES:
            observed=json.loads((result/(mode+".json")).read_text())["rows"]
            expected=[]
            for image in images:
                if mode in handlers:pred=handlers[mode](image)
                else:
                    state=states[int(mode.split("_")[-1])]
                    z,_=roundtrip(projected(encode(image),state),128)
                    pred=int((z@state["weight"]+state["bias"]).argmax())
                expected.append(pred)
            if [r["id"] for r in observed]!=list(range(48)) or [r["prediction"] for r in observed]!=expected:raise ValueError("Prediction parity failure: "+mode)
    (a.output/"parity.json").write_text(json.dumps({"passed":True,"modes":list(MODES),"images":48,"independent_confirmation":False}))
if __name__=="__main__":main()
