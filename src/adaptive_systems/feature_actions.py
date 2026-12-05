"""Frozen representation actions; INT8 storage is not INT8 compute."""
from dataclasses import dataclass
from math import isfinite
from .width_precision import ACTIONS, projected, quantize_storage, reconstruct

@dataclass(frozen=True)
class FeatureResult:
    prediction: int
    width: int
    storage_dtype: str
    payload_bytes: int
    scale_bytes: int
    classifier_bytes: int
    margin: float

def classify(features, states, grid, action):
    if action not in ACTIONS:
        raise ValueError("Unknown representation")
    width=grid["selected_width"] if action.startswith("reduced") else 512
    state=states[width]
    if state["width"]!=width:
        raise ValueError("Head width mismatch")
    z=projected(features,state)
    if z.ndim!=2 or z.shape!=(1,width):
        raise ValueError("Expected single feature vector")
    if "int8" in action:
        scale=float(grid["scales"][str(width)])
        if not isfinite(scale) or scale<=0:
            raise ValueError("Invalid frozen scale")
        q=quantize_storage(z,scale)
        payload=q.numel()*q.element_size()
        decoded=reconstruct(q,scale)
        dtype="int8"
        metadata=4
    else:
        decoded=z
        payload=z.numel()*z.element_size()
        dtype="float32"
        metadata=0
    import torch
    if decoded.dtype!=torch.float32:
        raise ValueError("Expected FP32 classifier input")
    logits=decoded@state["weight"]+state["bias"]
    if not torch.isfinite(logits).all(): raise ValueError("Nonfinite logits")
    values=logits.topk(2,dim=1).values
    margin=float((values[0,0]-values[0,1]).item())
    prediction=int(logits.argmax(1).item())
    return FeatureResult(prediction,width,dtype,payload,metadata,decoded.numel()*decoded.element_size(),margin)
