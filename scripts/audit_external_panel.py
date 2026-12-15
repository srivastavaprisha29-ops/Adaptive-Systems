"""Audit locally supplied CIFAR-10.1 v6 files; no downloads or inference."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

REV="d9982abb0bfc4846b8d13a11e66b887d946205d0"
FILES={"cifar10.1_v6_data.npy":"24349cc5f3fb59648d75cd8015b5a184b1f5c250","cifar10.1_v6_labels.npy":"e713b09cecf2ecd933970001909fcdec7c907ab0"}
def git_blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def image_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def audit(images,labels,train,test):
    if images.shape!=(2000,32,32,3) or images.dtype!=np.uint8:raise ValueError("Invalid images")
    if labels.shape!=(2000,) or labels.dtype.kind not in "iu" or not np.all((labels>=0)&(labels<10)):raise ValueError("Invalid labels")
    counts=np.bincount(labels.astype(np.int64),minlength=10)
    if counts.tolist()!=[200]*10:raise ValueError("Class imbalance")
    hashes=[image_hash(x) for x in images]
    panel=set(hashes)
    return {"class_counts":counts.tolist(),"internal_duplicates":len(hashes)-len(panel),"train_overlap":len(panel & {image_hash(x) for x in train}),"test_overlap":len(panel & {image_hash(x) for x in test})}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--cifar-root",type=Path,default=Path("data"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    digests={}
    for name,expected in FILES.items():
        raw=(a.source/name).read_bytes()
        if git_blob(raw)!=expected:raise ValueError("Source blob mismatch: "+name)
        digests[name]=hashlib.sha256(raw).hexdigest()
    images=np.load(a.source/"cifar10.1_v6_data.npy",allow_pickle=False)
    labels=np.load(a.source/"cifar10.1_v6_labels.npy",allow_pickle=False)
    from torchvision.datasets import CIFAR10
    result=audit(images,labels,CIFAR10(a.cifar_root,train=True,download=False).data,CIFAR10(a.cifar_root,train=False,download=False).data)
    result.update(source_revision=REV,sha256=digests,sample_size=2000,exact_overlap_passed=not any(result[k] for k in ("internal_duplicates","train_overlap","test_overlap")),license_review_required=True,near_duplicate_review_required=True,confirmation_authorized=False)
    with a.output.open("x") as f:json.dump(result,f,indent=2)
    if not result["exact_overlap_passed"]:raise SystemExit("Exact overlap detected")
if __name__=="__main__":main()
