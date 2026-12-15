# Resource-aware adaptive inference: representation compression and encoder selection
Working manuscript, not submission-ready.

## Abstract (provisional)
We investigate the trade-offs between feature dimensionality, storage precision, encoder architecture and resource-aware inference scheduling on CPU image classification. A frozen ResNet18 baseline is compared with compressed representations and a compact MobileNetV3-Small encoder. Preliminary experiments distinguish feature payload reduction from process-level memory and end-to-end latency. Independent noninferiority and replicated latency validation remain outstanding; no adaptive-policy superiority is claimed.

## Methods
Frozen checkpoints are hash-verified. Inference uses deterministic PyTorch CPU execution with one thread. Representation variants use projected 256- or 512-dimensional features, symmetric group-128 INT8 storage with FP32 reconstruction and classification. A separate process loads each selected encoder. Linux ru_maxrss records process high-water RSS including runtime, model loading and input panel. Warm-up precedes measured inference. Paired accuracy differences count discordant correct predictions and use simultaneous conservative binomial bounds. The proposed noninferiority margin is one percentage point. Development panels are not independent confirmation.

## Preliminary memory results
Run [49022234567](https://github.com/srivastavaprisha29-ops/Adaptive-Systems/actions/runs/49022234567), artifact 16637098202, SHA256 5a8bbc7e71205363aa48fb4834a99111642d771e4fc813a21e73937fac50907f. Raw worker files were recovered despite summary serialization failure. 48 previously exposed calibration images, one session.

| Mode | Peak RSS MiB | p95 ms | Correct / 48 |
|---|---:|---:|---:|
| resnet18 |415.1796875|56.444678|37|
| grid_fixed |415.24609375|56.553521|41|
| compact |355.83203125|8.246478|38|
| group128_512 |415.25390625|56.713029|37|
| group128_256 |415.5546875|56.619302|41|

Compact encoder observed RSS reduction 14.29%, p95 reduction 85.39%. Compressed feature storage did not reduce observed peak process RSS in this session. These are descriptive results; parity was not reached because of a JSON serialization error. Correction 97ecee68dde23fef1de0ad8407f4a73682e216a9 awaits verification. No energy, native INT8 arithmetic, independent accuracy or adaptive policy superiority claims.

## Independent validation
Candidate CIFAR-10.1 external panel requires provenance, licensing, overlap audit and frozen sample-size/comparator plan before evaluation. Four comparisons against ResNet18 in current benchmark imply alpha=.05/8 per component bound; prior three-comparison power plan must be recomputed. Repeated timing sessions do not increase independent accuracy sample size. Report inconclusive if the original gate cannot be supported.

## Discussion and limitations
Feature payload, process memory and latency are distinct endpoints. A compact encoder may offer larger system-level gains than post-encoder compression. Whether dynamic selection improves over the strongest fixed eligible configuration remains unresolved. Related work and novelty assessment, replicated experiments and final references remain to be completed.

## Successful isolation replication
Run [49167167153](https://github.com/srivastavaprisha29-ops/Adaptive-Systems/actions/runs/49167167153), artifact 16699018567, SHA256 0db58a1cd64292c40e7fb79a6855853fabc94dd7a34ddf03be9c2a9d5e526d5d. All five modes passed prediction parity on the same 48 development images. Peak RSS KiB / p95 ms / correct: ResNet18 425444 / 56.592701 / 37; grid 425264 / 61.499283 / 41; compact 364252 / 8.011448 / 38; group128_512 425224 / 56.653469 / 37; group128_256 425496 / 56.646115 / 41. Compact observed RSS reduction 14.38%, latency reduction 85.84%. All alternative accuracy lower bounds below -1pp. Same images, not independent quality replication. This supersedes the pending parity status above. No promotion.
